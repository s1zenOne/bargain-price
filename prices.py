"""Чтение диалогов, границы сумм, метрика Stepik и проверка результата."""
import csv
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

VERTICALS = ('Goods', 'Transport', 'Realty', 'Services')
NONE = 'NONE'

# Вначале исключаем служебные метки с цифрами. Не меняем индексы
# символов в исходном сообщении, в том числе неразрывные пробелы.
META = re.compile(r'<[^<>]{1,80}>|\\u[0-9a-fA-F]{4}')
SPACE = r'[ \u00a0\u202f]'
NUM = rf"\d+(?:[.,'’]\d+|[.:] ?000(?!\d))*(?:{SPACE}+\d{{3}}(?!\d))*"
MILLION = r'миллион(?:а|ов)?|милион(?:а|ов)?|мильон|млн|мил|мл|лям(?:а|ов)?|лимон(?:а|ов)?|кк|м'
THOUSAND = r'тысяч(?:а|и|у|е)?|тыщ(?:и|у|а)?|тысч?|тысячь|тисяч|тыр|тр|т|к|k'
UNIT = rf'(?:{MILLION}|{THOUSAND})(?![a-zа-яё])'
CUR = r'(?:руб(?:лей|ля|ль)?|р|рэ|доллар(?:ов|а)?|евро)(?![a-zа-яё])|[₽$€]'
WORDS = (
    r'один|одну|одна|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять|'
    r'одиннадцать|двенадцать|тринадцать|четырнадцать|пятнадцать|шестнадцать|'
    r'семнадцать|восемнадцать|девятнадцать|двадцать|тридцать|сорок|пятьдесят|'
    r'шестьдесят|семьдесят|восемьдесят|девяносто|сто|двести|триста|четыреста|'
    r'пятьсот|шестьсот|семьсот|восемьсот|девятьсот|полтор[аы]|тр[её]хсот|'
    r'сотк[ауи]|десятк[ауи]|полтинник|полмиллиона|сотен|тысяч[аиу]?|тыщ[аиу]?|'
    r'милл?ион(?:а|ов)?|мильон|лям(?:а|ов)?|лямон'
)
WORD_NUMBER = rf'(?<!\w)(?:{WORDS})(?!\w)(?:{SPACE}+(?:{WORDS})(?!\w))*'
# Пробелы внутри числа и обозначение валюты остаются частью ответа.
PATTERN = re.compile(
    rf'(?:'
    rf'(?:{NUM}|{WORD_NUMBER}){SPACE}*(?:{MILLION})(?![а-яёa-z]){SPACE}*\d{{2,3}}(?!\d)'
    rf'|(?:тысяч|тыщ|миллион|лям){SPACE}+(?:за{SPACE}+)?{NUM}'
    rf'|{NUM}|{WORD_NUMBER})'
    rf'(?:{SPACE}*\.?{SPACE}*{UNIT})?'
    rf'(?:{SPACE}*\.?{SPACE}*(?:{CUR}))?', re.I
)


@dataclass(frozen=True)
class Span:
    turn: int
    start: int
    end: int
    price: str


@dataclass
class Chat:
    chat_id: str
    vertical: str
    messages: list[dict]
    target: str | None
    spans: list[Span]


def find_spans(messages):
    for i, msg in enumerate(messages):
        if msg['side']:
            continue
        text = msg['text']
        masked = META.sub(lambda m: '~' * len(m[0]), text)
        for match in PATTERN.finditer(masked):
            start, end = match.span()
            # Точка в сокращении «т.р.» часто входит в разметку.
            if masked[end:end+1] == '.' and re.search(r'т\. *р$', match[0], re.I):
                end += 1
            rate = re.match(r'/ *(?:мес(?:яц)?|час)\b', masked[end:], re.I)
            if rate:
                end += rate.end()
            yield Span(i, start, end, text[start:end])


def read_data(directory, split):
    chats = []
    with (Path(directory) / f'{split}.csv').open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            messages = json.loads(row['payload'])
            chats.append(Chat(row['chat_id'], row['vertical'], messages, row.get('target'),
                              list(find_spans(messages))))
    if split == 'train':
        # Убираем повторные копии и отбрасываем конфликтную разметку целиком.
        unique, conflict = {}, set()
        for chat in chats:
            if unique.setdefault(chat.chat_id, chat) != chat:
                conflict.add(chat.chat_id)
        chats = [chat for key, chat in unique.items() if key not in conflict]
    ids = {x.chat_id for x in chats}
    if not chats or '' in ids or len(ids) != len(chats):
        raise ValueError(f'{split}: пустой набор, пропуски или дубликаты chat_id')
    if any(c.vertical not in VERTICALS for c in chats):
        raise ValueError('Неизвестная категория')
    return chats


def metrics(chats, predictions):
    counts = {v: Counter(P=0, T=0, C=0) for v in VERTICALS}
    for chat, pred in zip(chats, predictions, strict=True):
        if not chat.target:
            raise ValueError('Для подсчёта F1 нужна разметка')
        cur = counts[chat.vertical]
        cur['P'] += pred != NONE
        cur['T'] += chat.target != NONE
        cur['C'] += pred != NONE and pred == chat.target
    for row in counts.values():
        row['F1'] = 2 * row['C'] / max(row['P'] + row['T'], 1)
    return counts, sum(row['F1'] for row in counts.values()) / len(VERTICALS)


def check_answer(chats, path):
    with Path(path).open(encoding='utf-8', newline='') as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, None) != ['chat_id', 'target_price']:
            raise ValueError('Неверные заголовки')
        data = list(reader)
    if Counter(row[0] for row in data if row) != Counter(c.chat_id for c in chats):
        raise ValueError('Состав chat_id отличается от test.csv')
    values = {key: value for key, value in data}
    for c in chats:
        text = values[c.chat_id]
        if not text.strip() or (text != NONE and not any(
                not m['side'] and text in m['text'] for m in c.messages)):
            raise ValueError(f'Ответ вне реплик покупателя в чате {c.chat_id}')
    return [values[c.chat_id] for c in chats]


def write_answer(chats, predictions, path):
    with Path(path).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['chat_id', 'target_price'])
        writer.writerows((c.chat_id, p) for c, p in zip(chats, predictions, strict=True))
    if check_answer(chats, path) != list(predictions):
        raise ValueError('Предсказания изменились при записи')
