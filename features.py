"""Числовые признаки и контекст предложений. Исходная строка остаётся в Span."""
import re

from prices import META, VERTICALS, NONE


def clean(text):
    return ' '.join(META.sub(' ', text).lower().replace('ё', 'е').split())


def number(text):
    digits = re.findall(r'\d+', text)
    if not digits:
        return 0
    return int(''.join(digits)[:12])


def bounds(chat, s):
    msg = chat.messages[s.turn]['text']
    return clean(msg[:s.start]), clean(msg[s.end:])


def positive(chat, s):
    """Допускаем шум на границе только при обучении классификатора."""
    if chat.target == s.price:
        return True
    if chat.target in (NONE, None) or any(t.price == chat.target for t in chat.spans):
        return False
    return bool(number(s.price)) and number(s.price) == number(chat.target)


def numerical(chat, s):
    left, right = bounds(chat, s)
    num = number(s.price)
    qty = re.sub(r'\D', '', s.price)
    zeros = len(qty) - len(qty.rstrip('0'))
    amount = s.price.lower()
    msg = chat.messages[s.turn]['text']
    before = chat.messages[:s.turn]
    after = chat.messages[s.turn + 1:]
    same = [t for t in chat.spans if t.turn == s.turn]
    prev = [t for t in chat.spans if t.turn < s.turn]
    later = [t for t in chat.spans if t.turn > s.turn]
    digits = set(re.findall(r'\d+', ' '.join(m['text'] for m in before if m['side'])))
    return [
        *(chat.vertical == v for v in VERTICALS),
        not qty, min(len(qty), 8) / 5, min(zeros, 5) / 3,
        num <= 10, num in range(1950, 2036), 0 < num <= 31, num >= 100,
        num >= 1000, num >= 10000, num >= 1000000, num % 5 == 0,
        any(c in amount for c in '.,'), ' ' in amount, '\xa0' in amount,
        any(c in amount for c in '₽$€р'), 'т' in amount, 'м' in amount, 'к' in amount,
        s.turn == 0, not before or before[-1]['side'], bool(after and after[0]['side']),
        not after, qty in digits, not prev, not later, len(chat.spans) == 1,
        len(same) == 1, same[0] == s, same[-1] == s, any(t.price == s.price for t in prev),
        not left, not right, right.startswith('?'), '?' in msg,
        bool(re.search(r'\d\s*[-–—]$|\bдо$', left)),
        bool(re.match(r'[-–—]\s*\d', right)),
        bool(re.search(r'\bза$', left)), bool(re.search(r'бюджет|рассчитыв|пределах', left[-45:])),
        bool(re.match(r'[:хx×*/%]|(?:шт|кг|дн|час|чел|лет|см|мм|год|метр|сут)', right)),
        min(len(msg), 200) / 200, min(len(chat.messages), 20) / 20,
    ]
