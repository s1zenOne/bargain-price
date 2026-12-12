"""Независимая модель на локальных признаках и символьных n-граммах."""
import re

import numpy as np
from catboost import CatBoostClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from decision import report, decode
from features import bounds, clean, number, numerical, positive

LEFT = [
    r'за\s*$', r'до\s*$', r'по\s*$', r'на\s*$', r'от\s*$', r'в\s*$',
    r'бюджет|рассчитыв|располага|уложи|в пределах|есть только|из расчета',
    r'могу|готов|предл[оа]|даю|дал бы|предлож|отдам|хотел|возьму|реально',
    r'куп|за[бп]|приобр|сним|снять|прод|соглас|рассмо|вариант|устро',
    r'макс|край|потолок|больше|не выше|не более|лимит|дороже',
    r'скид|скин|уступ|доплат|аванс|задат|залог|переплат|доставк|обмен',
    r'почему|у вас|в объяв|стои[тм]|указан|написан|цена|почем|сколько',
    r'покупал|продал|брал|друг|нашел|новый|магазин|обошл',
    r'\d\s*[-–—]\s*$|от \d+.*до$', r'торг', r'если|давай|дайте|можно',
    r'[а-яa-z]$', r'бюджет на услугу от', r'бюджет на услугу до',
]
RIGHT = [
    r'^[^а-я]*\?', r'^[+,.!? ]*$', r'^\s*[-–—]\s*\d',
    r'заб[еи]|куп|сним|приед|подъед|приобр|беру|возьм|оформ|выез|при[её]х',
    r'отда|отд[оа]|прода|уступ|сдад|дадите|сделае|возьм|рассмотр|соглас',
    r'хот|мож|пойдет|давай|как|получ|готов|реально|интерес|устро|вариант|дорог',
    r'торг|предлага|предлож|макс|бюджет|край|договор|налич|руки|нал\b',
    r'^(?:шт|чел|час|дн|лет|см|мм|км|метр|кв|комн|реб|кг|сот|тонн|год|янв|фев|мар|апр)',
    r'^[а-яa-z]', r'^[:/хx×%°²]', r'доплат|скид|достав|скин|обмен',
]
SELLER = [
    r'нет|не |дороже|смешно|мало|никак|отка[зж]|неа|удачи|готов',
    r'да\b|заби|приезжа|хорошо|договор|можно|соглас|годится|ок\b',
    r'цен|торг|миним|край|скид|уступ|дешев|послед|итог|ниже|бюджет',
    r'сколько|предла|предлож|рассчи|готовы|вариант|хотите|какую|сумм',
]


def sample(c, s):
    left, right = bounds(c, s)
    amount = number(s.price)
    raw = c.messages[s.turn]['text']
    head, tail = raw[:s.start], raw[s.end:]
    a = [m for m in c.messages[:s.turn] if m['side']]
    b = [m for m in c.messages[s.turn + 1:] if m['side']]
    prev = clean(a[-1]['text']) if a else ''
    nxt = clean(b[0]['text']) if b else ''
    others = [number(t.price) for t in c.spans if t != s]
    rest = [t for t in c.spans if t.turn == s.turn and t.start > s.start]
    flags = [
        amount, len(s.price), s.turn, len(c.spans), len(a), len(b), len(left), len(right),
        len(prev), len(nxt), len(raw), len(rest), amount % 10, amount % 100,
        amount >= max(others, default=0), amount in others,
        any(1 < x / max(amount, 1) < 1.5 for x in others),
        any(0.65 < x / max(amount, 1) < 1 for x in others),
        head.endswith(' '), tail.startswith(' '), '\n' in head, '\n' in tail,
        any(t.price == s.price for t in rest), len(re.findall(r'\d+', s.price)),
        *[bool(re.search(pat, left[-52:])) for pat in LEFT],
        *[bool(re.search(pat, right[:55])) for pat in RIGHT],
    ]
    for text in (prev, nxt):
        nums = list(map(int, re.findall(r'\d{1,12}', text)))
        flags.extend([len(nums), amount in nums, '?' in text,
                      any(1 < x / max(amount, 1) < 1.6 for x in nums),
                      any(0.6 < x / max(amount, 1) < 1 for x in nums)])
        flags.extend(bool(re.search(pat, text)) for pat in SELLER)
    shape = re.sub(r'\d+', '#', s.price.lower())
    context = f'^{left[-65:]} @{shape}@ {right[:65]}$'
    return numerical(c, s) + flags, re.sub(r'\d+', '#', context)


def table(chats):
    feats, text, y, groups = [], [], [], []
    for i, chat in enumerate(chats):
        for span in chat.spans:
            f, t = sample(chat, span)
            feats.append(f)
            text.append(t)
            y.append(positive(chat, span))
            groups.append(i % 5)
    return np.asarray(feats, np.float32), text, np.asarray(y, int), np.asarray(groups)


def train_boost(train, evaluation, output):
    x, text, y, fold = table(train)
    extra = {name: table(chats) for name, chats in evaluation.items()}
    # Вспомогательный прогноз строим вне фолда. Все суммы чата попадают в один фолд.
    tfidf = TfidfVectorizer(analyzer='char', ngram_range=(2, 5), min_df=4,
                            sublinear_tf=True, max_features=90000)
    matrix = tfidf.fit_transform(text)
    oof = np.zeros(len(y))
    for k in range(5):
        lr = LogisticRegression(alpha=0.125, solver='liblinear', random_state=17)
        lr.fit(matrix[fold != k], y[fold != k])
        oof[fold == k] = lr.predict_proba(matrix[fold == k])[:, 1]
    lr.fit(matrix, y)
    model = CatBoostClassifier(iterations=530, learning_rate=0.075, depth=6, l2_leaf_reg=4,
                               random_seed=17, verbose=False, allow_writing_files=False,
                               thread_count=5)
    model.fit(np.column_stack([x, oof]), y)
    for name, (features, text, _, _) in extra.items():
        linear = lr.predict_proba(tfidf.transform(text))[:, 1]
        scores = model.predict_proba(np.column_stack([features, linear]))[:, 1]
        np.save(output / f'boost_{name}.npy', scores)
        report(evaluation[name], decode(evaluation[name], scores), 'boost ' + name)
