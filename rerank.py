"""Правила для неоднозначных случаев торга, общие для всех чатов."""
import re

from features import bounds, clean
from prices import NONE, VERTICALS

MEASURE = re.compile(
    r'^(?:соток|сотк[аи]|[км]м|м[²³2]|кв\.?\s*м|км|кг|литр\w*|шт\w*|штук\w*|'
    r'пач\w*|чел\w*|мест\w*|лет|год[ау]?|час\w*|дн\w*|суток|процент\w*|класс\w*|'
    r'январ\w*|феврал\w*|марта|апрел\w*|мая|ию[лн]я|августа|сентябр\w*|'
    r'октябр\w*|ноябр\w*|декабр\w*)\b|^[:%²³]')
DISCOUNT = re.compile(
    r'(?:скин\w*|скидк\w*|сбро[сш]\w*|уступ\w*|доплат\w*|прибав\w*|предоплат\w*|залог\w*|'
    r'сверху|процентов)\s*(?:(?:на|еще|хотя бы|в|максимум|примерно|в размере)\s*){0,2}$')
ASK = re.compile(r'сколько (?:вы )?хот|как\w* (?:у вас )?(?:бюджет|цен)|какую сумм|'
                 r'по цене что|ваш[аи]? (?:крайняя )?цен|сколько готовы|в как\w* бюджет|'
                 r'на скольк\w* рас+чит|сколько предл|сумм\w* (?:для вас|вы)|цен[ау] *\?')
BUDGET = re.compile(r'(?:бюджет(?!н)|рас+читыва\w*|располага\w*|в пределах|на сумму|'
                    r'по цене планир\w*|вижу цен\w*|цену вижу|цена будет до|уложиться|'
                    r'думал\w* в райо?не)[^\d]{0,20}$')
WILL = re.compile(r'(?:(?:предл[оа]\w*|забер\w*|куплю|сним\w*|готов\w*|дава[йи]\w*|дам|даю|'
                  r'отда[мт]\w*|могу отдать|хотел\w* бы|торг\w*|предпочитаю|арендова\w*|'
                  r'не сдадите|договори\w*|взял бы|отдадите)\s+(?:\w+\s+){0,3}(?:за|до|по)?|'
                  r'за|по)\s*$')
ACTION = re.compile(r'^[!.,? ]*(?:(?:вы|я|не|готов\w*|может|возможно|сегодня|сразу|завтра|бы)\s+){0,3}'
                    r'(?:приед|заб[ие]|возьм|оформ|куплю|налич|рас+мотр|отда[дш]|отдаш|'
                    r'уступите|дам|даю|договор|продад|сдад|сделае|предлага|интересу|'
                    r'максимум|не больше|край|предлож|улож|это норма|по рукам|бюджет)')
REJECT = re.compile(r'^[!, .-]*(?:(?:это|мне|нам|для меня|очень|уже|не|слишком|я)\s+){0,3}'
                    r'(?:дорог|не осил|не потян|выходит за рамки|не готов|не заберу|не возьму|'
                    r'много|перебор|не продашь|не куплю|не соглас|не устро)')


def price_value(text):
    """Сравнение в пределах одного чата. Не участвует в записи CSV."""
    s = text.lower().replace(' ', '').replace('\xa0', '')
    match = re.match(r"\d+(?:[.,’']\d+)*", s)
    if not match:
        return None
    parts = re.split(r'\D', match[0])
    decimal = len(parts) == 2 and len(parts[1]) < 3
    x = float('.'.join(parts)) if decimal else float(''.join(parts))
    suffix = s[match.end():].lstrip('.')
    if suffix.startswith(('м', 'лям', 'кк')) and x < 1000:
        x *= 1e6
    elif suffix.startswith(('ты', 'т', 'к', 'k')) and x < 10000:
        x *= 1000
    return x or None


def relative(a, b):
    """«40» и «45 000» часто означают суммы одного порядка."""
    if not a or not b:
        return None
    ratio = a / b
    if 500 <= ratio <= 2000:
        return ratio / 1000
    if .0005 <= ratio <= .002:
        return ratio * 1000
    return ratio


def adjust(chat, span, score):
    l, r = bounds(chat, span)
    left, right = l[-70:], r[:60]
    prev = clean(chat.messages[span.turn-1]['text']) if span.turn else ''
    money = bool(re.search(r'₽|тыс|мил|руб|млн|лям|тр|\d\s*[кр]$', span.price.lower()))
    # Непосредственный контекст важнее самого факта, что сумма круглая.
    if re.search(r'(?:м|см|мм)$', left) and span.price in ('2', '3') and re.search(r'\d\s*(?:[с]?[м]|мм)$', left):
        return score * .05
    if re.search(r'до конца|до начала|начиная с|в конце|начало|выпуск[а]?|сезон', left[-13:]) and re.fullmatch(r'(?:19|20)\d{2}', span.price):
        return score * .10
    if chat.vertical == 'Realty':
        if ('рассроч' in left and (left.endswith('по') or 'в месяц' in right)
                or 'взнос' in left[-15:] or 'объявление фейк' in left
                or re.match(r'\w* *продава[лн]', right)):
            return score * .25
        if (re.search(r'(?:готов[ыа]? на|до|за|предложить|арендовать за)$', left) and money
                or re.match(r'^(?:сейчас )?у меня на руках', right)):
            score += .14
        if re.search(r'за$|готов[ыа]? на$', left) and re.search(r'все|всё|аренд|готов|сним|сда[тд]', left):
            score += .13
    if REJECT.search(right) or re.search(r'(?:дорого|дороговато|не готов|не потяну) за$', left):
        return score * 0.10
    if DISCOUNT.search(left) or re.search(r'^(допла[тч]|скинете|скидк|на доставку|уступите на)', right):
        return score * 0.12
    if (not money and MEASURE.search(right)) or re.search(
            r'(?:штук|процент[а-я]*|артикул|участок|года|пробег|размер|площадь|форма|форму|после)$', left):
        return score * 0.13
    if re.search(r'(?:покупал[аи]?|брал[аи]?|приобретал[аи]?|продал[аи]?) (?:его |ее )?за$', left):
        return score * 0.25
    if re.search(r'(?:уточн\w*|что входит|в объявлении|цен[ау] указ\w*|почему|итого получается|'
                 r'другие берут|получить кредит|предоплат\w*|написано)[^\d]{0,20}$', left):
        return score * 0.35
    if re.search(r'^(?:в наличии|это окончательно|берут|продавал|стоит|дороже|'
                 r'не забирают|наш[её]л уже|уже наш[её]л|[ ,]*но могу отдать)', right):
        return score * 0.45
    if re.search(r'контракт\w* на сумму|(?:купил|взял|снял)\w* за$|(?:советую|бери|берите) за$|'
                 r'друг\w* предлагал\w*|платеж\w* в размер\w*|уже уехал\w* за$', left):
        return score * 0.28
    if 'по цене' not in left and re.search(r'повеселили|смешно|не зарабатываю', right):
        return score * 0.24
    if re.search(r'(?:мошенник|пробовали|тра[тч]ил|потрати|контракт|уже был)', left) and 'бюджет' in left:
        return score * 0.45
    if re.match(r'^[-–—]\s*\d', right):
        return score * 0.46
    if re.search(r'\d\s*[-–—]$', left) and (money and score > .15 or BUDGET.search(re.split(r'\d', left)[0])
                                            or 'бюджет' in prev or 'за ' in left and score > .08
                                            or 'цену' in prev or 'аренд' in left):
        score = max(score + .12, .58)
    if BUDGET.search(left) or re.match(r'^[, .!]*(?:бюджет\b|уложи|на руках|могу предложить|даю\b)', right):
        score = max(score + .13, .63)
    if WILL.search(left) and ACTION.search(right):
        score = max(score + .12, .66)
    elif ACTION.search(right) or re.search(r'предлагаю|могу предложить|готов (?:отдать|купить)|'
                                          r'куплю|давайте|рассмотр[ию]|предложил|заберу', left[-27:]):
        score += .16
    if re.search(r'\bза$', left) and re.search(r'договор|возможн|готов|смож|предлож|сдела|аренд', left+right):
        score += .15
    if re.search(r'(?:куплю|отдам за|предлагаю за|заберу за|готов купить за)$', left) and (score > .15 or money):
        score = max(score, .62)
    if not left and (not right or money) and ASK.search(prev[-110:]) and chat.vertical == 'Services':
        score = max(score + .20, .55)
    if re.fullmatch(r'можно|давайте|ближе к|есть|в районе', left) and not right and chat.vertical == 'Services':
        score += .15
    if re.search(r'(?:минимальн\w* сумм|какая ваша цена|хотите за|хотите получить)', prev):
        score += .16
    if chat.vertical == 'Services' and re.search(r'стоимост[ьи]?|цен[уы]', prev) and money:
        score += .05
    if chat.vertical == 'Services' and re.search(r'сколько (?:вы )?готовы заплатить', prev):
        if re.search(r'\bза$', left):
            score += .4
    if re.search(r'цену называют|мне сказали|взяли предоплату|не бывает', left):
        score *= .4
    if re.search(r'(?:за|по)$', left) and re.search(r'(?:предложили|рассчитывал|дума[лю]|возможность)', left+right):
        score += .15
    if not left and re.search(r'пробег|площадь|возраст|метраж|размер|год выпуска|сколько лет', prev[-45:]):
        score *= .25
    if re.match(r'^не (?:как|вариант)|^если решите|^поедете|^все вместе', right):
        score += .10
    return min(score, 1.)


def context_score(chat, span, score):
    """Дополнительная проверка единиц, конкретного предложения и цитат."""
    l, r = bounds(chat, span)
    left, right = l[-70:], r[:54]
    prev = clean(chat.messages[span.turn-1]['text']) if span.turn else ''
    nxt = clean(chat.messages[span.turn+1]['text']) if span.turn+1 < len(chat.messages) else ''
    amount = span.price.lower()
    explicit = re.search(r'₽|тыс|мил|руб|млн|лям|тр|т\.р|\d\s*[кр]$', amount)
    if not explicit and re.match(r'^\.\s+\D{1,60}\b\d+\.\s+', right):
        return score * .05
    if not explicit:
        # Интервалы времени и размеры тоже пишут через дефис.
        if (re.search(r'(?:часов|по времени|время|с утра|после обеда|встреча|запись|начать)\b.{0,18}$', left)
                and re.search(r'\d+\s*[-–—]\s*$|часов в$|по времени$', left)):
            return score * .05
        if (re.search(r'стельк\w*|ношу|размер\w*|дней за|сколько просите за|сколько стоит за', left[-25:])
                or re.match(r'^(?:доедет|дойдет|есть в наличии|нормально будет|гб\b|квт)', right)
                or re.search(r'\b[а-яa-z]$', left) and re.match(r'^(?:покупаете|подойдет)\?', right)):
            return score * .12
    if re.search(r'не позволяет за|сверху|выставил\w* (?:\S+ ){0,3}за$|(?:была|был) бы не бит', left):
        return score * .13
    if re.search(r'лучше .{0,14}за$|(?<!если )(?:что|который) за$|сколько за$', left) and '?' not in right:
        return score * .35
    if re.search(r'в (?:магазине|гостинице)|новый можно взять|выставлять буду', right):
        return score * .18
    if (re.search(r'на руках(?: есть)?$|максимум$|потолок$', left)
            and not MEASURE.search(right) and not re.match(r'^(?:месяц|недел|дня|раза)', right)
            and not re.search(r'доплат|аванс|залог', left)):
        score = max(score, .57)
    if re.search(r'(?:это )?прям край|это край|дам налич|все что есть', right[:23]):
        score = max(score, .64)
    if re.search(r'(?:можно купить|можно забрать|примете|отдали бы|отдадите).{0,20}за$', left):
        score = max(score, .62)
    if left.endswith('за') and re.match(r'^(отдали бы|поедите|поедете|забрал бы|сможем договор)', right):
        score = max(score, .62)
    if explicit and left.endswith('до') and not right:
        score = max(score, .53)
    if chat.vertical == 'Services':
        # Цена перевода и комиссия за его проведение — разные величины.
        if re.search(r'оплатить .{0,38}на сумму$|перевести .{0,15}на сумму$|мошенник', left):
            return score * .12
        if re.search(r'они .{0,25}берут|с меня за это|но берут$|за это .{0,9}берут', left):
            return score * .20
        if right.endswith('?') and (re.search(r'аренда|модель за$', left)
                                     and re.search(r'цена за|за пол|стоимость за', nxt)):
            return score * .30
        if 'интересует' in left and explicit and re.search(r'за (?:данную|такую|эту) цену', nxt):
            score = max(score, .67)
    return score


def intent_score(chat, span, score):
    """Отличаем явные намерения от справочных вопросов и расходов на обмен."""
    l, r = bounds(chat, span)
    left, right = l[-60:], r[:55]
    prev = clean(chat.messages[span.turn-1]['text']) if span.turn else ''
    explicit = re.search(r'₽|тыс|мил|руб|млн|лям|тр|т\.р|\d\s*[кр]$', span.price.lower())
    if re.search(r'торг на$|подвинуться на$|предоплату в|(?:авито|сайт) оценка(?: в районе)?$|'
                 r'прода[ею]тся за|сейчас (?:на авито|в магазине)|обычно максимум$|пробег( максимум)?$', left):
        return score * .14
    if re.match(r'^не ?интересно[, ]+спасибо|^какой возраст|^какой размер|'
                r'^вообще нет|^с меня|^\?[^?]*дороговато', right):
        return score * .16
    if re.search(r'(?:снимает|снимаем|плачу).{0,16}выходит|чтоб[ы]? понимать что за|'
                 r'за сколько продали|раньше стоил', left):
        return score * .18
    if re.search(r'доплат\w*', prev[-22:]) and not left and not right and not explicit:
        return score * .25
    if re.search(r'(?:могу предложить|готов[ыа]? заплатить|предложу за|'
                 r'соглас[еан]+ заплатить|наскреб|предлагаю за|к приобретению за)\b[^\d.]{0,20}$', left):
        if (score > .10 or explicit) and not (MEASURE.search(right) or REJECT.search(right) or DISCOUNT.search(left)):
            score = max(score, .57)
    if re.search(r'^я закажу|^было бы интересно|^можно подумать|^можно рассмотреть', right):
        score = max(score, .58)
    if explicit and re.search(r'арендовать.{0,15}по$|^в сторону$|по низу рынка$|^до$', left):
        score = max(score, .56)
    if chat.vertical == 'Transport':
        if left.endswith('за') and re.match(r'^в \w+ поед[ие]те', right):
            score = max(score, .60)
    if chat.vertical == 'Services':
        if not left and re.match(r'^/р\b', right) and span.price.lower().endswith('т'):
            score = max(score, .57)
    return score


def complete_price(chat, price):
    """Расширяем срез для редких вариантов записи разрядности."""
    for s in chat.spans:
        if s.price != price:
            continue
        text = chat.messages[s.turn]['text']
        left, right = text[:s.start], text[s.end:]
        prefix = re.search(r'\b\d+м\.\s*$', left, re.I)
        if prefix and re.fullmatch(r'\d+т', price, re.I):
            return text[prefix.start():s.end]
        if price.lower().endswith('т') and re.match(r'^/р\b', right, re.I):
            return text[s.start:s.end+2]
        if not re.fullmatch(r'\d+(?:[.,]\d+)?', price):
            continue
        extra = re.match(
            r"(?:['’] +\d{3}| +00(?= *руб)| *(?:тисч|тисич|тиш|тыш|милиион|лур)\b)"
            r"(?: +руб(?:ля|лей)?)?", right, re.I)
        if extra:
            return text[s.start:s.end+extra.end()]
    return price


def select(chat, scores, threshold, rules=True, margin=.14, context=False, intent=False):
    if not chat.spans:
        return NONE
    pool = {}
    for span, p in zip(chat.spans, scores, strict=True):
        prob = adjust(chat, span, float(p)) if rules else float(p)
        if context:
            prob = context_score(chat, span, prob)
        if intent:
            prob = intent_score(chat, span, prob)
        pool[span.price] = max(prob, pool.get(span.price, 0))
    best = max(pool, key=pool.get)
    if pool[best] < threshold:
        return NONE
    if not rules:
        return best
    # Сравниваем только правдоподобные предложения с близкими оценками.
    value = price_value(best)
    eligible = [text for text, p in pool.items() if p >= max(threshold - .06, pool[best] - margin)]
    ratio = {t: relative(price_value(t), value) for t in eligible}
    larger = [t for t in eligible if ratio[t] and 1. < ratio[t] <= 1.65]
    if larger:
        best = max(larger, key=lambda t: ratio[t])
    return complete_price(chat, best) if intent else best


def predict(chats, scores, cutoffs, rules=True, margin=.14, context=False, intent=False):
    thresholds = dict(zip(VERTICALS, cutoffs, strict=True))
    answers = []
    pos = 0
    for chat in chats:
        stop = pos + len(chat.spans)
        answers.append(select(chat, scores[pos:stop], thresholds[chat.vertical], rules, margin, context, intent))
        pos = stop
    if pos != len(scores):
        raise ValueError('Неверное число оценок')
    return answers
