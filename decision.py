"""Переход от оценок фрагментов к одному ответу на диалог."""
from collections import Counter

from prices import NONE, VERTICALS, metrics


def rank(chats, scores):
    offset = 0
    for chat in chats:
        best = {}
        for span in chat.spans:
            best[span.price] = max(best.get(span.price, 0), float(scores[offset]))
            offset += 1
        yield sorted(best.items(), key=lambda pair: -pair[1])
    if offset != len(scores):
        raise ValueError('Число оценок не совпадает с числом кандидатов')


def decode(chats, scores, threshold=0.45):
    answers = []
    for chat, ranked in zip(chats, rank(chats, scores), strict=True):
        cutoff = threshold[chat.vertical] if isinstance(threshold, dict) else threshold
        answers.append(ranked[0][0] if ranked and ranked[0][1] >= cutoff else NONE)
    return answers


def report(chats, answers, name):
    if chats[0].target is None:
        print(name, 'P', Counter(c.vertical for c, a in zip(chats, answers) if a != NONE))
        return
    results, macro = metrics(chats, answers)
    print(f'{name:>12}   macro {macro:.5f}', '  '.join(
        f"{v} {results[v]['F1']:.4f} ({results[v]['C']}/{results[v]['P']}/{results[v]['T']})"
        for v in VERTICALS), flush=True)
