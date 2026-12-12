"""Единая точка входа для локальной оценки и получения answer.csv."""
import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from decision import decode, report
from prices import VERTICALS, NONE, read_data, write_answer
from rerank import predict


@dataclass(frozen=True)
class Recipe:
    boost: tuple
    cutoff: tuple
    refit: float = 0.
    margin: float = .14
    context: bool = False
    intent: bool = False


# Порядок параметров соответствует VERTICALS в prices.py.
BASE = (.75, .75, 1., 0.)
THRESHOLDS = (.40, .37, .45, .40)
RECIPES = {
    'base': Recipe(BASE, THRESHOLDS),
    'balanced': Recipe((.65, .65, .75, .35), (.40, .40, .45, .40)),
    'precise': Recipe((.75, .75, .90, .25), (.46, .46, .52, .50), margin=.09),
    'refit': Recipe(BASE, THRESHOLDS, 1.),
    'mixed': Recipe((.70, .70, .85, .25), (.40, .39, .45, .42), .5),
    'context': Recipe((.65, .65, .75, .35), (.40, .40, .45, .40), context=True),
    'final': Recipe((.65, .65, .75, .35), (.40, .40, .45, .40), context=True, intent=True),
}
DEFAULT = 'final'


def scores(root, split, chats, recipe):
    w = dict(zip(VERTICALS, recipe.boost, strict=True))
    weight = np.asarray([w[c.vertical] for c in chats for _ in c.spans])
    boost = np.load(root / f'boost_{split}.npy')
    bert = np.mean([np.load(root / f'bert_{seed}_{epoch}_{split}.npy')
                    for seed in (17, 71) for epoch in (3, 4)], axis=0)
    return weight * boost + (1 - weight) * bert


def answers(chats, cache, recipe, split):
    full = recipe.refit if split == 'test' else 0
    values = np.zeros(sum(len(c.spans) for c in chats))
    if full < 1:
        values += (1 - full) * scores(cache / 'runs', split, chats, recipe)
    if full > 0:
        values += full * scores(cache / 'full', split, chats, recipe)
    return predict(chats, values, recipe.cutoff, margin=recipe.margin,
                   context=recipe.context, intent=recipe.intent)


def fit(train, evaluation, path, args):
    import torch
    from boost import train_boost
    from encoder import train_bert
    path.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(5)
    train_boost(train, evaluation, path)
    for seed, short in [(17, False), (71, True)]:
        train_bert(train, evaluation, path, args.device, args.model, seed, short)


def evaluate(val, cache, recipe):
    print('Порядок чисел в скобках: совпадения / прогнозы цен / эталоны цен')
    last = [c.spans[-1].price if c.spans else NONE for c in val]
    oracle = [c.target if any(s.price == c.target for s in c.spans) else NONE for c in val]
    report(val, last, 'Последняя')
    report(val, oracle, 'Потолок')
    for key in ('boost', 'bert_17_3'):
        raw = np.load(cache / 'runs' / f'{key}_val.npy')
        report(val, decode(val, raw, .45), key)
    raw = scores(cache / 'runs', 'val', val, recipe)
    report(val, predict(val, raw, recipe.cutoff, rules=False), 'Без правил')
    report(val, answers(val, cache, recipe, 'val'), 'С правилами')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--output', type=Path, default=Path('answer.csv'))
    parser.add_argument('--device', choices=['cpu', 'mps', 'cuda'], default='cpu')
    parser.add_argument('--model', help='Каталог с локальной копией RuBERT')
    parser.add_argument('--cache', type=Path, default=Path('runs'))
    parser.add_argument('--recipe', choices=RECIPES, default=DEFAULT)
    parser.add_argument('--reuse', action='store_true', help='Использовать рассчитанные оценки')
    parser.add_argument('--validate-only', action='store_true', help='Только оценка на val')
    args = parser.parse_args()
    recipe = RECIPES[args.recipe]
    train, val, test = [read_data(args.data, name) for name in ('train', 'val', 'test')]
    parts = [set(c.chat_id for c in data) for data in (train, val, test)]
    if len(set.union(*parts)) != sum(map(len, parts)):
        raise ValueError('Между выборками есть общие chat_id')
    print(f'Диалогов после очистки: {len(train)} / {len(val)} / {len(test)}')
    if not args.reuse:
        evaluation = {'val': val} if args.validate_only else {'val': val, 'test': test}
        fit(train, evaluation, args.cache / 'runs', args)
    evaluate(val, args.cache, recipe)
    if args.validate_only:
        return
    if recipe.refit and not args.reuse:
        fit(train + val, {'test': test}, args.cache / 'full', args)
    results = answers(test, args.cache, recipe, 'test')
    write_answer(test, results, args.output)
    report(test, results, args.recipe)
    print(f'{args.output} — проверено {len(test)} строк')


if __name__ == '__main__':
    main()
