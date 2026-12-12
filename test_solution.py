"""Синтетические примеры. CSV курса для тестов не нужны."""
import tempfile
import unittest
from pathlib import Path

from prices import (Chat, NONE, VERTICALS, check_answer, find_spans, metrics,
                    write_answer)
from rerank import price_value, predict, relative, select


def chat(*texts, target=NONE, vertical='Goods', key='007'):
    messages = [dict(side=bool(i % 2), text=t) for i, t in enumerate(texts)]
    return Chat(key, vertical, messages, target, list(find_spans(messages)))


class PriceTests(unittest.TestCase):
    def test_exact_text(self):
        for price in ['12,5к', '35 ТЫС', '13 тысяч', '1 500 000 руб', '25 т.р.',
                      'шесть сотен', '55  000₽', '1.5 млн', '3\xa0000\xa0₽', '1 лям']:
            with self.subTest(price=price):
                c = chat(f'Ну максимум {price}?')
                self.assertEqual([s.price for s in c.spans], [price])

    def test_seller_and_meta(self):
        c = chat(r'<PERSON_NAME-#23> Торг? \uD83D\uDE05', 'За 14 тысяч отдам', 'Дорого')
        self.assertEqual(c.spans, [])
        self.assertEqual(select(c, [], .4), NONE)

    def test_highest_offer(self):
        c = chat('Даю 12 000', 'За 14?', 'Ну тогда 13к')
        self.assertEqual(select(c, [.85, .79], .4), '13к')
        self.assertAlmostEqual(relative(price_value('45 000'), price_value('40')), 1.125)
        self.assertEqual(price_value('1,5 млн'), 1500000)

    def test_budget_range(self):
        c = chat('Бюджет 8–12 тысяч')
        self.assertEqual(select(c, [.82, .71], .4), '12 тысяч')

    def test_discount_and_exchange(self):
        for text in ['Скинете 500 рублей?', 'Обмен с доплатой 2000?', 'Сверху 200₽ доплачу']:
            self.assertEqual(select(chat(text), [.92], .4), NONE)
        self.assertEqual(select(chat('За 500 рублей заберу'), [.70], .4), '500 рублей')

    def test_context(self):
        for text in ['Давайте начнём по времени в 10–11', 'Размер 42 подойдёт?', 'Пробег 170']:
            c = chat(text)
            self.assertEqual(select(c, [.85] * len(c.spans), .4, context=True, intent=True), NONE)

    def test_unusual_spacing(self):
        c = chat("Продадите за 21' 000?")
        self.assertEqual(select(c, [.85, .01], .4, context=True, intent=True), "21' 000")

    def test_accepted_and_rejected(self):
        c = chat('За 3000 куплю', 'Давайте за 3500', '3500 слишком дорого')
        self.assertEqual(select(c, [.72, .87], .40), '3000')

    def test_vertical_threshold(self):
        chats = [chat('1500?', vertical=v) for v in VERTICALS]
        self.assertEqual(predict(chats, [.42] * 4, [.4, .45, .4, .5]), ['1500', NONE, '1500', NONE])

    def test_score_exact_and_macro(self):
        examples = [chat(target=t) for t in ['13 тысяч', NONE, '8.5к', 'шесть сотен', NONE]]
        preds = ['13 тысяч', '1 лям', '8к', NONE, NONE]
        for v in VERTICALS[1:]:
            examples.append(chat(vertical=v, target='100'))
            preds.append('100')
        rows, macro = metrics(examples, preds)
        self.assertEqual([rows['Goods'][k] for k in ('C', 'P', 'T')], [1, 3, 3])
        self.assertAlmostEqual(macro, (1/3 + 3) / 4)

    def test_csv(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / 'answer.csv'
            cases = [chat('Дам 12,5к'), chat('Сколько?', 'Только 200', key='008')]
            write_answer(cases, ['12,5к', NONE], p)
            self.assertIn('007,"12,5к"', p.read_text(encoding='utf-8'))
            for bad in ['007,NONE\n007,NONE', '7,NONE\n008,NONE',
                        '007,\n008,NONE', '007,NONE\n008,200', '007,NONE']:
                p.write_text('chat_id,target_price\n' + bad, encoding='utf-8')
                with self.assertRaises(ValueError):
                    check_answer(cases, p)


if __name__ == '__main__':
    unittest.main()
