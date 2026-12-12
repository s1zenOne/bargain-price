"""По одной оценке на маркер цены в контекстном окне RuBERT."""
import random
import re
import time
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

from decision import decode, report
from features import clean, numerical, positive

MODEL = 'cointegrated/rubert-tiny2'
REVISION = 'e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae'
TOPIC = dict(Goods='товар', Transport='транспорт', Realty='недвижимость', Services='услуга')


def load_bert(path):
    kwargs = {} if path else dict(revision=REVISION)
    return (AutoTokenizer.from_pretrained(path or MODEL, **kwargs),
            AutoModel.from_pretrained(path or MODEL, **kwargs))


def marked_text(chat, short=False):
    """Метки стоят только в репликах покупателя. Суммы продавца видны как контекст."""
    output = []
    for i, msg in enumerate(chat.messages):
        raw = msg['text'].replace('[MASK]', '      ').replace('[mask]', '      ')
        for s in reversed(chat.spans):
            if s.turn == i:
                raw = raw[:s.start] + ' [MASK] ' + raw[s.start:]
        text = clean(raw).replace('[mask]', '[MASK]')
        if short:
            text = re.sub(r'\d{3,}', lambda m: '1' + '0' * (len(m[0]) - 1), text)
            text = re.sub(r'\b(?:здравствуйте|добрый день|доброе утро|добрый вечер)\b', '', text)
        if text:
            role = 'продавец' if msg['side'] else 'покупатель'
            output.append(f'{role}: {text}')
    return ' [SEP] '.join(output)


@dataclass
class Window:
    ids: list
    positions: list
    indexes: list


def windows(chats, tok, short, limit=128):
    """В длинных чатах оставляем вокруг каждой группы меток и левый, и правый контекст."""
    subset = [c for c in chats if c.spans]
    prefix = {v: tok.encode(t, add_special_tokens=True) for v, t in TOPIC.items()}
    texts = [marked_text(c, short) for c in subset]
    data = tok(texts, add_special_tokens=False, return_attention_mask=False,
               return_token_type_ids=False, verbose=False)['input_ids']
    items, features, labels = [], [], []
    for chat, ids in zip(subset, data, strict=True):
        lead = prefix[chat.vertical]
        width = limit - len(lead) - 1
        positions = [i for i, t in enumerate(ids) if t == tok.mask_token_id]
        if len(positions) != len(chat.spans):
            raise ValueError(f'Некорректное число меток в диалоге {chat.chat_id}')
        start = 0
        while start < len(positions):
            left = max(0, min(len(ids) - width, positions[start] - width // 2))
            right = left + width
            end = start + 1
            while end < len(positions) and positions[end] < right - (0 if right >= len(ids) else 24):
                end += 1
            indices = list(range(len(features) + start, len(features) + end))
            items.append(Window(lead + ids[left:right] + [tok.sep_token_id],
                                [p - left + len(lead) for p in positions[start:end]], indices))
            start = end
        for span in chat.spans:
            features.append(numerical(chat, span))
            labels.append(positive(chat, span))
    return items, np.asarray(features, np.float32), np.asarray(labels, np.float32)


def batches(dataset, size, rng=None):
    rows, feats, labels = dataset
    rows = list(rows)
    if rng:
        rng.shuffle(rows)
    rows.sort(key=lambda r: (len(r.ids) - 1) // 16)
    groups = [rows[i:i+size] for i in range(0, len(rows), size)]
    if rng:
        rng.shuffle(groups)
    for group in groups:
        width = ((max(len(r.ids) for r in group) + 15) // 16) * 16
        ids = np.zeros((len(group), width), dtype=np.int64)
        where, index = [], []
        for i, row in enumerate(group):
            ids[i, :len(row.ids)] = row.ids
            where.extend(i * width + pos for pos in row.positions)
            index.extend(row.indexes)
        yield index, (ids, np.asarray(where), feats[index]), labels[index]


class OfferModel(nn.Module):
    def __init__(self, encoder, n_features):
        super().__init__()
        self.encoder = encoder
        # Большую матрицу слов не обновляем на сравнительно небольшой выборке.
        self.encoder.embeddings.requires_grad_(False)
        self.head = nn.Sequential(nn.Dropout(0.15),
                                  nn.Linear(encoder.config.hidden_size + n_features, 96),
                                  nn.GELU(), nn.Dropout(0.15), nn.Linear(96, 1))

    def forward(self, ids, where, feats):
        states = self.encoder(input_ids=ids, attention_mask=ids.ne(0)).last_hidden_state
        at_marker = states.flatten(0, 1).index_select(0, where)
        return self.head(torch.cat([at_marker, feats * 2], dim=1)).squeeze(-1)


@torch.no_grad()
def infer(model, dataset, device, size):
    model.eval()
    out = np.zeros(len(dataset[2]), dtype=np.float32)
    for index, values, _ in batches(dataset, size):
        logits = model(*(torch.from_numpy(a).to(device) for a in values))
        out[index] = logits.sigmoid().cpu().numpy()
    return out


def train_bert(train, evaluation, output, device, path=None, seed=17, short=False,
               epochs=4, size=48):
    started = time.monotonic()
    rng = random.Random(seed)
    torch.manual_seed(seed)
    tokenizer, backbone = load_bert(path)
    training = windows(train, tokenizer, short)
    datasets = {name: windows(chats, tokenizer, short) for name, chats in evaluation.items()}
    net = OfferModel(backbone, training[1].shape[1]).to(device)
    params = [dict(params=net.encoder.encoder.parameters(), lr=5e-5),
              dict(params=net.head.parameters(), lr=0.001)]
    opt = torch.optim.AdamW(params, weight_decay=0.01)
    steps = epochs * ((len(training[0]) + size - 1) // size)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1., (i + 1) / (steps * 0.06), 0.25 + (steps - i) / steps))
    print('RuBERT', seed, device, len(training[0]), 'окон', steps, 'шагов', flush=True)
    for epoch in range(1, epochs + 1):
        net.train()
        losses = []
        for _, values, y in batches(training, size, rng):
            opt.zero_grad(set_to_none=True)
            logits = net(*(torch.from_numpy(a).to(device) for a in values))
            loss = nn.functional.binary_cross_entropy_with_logits(logits, torch.from_numpy(y).to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step()
            schedule.step()
            losses.append(loss.detach())
        print(f'Эпоха {epoch}   loss {torch.stack(losses).mean().item():.5f}   '
              f'{time.monotonic() - started:.1f} с', flush=True)
        for name, chats in evaluation.items():
            scores = infer(net, datasets[name], device, size)
            np.save(output / f'bert_{seed}_{epoch}_{name}.npy', scores)
            report(chats, decode(chats, scores), name)
