"""Pretrain the pinned nanoTabPFN architecture on a diverse teaching prior.

This is a locally trained educational checkpoint, not the paper's weights.
The official Figshare prior could not be downloaded in this environment.
No bear evaluation outcomes or the displayed context are used for training.
"""
import json
import math
import time
from pathlib import Path

import torch
from model import NanoTabPFNModel

HERE = Path(__file__).resolve().parent
CONFIG = dict(embedding_size=96, num_attention_heads=4, mlp_hidden_size=192,
              num_layers=3, num_outputs=2)
SEED = 4728
STEPS = 3000
BATCH = 16
torch.set_num_threads(2)
torch.manual_seed(SEED)
generator = torch.Generator().manual_seed(SEED + 1)


def draw_tasks(batch, context, queries, features, rng):
    """Fresh latent mechanism per table; four families and irrelevant columns."""
    n = context + queries
    z = torch.randn(batch, n, features, generator=rng)
    binary = torch.rand(batch, 1, features, generator=rng) < .5
    z = torch.where(binary, torch.where(z > 0, 1., -1.), z)
    first = torch.randint(features, (batch,), generator=rng)
    second = (first + torch.randint(1, features, (batch,), generator=rng)) % features
    pick = torch.arange(batch)
    a, b = z[pick, :, first], z[pick, :, second]
    sign = torch.where(torch.rand(batch, 1, generator=rng) < .5, 1., -1.)
    strength = .7 + 2.0 * torch.rand(batch, 1, generator=rng)
    intercept = torch.randn(batch, 1, generator=rng) * .65
    family = torch.randint(4, (batch,), generator=rng)

    # Sparse logistic linear models.
    linear = strength * (a + .6 * torch.randn(batch, 1, generator=rng) * b)
    # Products include binary equality/XOR and continuous interactions.
    interaction = strength * a * b + .25 * torch.randn(batch, 1, generator=rng) * a
    # Random shallow MLPs: separate sampled weights for every synthetic table.
    hidden = torch.tanh(torch.bmm(z, torch.randn(batch, features, 8, generator=rng))
                        / math.sqrt(features) + torch.randn(batch, 1, 8, generator=rng))
    neural = torch.bmm(hidden, torch.randn(batch, 8, 1, generator=rng)).squeeze(-1)
    neural = strength * neural / 2
    # Random four-leaf threshold trees, including interactions and additive cases.
    thresholds = torch.randn(batch, 2, generator=rng) * .6
    leaves = (a > thresholds[:, :1]).long() * 2 + (b > thresholds[:, 1:]).long()
    leaf_logits = torch.randn(batch, 4, generator=rng) * 1.7
    tree = torch.gather(leaf_logits, 1, leaves)
    choices = torch.stack([linear, interaction, neural, tree], dim=-1)
    score = choices.gather(2, family[:, None, None].expand(batch, n, 1)).squeeze(-1)
    probability = torch.sigmoid(intercept + sign * score)
    y = (torch.rand(batch, n, generator=rng) < probability).float()

    # Independent units and location changes; the model normalizes from context.
    scale = torch.exp(torch.randn(batch, 1, features, generator=rng) * .6)
    location = torch.randn(batch, 1, features, generator=rng) * 2
    x = z * scale + location
    return x, y, probability


if __name__ == '__main__':
    model = NanoTabPFNModel(**CONFIG)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.001)
    history = []
    start = time.monotonic()
    model.train()
    for step in range(1, STEPS + 1):
        features = int(torch.randint(2, 6, (), generator=generator))
        context = [8, 12, 16, 24][int(torch.randint(4, (), generator=generator))]
        x, y, _ = draw_tasks(BATCH, context, 8, features, generator)
        lr = .001 * min(1., step / 100) * (.15 + .85 * (1 + math.cos(math.pi * step / STEPS)) / 2)
        for group in optimizer.param_groups:
            group['lr'] = lr
        logits = model((x, y[:, :context]), context)
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 2), y[:, context:].long().reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        if step % 100 == 0:
            record = dict(step=step, loss=float(loss), seconds=round(time.monotonic() - start, 2))
            history.append(record)
            print(json.dumps(record), flush=True)
            torch.save(dict(state_dict=model.state_dict(), config=CONFIG, seed=SEED,
                            steps=step, history=history), HERE / 'checkpoint.pt')
    (HERE / 'training-history.json').write_text(json.dumps(history, indent=2) + '\n')
