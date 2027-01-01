"""CPU-only Risk(3) fine tuning on two clean collector shards. Requires PyTorch only."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

SEED, BATCH, LR = 454731, 2048, 1e-4
SLOTS = 262127
COMMON = ('actor', 'screen', 'bank', 'collector', 'engine', 'repeat')


class Risk(nn.Module):
    """Same buffers, names and forward as official/state_risk.py, without simulator imports."""
    def __init__(self, outputs=3):
        super().__init__()
        self.register_buffer('mu', torch.zeros(294))
        self.register_buffer('sd', torch.ones(294))
        self.layers = nn.Sequential(nn.Linear(294, 256), nn.ReLU(), nn.Linear(256, 256),
                                    nn.ReLU(), nn.Linear(256, outputs))

    def forward(self, x):
        return self.layers(((x-self.mu)/self.sd).clamp(-10, 10))


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


def signature(state):
    h = hashlib.sha256()
    for k, x in sorted(state.items()):
        h.update(f'{k} {x.dtype} {list(x.shape)}'.encode())
        h.update(x.contiguous().numpy().tobytes())
    return h.hexdigest()


def load(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def read(files):
    parts, sources = [], []
    for rank, path in enumerate(files):
        d = load(path)
        x, m = d['x'], d['meta']
        require(d['rank'] == rank and d['repeat'] == 4, 'rank/repeat')
        require(m.dtype == torch.int32 and m.shape == (len(x), 6) and len(m), 'meta')
        require(x.dtype == torch.float32 and x.shape == (len(m), 2, 294), 'x')
        require(all(torch.isfinite(b).all() for b in x.split(8192)), 'nonfinite input')
        info = {k: d[k] for k in COMMON + ('rank', 'seed', 'steps')}
        if rank:
            for k in COMMON:
                require(info[k] == sources[0][k], f'inconsistent {k}')
        sources.append(dict(info, sha=digest(path), paths=len(m)))
        parts.append((x, m))
    return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts]), sources


def split(m, expected=SLOTS):
    slot, length, age, y, force, task = m.long().T
    require(((slot >= 0) & (slot < 262144)).all(), 'slot range')
    require(((age >= 0) & (age < length)).all(), 'frame age')
    require(((y >= 0) & (y <= 2) & (force >= 0) & (force <= 1)).all(), 'label')
    require(((task >= 0) & (task < 5)).all(), 'task')
    ids, counts = slot.unique(sorted=True, return_counts=True)
    require(len(ids) == expected and (counts == 4).all(), 'slot count or multiplicity')
    order = slot.argsort().view(-1, 4)
    tasks = task[order[:, 0]]
    require((task[order] == tasks[:, None]).all(), 'inconsistent task within slot')
    groups = torch.empty(len(ids), dtype=torch.long)
    for t in range(5):
        ii = torch.where(tasks == t)[0]
        require(len(ii) >= 3, 'too few slots for task')
        g = torch.Generator().manual_seed(SEED+t)
        ii = ii[torch.randperm(len(ii), generator=g)]
        h = max(1, round(len(ii)*.2))
        v = max(1, round((len(ii)-h)*.2))
        groups[ii[:h]], groups[ii[h:h+v]], groups[ii[h+v:]] = 2, 1, 0
    return {name: order[groups == k].flatten().sort().values
            for k, name in enumerate(('train', 'validation', 'held'))}


def weights(t):
    return .2 / torch.bincount(t, minlength=5).double()[t]


def stats(m):
    slot, _, _, y, force, task = m.long().T
    ids = slot.unique(sorted=True)
    return dict(paths=len(m), slots=len(ids), slot_sha=hashlib.sha256(ids.numpy().tobytes()).hexdigest(),
                task_slots=(torch.bincount(task)//4).tolist(), force=int(force.sum()),
                classes=torch.bincount(y, minlength=3).tolist(),
                mass=torch.zeros(3, dtype=torch.double).index_add_(0, y, weights(task)).tolist())


def metrics(logits, y, t):
    """Task-stratified top 1%. Share boundary mass uniformly across tied scores."""
    logits = logits.double()
    require(torch.isfinite(logits).all(), 'nonfinite logits')
    ce = F.cross_entropy(logits, y, reduction='none')
    s = logits.softmax(1)[:, 1:].sum(1)
    bad = (y != 0).double()
    brier = (s-bad).square()
    w = weights(t)
    rows = []
    for task in range(5):
        i = torch.where(t == task)[0]
        cap = len(i)/100
        cutoff = s[i].topk((len(i)+99)//100).values[-1]
        above, tied = s[i] > cutoff, s[i] == cutoff
        take = above.double() + tied.double()*((cap-int(above.sum()))/int(tied.sum()))
        require(abs(float(take.sum())-cap) < 1e-8, 'top mass')
        hit = float((take*w[i]) @ bad[i])
        total = float(w[i] @ bad[i])
        rows.append(dict(task=task, paths=len(i), failures=int(bad[i].sum()),
                         log_loss=float(ce[i].mean()), failure_brier=float(brier[i].mean()),
                         mass=.002, bad=total, hit=hit, top_rate=hit/.002,
                         coverage=hit/total if total else None))
    total, hit = (sum(r[k] for r in rows) for k in ('bad', 'hit'))
    return dict(log_loss=float(w @ ce), failure_brier=float(w @ brier),
                top_rate=hit/.01, coverage=hit/total if total else None, tasks=rows)


@torch.no_grad()
def score(net, x, m, ids, full=False):
    net.eval()
    y, t = m[ids, 3].long(), m[ids, 5].long()
    out = {}
    for j, key in enumerate(('initial', 'uniform')):
        logits = torch.cat([net(x[b, j]) for b in ids.split(8192)])
        if full:
            out[key] = metrics(logits, y, t)
        else:
            ce = F.cross_entropy(logits.double(), y, reduction='none')
            require(torch.isfinite(ce).all(), 'validation loss')
            out[key] = float(weights(t) @ ce)
    return out if full else sum(out.values())/2


def fit(old_path, files, epochs=8, expected=SLOTS):
    require(epochs > 0 and len(files) == 2, 'epochs/files')
    old = load(old_path)['model']
    net = Risk(3)
    net.load_state_dict(old, strict=True)
    first = signature(old)
    require(signature(net.state_dict()) == first and (net.sd > 0).all()
            and all(torch.isfinite(v).all() for v in old.values()), 'old model')
    x, m, sources = read(files)
    groups = split(m, expected)
    train, val, held = (groups[k] for k in ('train', 'validation', 'held'))
    # Unit mean over the full training set. Never renormalize by a minibatch's task mix.
    w = (weights(m[train, 5].long())*len(train)).float()
    g = torch.Generator().manual_seed(SEED)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    history = [score(net, x, m, val)]
    best, state = 0, old
    for epoch in range(1, epochs+1):
        net.train()
        for b in torch.randperm(len(train), generator=g).split(BATCH):
            i = train[b]
            logits = net(x[i].flatten(0, 1))
            y = m[i, 3].long().repeat_interleave(2)
            ce = F.cross_entropy(logits, y, reduction='none').view(-1, 2).mean(1)
            loss = (ce*w[b]).sum()/BATCH
            require(torch.isfinite(loss), 'training loss')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        history.append(score(net, x, m, val))
        if history[-1] < history[best]:
            best, state = epoch, copy.deepcopy(net.state_dict())
        print(f'epoch={epoch} validation={history[-1]:.9g} best={best}', flush=True)
    require(all(torch.equal(net.state_dict()[k], old[k]) for k in ('mu', 'sd')), 'buffers')
    require(all(torch.isfinite(v).all() for v in state.values()), 'selected model')
    # Lock selection before either held-out evaluation.
    net.load_state_dict(old)
    before = score(net, x, m, held, full=True)
    net.load_state_dict(state)
    after = score(net, x, m, held, full=True)
    summary = dict(seed=SEED, lr=LR, batch=BATCH, epochs=epochs, best_epoch=best,
                   threads=torch.get_num_threads(), sources=sources, old_sha=digest(old_path),
                   previous=first, current=signature(state), validation_ce=history,
                   split_rule='per task sorted slot ids shuffled seed+task; 20% held then 20% remaining validation',
                   metric_rule='equal tasks; CE 3 classes; Brier and top 1% for any failure; fractional ties per task',
                   splits={k: stats(m[i]) for k, i in groups.items()}, before=before, after=after)
    return dict(model=state, summary=summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('old', 'rank0', 'rank1', 'result', 'report'):
        p.add_argument(name, type=Path)
    p.add_argument('--epochs', type=int, default=8)
    p.add_argument('--threads', type=int, default=min(torch.get_num_threads(), 8))
    p.add_argument('--expected-slots', type=int, default=SLOTS, help='override for synthetic or pilot data')
    a = p.parse_args()
    require(len({f.resolve() for f in (a.old, a.rank0, a.rank1, a.result, a.report)}) == 5,
            'duplicate paths')
    torch.set_num_threads(a.threads)
    result = fit(a.old, [a.rank0, a.rank1], a.epochs, a.expected_slots)
    report = json.dumps(result['summary'], indent=2, allow_nan=False)
    torch.save(result, a.result)
    a.report.write_text(report+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
