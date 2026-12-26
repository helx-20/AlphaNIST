"""Reconstruct the raw and fixed-Adam projections from the two pinned training ledgers."""
from pathlib import Path
import sys
import json
import hashlib
import torch
import numpy as np
from failure_bits import EndIndex
from nade_direction import PINS, sha, source, checked
from whole_adam import extract, POLICY, DIM
from stream_order import FULL, ROOM, REF, FIRST, END, CLOCK, STOP
from informative_groups import TASKS, HISTORY, GROUPS, COLUMNS, fit, project, first_pair, matrix

BANK = '7b956cb0825e03b34334a2fb22e755da6a4b03bc908b2db01a630fb32d00f1b4'
INITIAL = '95749f4f496d9a0919d1e759340f18462284d2e994975c5f13e3a4d296b27bde'
CENTER = '786c75554baa06d8b445405fcbdae2b38554f118d899959ffdccd5a407701f13'
TABLE = {'ten': 'f998fcd05aef7e97f452364a8e165e0658d07fb50530695f5ca4b71495cb7061',
         'slot': '99d0674aa15cd824e2d70e3669546b0247152efdd8d338a18c12cd5fce0e5c32'}
PATH = 'data/target20/search/SearchGrowplainS74U36'
POOL = ('n', 'weight', 'failed', 'failed_weight', 'safety_weight', 'timeout_weight')
AC = ('n', 'weight', 'both_ok', 'afail', 'cfail', 'both_fail', 'weighted_disagree',
      'success_weight', 'rescue_weight')


def load(path, digest):
    assert sha(path) == digest, path.name
    return torch.load(path, map_location='cpu', weights_only=True)


def setup(jobs, root, work):
    shared = load(root/'target20/pool62/shared.pt', BANK)
    tasks = shared['cells'].numpy()%5
    assert list(TASKS) == shared['report']['tasks']
    assert tasks.shape == (262144,)
    assert np.bincount(tasks).tolist() == [51798, 50026, 52096, 54388, 53836]
    risk = load(root/'target20/search/SearchFlowplainS66U5000/risk-128000.pt', INITIAL)
    score = risk['scores'].numpy()
    assert score.shape == tasks.shape and ((score >= 0.) & (score <= 1.+1.e-6)).all()
    ckpt, = (jobs/'SearchGrowplainS72U5000/logs/rsl_rl/nist').glob('*/model_72000.pt')
    adam = extract(load(ckpt, POLICY))
    scale = (1./((adam.v*adam.b2/(1.-adam.b2**(adam.step+1))).sqrt()+adam.eps)).numpy()
    c = load(work/'streamCenter76fz20-run.pt', CENTER)
    assert c['actor'] == POLICY and c['indices'] == list(range(12000, 12016))
    a, b = [x.numpy() for x in c['centers']]
    assert a.shape == b.shape == scale.shape == (DIM,) and a.dtype == b.dtype == np.float64
    x = np.stack((a, a*scale))
    y = np.stack((b, b*scale))
    size = np.linalg.norm(x+y, axis=1)
    inner = np.einsum('ij,ij->i', x, y)
    np.testing.assert_allclose(inner[0], c['inner'][0][1], rtol=1.e-11)
    # Unit vectors in the transformed spaces. Apply to untransformed class sums.
    axis = (x+y)/size[:, None]
    axis[1] *= scale
    context = (tasks, score, inner, size, axis)
    return context, {b['initial'] for b in c['records']}


def history(z, tasks, q):
    order = z['order'].numpy()
    np.testing.assert_array_equal(np.sort(order), np.arange(FULL))
    rank = np.argsort(order)
    a = z['failure']
    resets = z['resets'].numpy()
    loc, slot = resets.astype(np.int64).T
    birth, lane = np.divmod(loc, FULL)
    assert (np.diff(loc) > 0).all() and loc[0] == 0 and loc[FULL-1] == FULL-1
    u = z['uniforms'].numpy()
    cdf = q.cumsum()
    cdf[-1] = 1.
    np.testing.assert_array_equal(np.searchsorted(cdf, u, side='right'), slot)
    target = .2/np.bincount(tasks)[tasks]
    weight = (target/q).astype('f4')
    np.testing.assert_array_equal(z['origin'].numpy(), weight[slot[:FULL]])
    np.testing.assert_array_equal(z['initial_task'].numpy(), tasks[slot[:FULL]])
    idx = EndIndex(a['end'].numpy(), a['bits'].numpy(), resets)
    key = lane*(END+1)+birth
    seq = np.argsort(key)
    assert (np.diff(key[seq]) > 0).all()
    finish = np.empty(len(slot), dtype=np.int64)
    finish[seq] = np.r_[birth[seq[1:]], 0]
    finish[finish == 0] = END+1
    assert (finish > birth).all()
    panels = [p for p in z['panels'] if p['t'] >= FIRST]
    assert [p['t'] for p in panels] == list(CLOCK)
    signals = np.stack([p['risk81'].numpy() for p in panels])
    assert signals.shape == (8, FULL, 3)
    assert ((signals >= 0.) & (signals <= 1.)).all()
    np.testing.assert_allclose(signals[:, :, :2].sum(2), signals[:, :, 2], atol=2.e-7, rtol=0)
    def gather(i):
        t, l, s = birth[i], lane[i], finish[i]-birth[i]
        code = idx.at(t, l, s)
        assert ((code != 2) | (s == 350)).all()
        peak = first_pair(signals[:, :, 2], t, l, s)
        return slot[i], code, s, weight[slot[i]].astype('f8'), peak
    window = (birth >= FIRST) & (birth < STOP)
    pool = gather(window & (rank[lane] >= REF+ROOM))
    ref = z['reference']
    ids = a['ids'].numpy()
    np.testing.assert_array_equal(ids, ref['birth'].numpy()*FULL+ref['lane'].numpy())
    np.testing.assert_array_equal(np.sort(ids), loc[window & (rank[lane] < REF)])
    obs = gather(np.searchsorted(loc, ids))
    for actual, v in zip(obs[:4], (ref['slot'], a['code'], ref['steps'], ref['weight']), strict=True):
        np.testing.assert_array_equal(actual, v.numpy())
    ids3 = z['coupling']['lanes'].numpy()
    ends3 = z['coupling']['outcomes'].numpy()
    dur = z['steps'].numpy()
    start = np.concatenate([np.full(len(p['src'])//2, p['t'], int) for p in panels])
    age = np.concatenate([p['ages'][::2].numpy() for p in panels])
    src = np.concatenate([p['src'][::2].numpy() for p in panels])
    np.testing.assert_array_equal(ids3[:, 0], src)
    np.testing.assert_array_equal(idx.at(np.broadcast_to(start[:, None], dur.shape), ids3, dur), ends3)
    assert (rank[src] >= REF+ROOM).all() and (rank[ids3[:, 1:]] >= REF).all()
    assert (rank[ids3[:, 1:]] < REF+ROOM).all()
    root = np.searchsorted(loc, (start-age)*FULL+src)
    assert len(np.unique(root)) == len(root)
    np.testing.assert_array_equal(key[root], src*(END+1)+start-age)
    np.testing.assert_array_equal(finish[root], start+dur[:, 0])
    ac = (slot[root], ends3[:, 0], ends3[:, 2], weight[slot[root]].astype('f8'))
    return obs, pool, ac


def card(z, context, q):
    tasks, _, inner, size, axis = context
    obs, pool, ac = history(z, tasks, q)
    _, code, t, w, _ = obs
    a = z['failure']
    norm, value = a['norm'].numpy(), z['reference']['values'].numpy()
    x = project(norm, value, t, w, inner, size)
    reconstructed = np.stack([x[code == j].sum(0) for j in range(3)])
    direct = a['vectors'].numpy() @ axis.T
    err = np.max(np.abs(reconstructed-direct)/np.maximum(1., np.abs(direct)), axis=0)
    assert (err < 1.e-7).all(), err
    return (*obs, norm, x), pool, ac, err


def join(records):
    return tuple(np.concatenate(v) for v in zip(*records, strict=True))


def collect(jobs, work, law, context, used):
    q = np.load(work/f'fixed72-{law}.npy', allow_pickle=False)
    assert q.dtype == np.float64 and q.shape == (262144,) and q.min() > 0.
    assert hashlib.sha256(q.astype('<f8').tobytes()).hexdigest() == TABLE[law]
    records, desc = source(work, law)
    m = checked(work/f'mirror{law}76formal.json', PINS[law][0])
    assert m['policy'] == desc['policy'] == POLICY and m['actual'] == TABLE[law]
    assert m['center']['sha'] == desc['center'] == CENTER
    assert m['times'] == list(CLOCK) and m['reference_window'] == [FIRST, STOP]
    version, begin = (41, 27100) if law == 'ten' else (42, 28100)
    folder = jobs/f'FzJudgeFirstfz{version}'/PATH
    rows = []
    for i, rec in enumerate(records):
        assert rec['initial'] not in used
        used.add(rec['initial'])
        index, rank = begin+i//2, i%2
        assert (rec['index'], rec['rank']) == (index, rank)
        z = load(folder/f'fit-{index}-{rank}.pt', rec['file'])
        obs, pool, ac, err = card(z, context, q)
        assert [len(v[0]) for v in (obs, pool, ac)] == [rec[k] for k in ('reference', 'new', 'union')]
        rows.append((obs, pool, ac, err))
        del z
    assert len(rows) == 192
    paired = [join([rows[j][0], rows[j+1][0]]) for j in range(0, len(rows), 2)]
    return paired, join([r[1] for r in rows]), join([r[2] for r in rows]), np.max([r[3] for r in rows], axis=0)

def assess(cases, pool, pairs, rule, err):
    def combine(seq):
        t = np.asarray(seq)
        return np.vstack([t.sum(axis=0), t]).tolist()
    rows = []
    per_task = []
    for slot, code, t, w, peak, norm, x in cases:
        hit = rule.labels(slot, code, t, peak)
        rows.append(matrix(hit, t, w, norm, x))
        task = rule.tasks[slot]
        per_task.append([matrix({k: v & (task == j) for k, v in hit.items()}, t, w, norm, x)
                         for j in range(5)])
    rows = np.stack(rows)
    task_sum = np.stack(per_task).sum(0)
    np.testing.assert_allclose(task_sum.sum(0), rows.sum(0), rtol=1.e-10, atol=1.e-7)
    # History is known at birth; the actual C outcome is not used for selection.
    slot, code, t, w, peak = pool
    failed = code != 0
    z = np.column_stack([np.ones(len(w)), w, failed, w*failed, w*(code == 1), w*(code == 2)])
    h = rule.history[slot]
    origin = combine([z[h == j].sum(0) for j in range(len(HISTORY))])
    slot, a, c, w = pairs
    f, g = a != 0, c != 0
    ac = np.column_stack([np.ones(len(w)), w, ~f & ~g, f & ~g, ~f & g, f & g, w*(f != g),
                          w*(~f), w*(~f & g)])
    h = rule.history[slot]
    paired = combine([ac[h == j].sum(0) for j in range(len(HISTORY))])
    return dict(rows=rows.tolist(), by_task=task_sum.tolist(), pool=origin, ac=paired,
                max_error=err.tolist())


def run(jobs, root, work):
    context, used = setup(jobs, root, work)
    tasks, score, inner, size, _ = context
    assert len(used) == 32
    cases, pool, pairs, err = collect(jobs, work, 'ten', context, used)
    rule = fit(tasks, score, *pool)
    history = rule.history.astype('<i8')
    cuts = dict(initial=rule.initial.tolist(), duration=rule.duration.tolist(), early=rule.early.tolist(),
                histogram=[np.bincount(history[tasks == j], minlength=len(HISTORY)).tolist() for j in range(5)],
                signature=hashlib.sha256(history.tobytes()).hexdigest())
    ten = assess(cases, pool, pairs, rule, err)
    cases, pool, pairs, err = collect(jobs, work, 'slot', context, used)
    slot = assess(cases, pool, pairs, rule, err)
    assert len(used) == 32+384
    return dict(registered='ea248e4', files=PINS, actor=POLICY, bank=BANK, initial=INITIAL, center=CENTER,
                sources=TABLE, starts=len(used), inner=inner.tolist(), size=size.tolist(),
                tasks=TASKS, groups=GROUPS, fields=COLUMNS, history=('all',)+HISTORY, pool_fields=POOL,
                pair_fields=AC, cuts=cuts, ten=ten, slot=slot)


if __name__ == '__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(*map(Path, sys.argv[1:])), allow_nan=False, separators=(',', ':')))
