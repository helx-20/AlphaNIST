"""Read the two immutable archives in time order. Never use current outcomes for history."""
import sys
from pathlib import Path
import json
import hashlib
import torch
import numpy as np
from informative_source import setup, load, source, card, fit, PATH, TABLE, FULL, REF, ROOM, FIRST, STOP
from informative_stats import PIN, read
from history_groups import (classify_clocks, partition, update, strata, summarize,
                            SETS, CONTROL, CELL, CANDIDATE)


def digest(data, dtype):
    return hashlib.sha256(np.asarray(data, dtype=dtype).tobytes()).hexdigest()


def get_flags(z, pool, tasks, limit):
    first, lane = np.divmod(z['resets'].numpy()[:, 0].astype('i8'), FULL)
    rank = np.argsort(z['order'].numpy())
    hit = (first >= FIRST) & (first < STOP) & (rank[lane] >= REF+ROOM)
    np.testing.assert_array_equal(z['resets'].numpy()[hit, 1], pool[0])
    risk = np.stack([x['risk81'].numpy()[:, 2] for x in z['panels'] if x['t'] >= FIRST])
    cut = limit[tasks[pool[0]]]
    flags = classify_clocks(risk, lane[hit], first[hit], pool[2], cut, FIRST)
    np.testing.assert_array_equal(flags[1], pool[4] < 0)
    np.testing.assert_array_equal(flags[0] & ~flags[1], pool[4] >= cut)
    return flags


def entry(jobs, root, work):
    base = read(work/'infoSums84.json', PIN)
    context, used = setup(jobs, root, work)
    tasks, score = context[:2]
    p = .2/np.bincount(tasks)[tasks]
    records, blocks = [], []
    for law, v in [('ten', 41), ('slot', 42)]:
        q = np.load(work/f'fixed72-{law}.npy', allow_pickle=False)
        assert digest(q, '<f8') == TABLE[law]
        if law == 'slot':
            new = update(q, masks[4])
            changed = new/q
        for rec in source(work, law)[0]:
            assert rec['initial'] not in used
            used.add(rec['initial'])
            filename = 'fit-{}-{}.pt'.format(rec['index'], rec['rank'])
            z = load(jobs/f'FzJudgeFirstfz{v}'/PATH/filename, rec['file'])
            ref, pool, ac, _ = card(z, context, q)
            assert [len(a[0]) for a in (ref, pool, ac)] == [rec[k] for k in ('reference', 'new', 'union')]
            if law == 'ten':
                flags = get_flags(z, pool, tasks, np.array(base['cuts']['early']))
                records.append((*pool, *flags))
            else:
                blocks.append(summarize(ref, pool, masks, rule, cells, changed))
            del z
        if law == 'ten':
            assert len(records) == 192
            prior = [np.concatenate(t) for t in zip(*records, strict=True)]
            rule = fit(tasks, score, *prior[:5])
            assert digest(rule.history, '<i8') == base['cuts']['signature']
            for key in ('duration', 'initial', 'early'):
                np.testing.assert_array_equal(getattr(rule, key), base['cuts'][key])
            slot = prior[0]
            alert = prior[5] | (prior[2] > rule.duration[tasks[slot]])
            masks, count = partition(rule.history == 5, slot, alert, *prior[6:])
            ok = rule.labels(slot, prior[1], prior[2], prior[4])['ordinary']
            observed = np.bincount(slot[ok], minlength=len(tasks))
            np.testing.assert_array_equal(masks[4], masks[1] & (observed == count))
            np.testing.assert_array_equal(count.sum(), base['ten']['pool'][0][0])
            cells, mass, overlap = strata(tasks, count, masks, p)
            del records, prior
    assert len(used) == base['starts'] and len(blocks) == 192
    pool, layer, ref = [np.stack(c).reshape(96, 2, *c[0].shape).sum(1)
                        for c in zip(*blocks, strict=True)]
    summary = masks.astype('f8') @ np.column_stack((np.ones(len(tasks)), p, q, new))
    return dict(parent=PIN, plan='d062f17', masks=digest(masks, 'u1'), table=digest(new, '<f8'),
                prior_count=int(count.sum()), groups=SETS, population=summary.tolist(),
                strata=mass.tolist(), common=overlap.tolist(), fields=[CANDIDATE, CELL, CONTROL],
                pool=pool.tolist(), layer=layer.tolist(), ref=ref.tolist())


if __name__ == '__main__':
    torch.set_num_threads(2)
    print(json.dumps(entry(*map(Path, sys.argv[1:])), allow_nan=False, separators=(',', ':')))
