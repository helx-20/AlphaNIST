"""Reconstruct the archived sample split. Never use the union of old nominations for validation."""
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from cycle_fit import PREFIX, read
from fork_tasks_read import PANELS, unit
from refit_panels import PARTS, sources, iterate, sha
from refit_head import fields
from refit_fit import signature, tensor_sha
from fork_head import fit_xy

AUDIT = 'af1cb8d498a5b4f7562801c7bb58dab18729fc837115b9a8af36cae0996a7edc'
PARTIAL = '7d98b0ce323ea3075deb01b84e44a4eb5143d25093b7d6976622581bda897222'
BLOCKS = {18: (9384, 9512), 12: (5000, 5064), 14: (7000, 7064)}


def first(net, x):
    a = ((x-net['mu'])/net['sd']).clamp(-10., 10.)
    return F.linear(a, net['layers.0.weight'], net['layers.0.bias']).relu()


def fitting(jobs, root):
    old, docs = sources(root)
    path = root/'refitHold76.json'
    assert sha(path) == AUDIT and json.loads(path.read_bytes())['partial'] == PARTIAL
    rows = []
    net = old['model']
    for k, i, rank, r, f, (y, w, *_) in iterate(jobs, docs, valid=False):
        assert (8000 <= i < 8192 if k == 0 else 9000 <= i < 9384)
        if not len(y):
            continue
        age = torch.full((len(y),), r['at'])
        u = fields(net, f['x'], f['val'], age)
        x = first(net, f['x'])
        assert torch.isfinite(x).all()
        rows.append((u, y, x, torch.full_like(age, i), torch.full_like(age, rank)))
    u, y, x, ix, rank = (torch.cat(t) for t in zip(*rows, strict=True))
    assert len(y) == 117509 and u.shape == (len(y), 267) and x.shape == (len(y), 256)
    stop = ((ix >= 8144) & (ix < 8192)) | (ix >= 9288)
    assert stop.any() and (~stop).any()
    params = fit_xy(u, y)
    assert signature(params) == PARTIAL
    meta = dict(input=tensor_sha(u,y,x,ix,rank), n=len(ix), inner=int((~stop).sum()),
                stop=int(stop.sum()), partial=PARTIAL, report=AUDIT, head=old['head'] if 'head' in old else docs[1]['head'])
    return net, u, y, x, stop, params, meta


def held(jobs, root):
    seen = set()
    lineage = set()
    for v, (lo, hi) in BLOCKS.items():
        name, pin, start, size = PANELS[v]
        file = root/(name+'76formal.json')
        assert sha(file) == pin
        doc = json.loads(file.read_bytes())
        rows = doc['records' if v == 18 else 'raw']
        lut = {(a['index'],a['rank']): a for a in rows}
        assert len(lut) == len(rows)
        for i in range(lo,hi):
            part = PARTS[(i-start)//size]
            path = jobs/('FzJudge'+part+'fz'+str(v))/PREFIX
            for rank in (0,1):
                e = lut[i,rank]
                r, h = read(path,i,rank,'judge')
                assert h == e['sha'] and r['index'] == i
                assert r['random'] == e.get('rng',e.get('random')) and r['random'] not in seen
                seen.add(r['random'])
                lineage.add(tuple(r[k] for k in ('actor','head','calibration','table','risk','nets')))
                assert r['head'] == doc['head'] and r['actor'] == doc['policy']
                pt = path/f'fit-{i}-{rank}.pt'
                assert sha(pt) == e['file'] == r['file']
                f = torch.load(pt,map_location='cpu',weights_only=True)
                unit(r,f,v)
                p = f['panel']
                pool = p['order'][256:]
                pool = pool[p['active'][pool]]
                label = torch.tensor(r['forks'], dtype=torch.double).reshape(-1,8)
                idx = torch.full((4096,),-1,dtype=torch.long)
                idx[f['src']] = torch.arange(len(label))
                j = idx[pool[:24]]
                assert len(j)==24 and (j>=0).all() and torch.equal(label[j,0],pool[:24])
                assert torch.tensor(r['members'],dtype=torch.bool)[j,r['rules'].index('random')].all()
                yield v, i, rank, r['at'], p, pool, label[j]
    assert len(seen) == 512 and len(lineage) == 1


def bundle(jobs, root, dest):
    """Local cache contains only the training partition. Keep its contents off git."""
    data = fitting(jobs,root)
    if not dest.exists():
        with dest.open('xb') as f:
            torch.save(data,f)
    cached = restore(dest)
    assert data[-1]==cached[-1]
    print('training partition', json.dumps(data[-1]), sha(dest), flush=True)


def restore(dest):
    data = torch.load(dest, map_location='cpu', weights_only=True)
    net, u, y, x, stop, params, meta = data
    assert signature(params)==PARTIAL and meta['report']==AUDIT and meta['partial']==PARTIAL
    assert int(stop.sum())==meta['stop'] and len(y)==117509==meta['n']
    return data


if __name__=='__main__':
    import sys
    torch.set_num_threads(2)
    bundle(Path(sys.argv[1]), Path.cwd(), Path(sys.argv[2]))
