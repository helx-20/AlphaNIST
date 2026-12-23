"""Lock the complete 48-way development ledger before new paired PPO updates."""
import hashlib
import json
from pathlib import Path
import re
import sys

from development_table import GRIDS,checked
from fixed_five import STAMP,SEEDS


WAVES=tuple(range(9,29))
STARTS=((142,144),(146,148))
# Hash the ordinary training model, log, success count and all five raw records.
BASELINE={'original':'4ab98a170e86b23a584bb2259fbd24181d2aee3b25f32574660148896bc2f3bf',
          'eight':'50d7c876dfbb1f2b958a9695c13d0bf16728150bf7600545bb3af5bd23569f4e'}


def signature(d):
    return hashlib.sha256(json.dumps(d,sort_keys=True).encode()).hexdigest()


def read_model(r,name):
    model=dict(**r['training'][name],records=[v['models'][name]['record'] for v in r['records']],
               success=r['totals'][name]['success'])
    for key in (['sha','log'] if name=='ordinary' else ['sha','log','training']):
        assert re.fullmatch('[a-f0-9]{64}',model[key])
    return model


def entry(r,w):
    checked(r,w)
    assert len(r['order'])==(5 if w<=12 else 3) and set(r['order'])==set(r['training'])
    assert set(r['contrasts'])==set(r['order'][1:])
    host=r['machine']
    baseline=read_model(r,'ordinary')
    assert signature(baseline)==BASELINE[host]
    rows=[]
    for i,m in enumerate(r['order'][1:]):
        data=read_model(r,m)
        net=data['success']-baseline['success']
        assert net==r['contrasts'][m]['net']
        rows.append(dict(wave=w,position=i,method=m,machine=host,net=net,**data))
    return baseline,rows


def winner(rows):
    assert len({(r['wave'],r['position']) for r in rows})==len(rows)
    assert len({r['method'] for r in rows})==len(rows)
    best=min(rows,key=lambda r:(-r['net'],r['wave'],r['position']))
    return best['method'] if best['net']>0 else None


def verify_ledger(data):
    assert data['manifest']==STAMP and data['seeds']==list(SEEDS)
    assert data['training_pairs']==[list(p) for p in STARTS]
    assert data['updates']==1000 and data['development_pair']==[66,67]
    assert data['selection']=='max_same_host_net_then_wave_then_position'
    assert {k:signature(v) for k,v in data['controls'].items()}==BASELINE
    assert [r['wave'] for r in data['reports']]==list(WAVES)
    assert len({r['digest'] for r in data['reports']})==20
    for r in data['reports']:
        assert re.fullmatch('[a-f0-9]{64}',r['digest'])
    rows=data['ordered']
    assert len(rows)==48
    assert [(r['wave'],r['position'],r['method']) for r in rows]==[
        (w,i,m) for w in WAVES for i,m in enumerate(GRIDS[str(w)])]
    for r in rows:
        machine='original' if r['wave']==11 else 'eight'
        assert r['machine']==machine and r['net']==r['success']-data['controls'][machine]['success']
        for k in ('training','sha','log'):
            assert re.fullmatch('[a-f0-9]{64}',r[k])
    all_rows=[*data['controls'].values(),*rows]
    assert len({r['sha'] for r in all_rows})==50
    assert all(len(r['records'])==5 for r in all_rows)
    records=[s for r in all_rows for s in r['records']]
    assert len(records)==len(set(records))==250
    assert all(re.fullmatch('[a-f0-9]{64}',s) for s in records)
    assert data['winner']==winner(rows)
    return data


def replay(root,w):
    """Replay every record, comparing the resulting file to the committed bytes."""
    from state_risk import digest
    from five_development import run
    from five_replay import check
    path=Path(__file__).parent/f'develop{w}.json'
    raw=path.read_bytes()
    r=json.loads(raw)
    stamp=digest(path)
    assert w in WAVES and hashlib.sha256(raw).hexdigest()==stamp
    if w==11:
        # Original machine has its model files and evaluation logs in place.
        assert digest(Path(path.name))==stamp
        assert run(root,w)==r
    else:
        # Recompute from the independent mirror, including all paired contrasts.
        assert check(root,w)==stamp
    return stamp,*entry(r,w)


def build(root):
    controls={}
    ordered=[]
    reports=[]
    for w in WAVES:
        stamp,baseline,rows=replay(root,w)
        host=rows[0]['machine']
        assert controls.setdefault(host,baseline)==baseline
        reports.append(dict(wave=w,digest=stamp))
        ordered.extend(rows)
    d=dict(manifest=STAMP,seeds=list(SEEDS),updates=1000,development_pair=[66,67],
           selection='max_same_host_net_then_wave_then_position',reports=reports,controls=controls,
           ordered=ordered,winner=winner(ordered),training_pairs=[list(p) for p in STARTS])
    return verify_ledger(d)


def locked(path,stamp):
    raw=path.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==stamp
    return verify_ledger(json.loads(raw))


if __name__=='__main__':
    import torch
    torch.set_num_threads(1)
    _,base,dest,*pin=sys.argv
    root=Path(base)
    path=Path(dest)
    if pin:
        previous=locked(path,pin[0])
        assert len(pin)==1 and previous==build(root)
    else:
        assert not path.exists()
        d=build(root)
        with path.open('x') as f:
            json.dump(d,f,indent=2,allow_nan=False)
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    print('SELECTION_VERIFIED',sha,locked(path,sha)['winner'])
