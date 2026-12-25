"""Independent checks for unchanged reset uniforms, selection ceilings and both arm identities."""
from hashlib import sha256
from pathlib import Path
import json
import re
import numpy as np


def events(lines,changes):
    by={}
    for row in lines:
        if not row.startswith('FIXED_BUFFER '):
            continue
        _,rank,tick,at,left,h=row.split()
        rank,tick,at,left=map(int,(rank,tick,at,left))
        assert rank in (0,1) and (rank,tick) not in by
        assert at>0 and left==(-at)%65536 and re.fullmatch('[0-9a-f]{64}',h)
        by[rank,tick]=dict(rank=rank,tick=tick,offset=at,cached=left,sha=h)
    output=[]
    for change in changes:
        assert change['tv']==0. and len(change['offsets'])==2
        for rank,pos in enumerate(change['offsets']):
            r=by.pop((rank,change['at']))
            assert pos==r['offset']
            output.append(r)
    assert not by
    return output


def cache(summary,rank,rows,q):
    consumed=summary['uniforms'].numpy()
    extra=summary['remaining_uniforms'].numpy()
    assert consumed.shape==(summary['total'],) and extra.shape==((-len(consumed))%65536,)
    assert consumed.dtype==extra.dtype==np.float64 and ((0<=extra)&(extra<1)).all()
    u=np.concatenate([consumed,extra])
    assert len(u)%65536==0
    assert all(np.array_equal(v.numpy(),q) for v in summary['versions'])
    use=[r for r in rows if r['rank']==rank]
    assert len(use)==2 and [v['tick'] for v in use]==summary['after']
    assert [v['offset'] for v in use]==summary['reset_offset']
    for v in use:
        pos,left=v['offset'],v['cached']
        assert 0<pos<=len(consumed) and left==(-pos)%65536
        assert sha256(u[pos:pos+left].tobytes()).hexdigest()==v['sha']
    return sha256(u.tobytes()).hexdigest()


def capacity(budget,shadow):
    assert budget.ndim==2 and budget.shape[1]==4 and budget.dtype.kind in 'iu'
    active,fresh,wish,k=budget.T
    assert (budget>=0).all() and (wish<=np.minimum(active,40)).all()
    potential=np.minimum(wish,fresh//2)
    assert (k==(0 if shadow else potential)).all()
    return int(potential.sum())


def local(data):
    from renew_plan import RULE,TAG,LIMIT,SHADOW
    from renew_rank import CENTER,FIT
    from more_plan import GATE,FIXED,RECEIPT,SEEDS
    from state_risk import digest
    assert data['fixed_tag']==TAG and (TAG=='fixedplain')==SHADOW
    assert data['rule']==RULE and data['fit']==FIT and data['center']==CENTER and data['limit']==LIMIT==40
    assert data['start']==data['parent']==RECEIPT['actor'] and data['initial_lr']==RECEIPT['lr']
    assert data['entropy_off']==0 and data['entropy_on']==data['updates']
    assert data['fixed_gate']==GATE and data['fixed_law']==FIXED['law']
    assert all(data['reference'][k]==FIXED[k] for k in ('table','ratio'))
    assert all(data['reference'][k]==RECEIPT[k] for k in ('risk','model'))
    for j,r in enumerate(data['ranks']):
        b=r['branches']
        assert r['seed']==SEEDS[j] and b['potential']>0
        assert b['copies']==b['skipped']==(0 if SHADOW else b['potential'])
        if SHADOW:
            assert b['empty']==b['decisions'] and b['second']['steps']==0
            assert r['raw_failures']==r['unique_failed_starts']
        else:
            assert b['cross_task']>0
    pilot=None
    if data['updates']!=36:
        p=Path(f'Renew{TAG.capitalize()}S{SEEDS[0]}U36.json')
        pilot=json.loads(p.read_bytes())
        assert pilot['log']==digest(p.with_suffix('.log'))
        for k in ('first','initial','fixed_gate','fixed_law','fixed_tag','parent','code'):
            assert pilot[k]==data[k]
    random=[]
    for j,a in enumerate(data['actions']):
        assert a['seed']==SEEDS[j] and len(a['actions'])==len(a['before'])==len(a['after'])==32
        assert a['after'][:-1]==a['before'][1:] and a['after'][-1]==a['update']
        if pilot:
            b=pilot['actions'][j]
            matched=a['before'][0]==b['before'][0]
            if matched:
                assert all(a[k]==b[k] for k in ('before','after','update'))
                assert a['actions'][0]==b['actions'][0]
            random.append(matched)
    return dict(pilot_stream=random,shadow=SHADOW,seed_order=list(SEEDS))
