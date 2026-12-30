"""Verify the changed shape indices against both the selected bodies and Newton's variant table."""
from pathlib import Path
import sys,json
import torch
from case_card import value
from matter_check import indices,summarize,CODE as OBSERVER
from matter_replay import LANES,BASE,digest
from mesh_replay import NATIVE,RIGID

COLLECT='5654baaf1ce065ab3835d69a466f7b325348cd02764156df773cd342fc0cad47'
ASSETS=('held_asset','fixed_asset','robot')
STAGES=('entry','ordinary','refill','same_held_asset','same_fixed_asset','before_restore','restore')


def tally(flat,datum,maps):
    result={}
    for asset,row in zip(ASSETS,maps,strict=True):
        x=flat[row]
        result[asset]=dict(total=x.numel(),default=int((x==.75).sum()),
                           sampled=int((x==datum[row]).sum()),different=int(((x!=.75)&(x!=datum[row])).sum()))
    return result


def changed(a,b,rows):
    hit=(a!=b)
    per=[int(hit[x].sum()) for x in rows]
    return per+[int(hit.sum())-sum(per)]


def call_info(call,last,body,rows):
    before=call['before']
    after=call['after']
    owners=call['indices'].long()
    choices=call['variants']
    current=call['new']
    assert owners.ndim==1 and owners.unique().numel()==len(owners)
    assert owners.min()>=0 and owners.max()<len(current)
    assert torch.equal(current[owners],choices)
    affected=torch.zeros_like(current,dtype=torch.bool)
    affected[owners]=True
    assert (current[~affected]==call['old'][~affected]).all()
    v=call['active'].long()
    table=call['materials']
    assert v.shape==body.shape==before.shape==after.shape
    used=(body>=0)&affected[body.clamp_min(0)]&(v>=0)
    assert v[used].max()<len(table)
    assert torch.equal(after[used],table[v[used]])
    assert torch.equal(before[~used],after[~used])
    return dict(phase=call['stage'],n=len(owners),same_id=int((call['old'][owners]==choices).sum()),
                gap=changed(last,before,rows),selected=[int(used[x].sum()) for x in rows],
                change=changed(before,after,rows),defaults=int((table[v[used]]==.75).sum()),
                shapes=int(used.sum()),stack=call['stack'][:6])


def audit(history,entries,calls):
    assert len(history)==3 and tuple(a['where'] for a in entries)==STAGES
    assert tuple(a[1]['asset'] for a in history)==ASSETS
    body=entries[0]['body']
    init=history[-1][1]['flat']
    rows=[z[1]['map'] for z in history]
    assert [tuple(a.shape) for a in rows]==[(LANES,1),(LANES,1),(LANES,3)]
    assert torch.cat(rows,1).unique().numel()==LANES*5
    for j,(left,right) in enumerate(history):
        assert torch.equal(right['flat'][rows[j]],right['selected'])
        assert torch.equal(init[rows[j]],right['selected'])
        if j:
            assert torch.equal(history[j-1][1]['flat'],left['flat'])
        if j<2:
            assert int((right['selected']==.75).sum())==0
            assert right['selected'].min()>=.4 and right['selected'].max()<=1.
        else:
            assert (right['selected']==.75).all()
    start=init
    events=[]
    states=[]
    queue=list(calls)
    for j,stage in enumerate(entries):
        phase='startup' if j==0 else stage['where']
        terms=stage['coefficients']
        raw=terms[0]['flat']
        idx=stage['binding']
        mu=stage['materials'][:,:,0]
        assert torch.equal(stage['body'],body)
        assert idx.shape==mu.shape==(LANES,14) and idx.min()>=0 and idx.max()<len(raw)
        assert mu.isfinite().all() and (mu>=0.).all()
        assert set(indices(terms,raw))==set(ASSETS)
        for k,cols in enumerate(([13],[12],[9,10,11])):
            assert torch.equal(idx[:,cols].sort(1).values,rows[k].sort(1).values)
        while queue and queue[0]['stage']==phase:
            a=queue.pop(0)
            info=call_info(a,start,body,rows)
            events.append(info)
            start=a['after']
        delta=changed(start,raw,rows)
        solver=(raw[idx]!=mu)
        states.append(dict(stage=stage['where'],gap=delta,raw=tally(raw,init,rows),
                           solver_gap=int(solver.sum()),solver=summarize(mu)))
        start=raw
        if phase in ('refill','before_restore'):
            assert torch.equal(raw,init)
        if phase in ('same_held_asset','same_fixed_asset'):
            ref=init.clone()
            ref[rows[0][::2]]=.75
            if phase=='same_fixed_asset':
                ref[rows[1][1::2]]=.75
            assert torch.equal(raw,ref)
            assert not solver.any()
            selected=[x for x in events if x['phase']==phase]
            assert len(selected)==1 and selected[0]['same_id']==selected[0]['n']==LANES//2
    assert not queue
    return dict(events=events,states=states,order=list(ASSETS)+['others'],
                draw=[summarize(v[1]['selected']) for v in history])


def review(root,suffix,g):
    assert len(suffix)==1 and suffix in 'abcd' and g in (0,1)
    f=root/'case120mesh'/('pilot'+suffix+'.pt')
    sig=digest(f)
    key='five-mesh120pilot'+suffix+'-8741'
    log=Path(key+'.log')
    lines=log.read_text(errors='replace').splitlines()
    assert lines.count(f'EVAL_VERIFIED {key} {g}')==lines.count(f'MECH_FINISH {key} {sig}')==1
    assert lines.count('MECH_SAVED pilot 1 '+sig)==1
    d=torch.load(f,map_location='cpu',weights_only=True)
    assert d['code']==COLLECT==digest(BASE/'mesh_replay.py')
    assert d['observer']==OBSERVER==digest(BASE/'matter_replay.py')
    assert d['native']==NATIVE and d['rigid']==RIGID
    assert lines.count(f"MESH_END {len(d['calls'])} {len(STAGES)}")==1
    result=audit(d['history'],d['checkpoints'],d['calls'])
    result.update(command=COLLECT,source=sig,log=digest(log),device=g,solver=NATIVE,asset=RIGID)
    return result


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(value(review(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))),indent=2,allow_nan=False))
