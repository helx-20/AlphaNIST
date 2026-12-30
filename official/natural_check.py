"""Read the marker after all contacts and count confirmations separately for each matrix."""
from pathlib import Path
import json,sys
import torch
from natural_replay import WIDTH,HORIZON,SENTINEL,BASELINE,KEYS,MODEL,GUARD,FIVE,BANK,BASE,digest

CODE='d7850d108706bbc84312fa0f636c645e1756e0fb22ef7d8f8a87b052eedbc9dc'
TYPES=('no_reset','same_variant','new_variant')
SURFACES=('model','solver')
ASSETS=('object','fixture')


def summarize(t,N,marker):
    n=len(t['end'])
    assert bool(t['marker'])==marker
    rows,ages,end=t['mesh'],t['ages'],t['end']
    assert rows.shape==ages.shape==(n+1,N) and end.shape==(n,N)
    flags=t['events']
    assert flags.shape==(n,N,len(KEYS)) and not flags[:,:,0].any()
    assert flags.dtype==end.dtype==torch.bool and torch.equal(flags.any(2),end)
    assert rows.min()>=0 and ages[0].count_nonzero()==0
    assert (ages[1:]==torch.where(end,0,ages[:-1]+1)).all()
    assert ages.max()<HORIZON
    changed=rows[1:]!=rows[:-1]
    assert not (changed&~end).any()
    paused=[~end,end&~changed,end&changed]
    a=t['before']
    b=t['after']
    assert a.shape==b.shape==(n,N,2,2)
    assert a.dtype==b.dtype==torch.float32 and b.isfinite().all() and a.isfinite().all()
    assert (a==torch.tensor(SENTINEL if marker else (.75,.75))).all()
    z=(b==.75)
    kept=(b==a)
    other=~(z|kept)
    disagree=b[:,:,0]!=b[:,:,1]
    def count(v):
        return v.long().sum(0).tolist()
    def data(m):
        return dict(total=int(m.sum()),touched=int(m.any(0).sum()),
                    defaults=count(z[m]),kept_marker=count(kept[m]) if marker else None,
                    other=count(other[m]),disagree=count(disagree[m]),
                    both_default=int(z[m].flatten(1).all(1).sum()),
                    held_both=int(kept[m].flatten(1).all(1).sum()) if marker else None)
    groups=dict(zip(TYPES,map(data,paused),strict=True))
    first=end&(end.long().cumsum(0)==1)
    assert first.sum()==end.any(0).sum()
    assert sum(x['total'] for x in groups.values())==n*N
    return dict(marker=marker,n=n,lanes=N,resets=int(end.sum()),first=data(first),later=data(end&~first),
                groups=groups,reset_by_step=end.long().sum(1).tolist(),
                flags=flags.long().sum((0,1)).tolist())


def audit(root,phase,suffix,device):
    assert phase in ('pilot','formal') and len(suffix)==1 and suffix in 'abcd' and device in (0,1)
    f=root/'case120natural'/(phase+suffix+'.pt')
    key='five-natural120'+phase+suffix+'-8741'
    log=Path(key+'.log')
    lines=log.read_text(errors='replace').splitlines()
    sig=digest(f)
    assert lines.count(f'EVAL_VERIFIED {key} {device}')==lines.count(f'MECH_FINISH {key} {sig}')==1
    assert lines.count(f'MECH_SAVED {phase} 2 {sig}')==1
    doc=torch.load(f,map_location='cpu',weights_only=True)
    assert doc['source']==CODE==digest(BASE/'natural_replay.py')
    assert (doc['guard'],doc['model'],doc['five'],doc['materials'])==(GUARD,MODEL,FIVE,BASELINE)
    assert doc['phase']==phase and doc['flags']==list(KEYS) and doc['markers']==list(SENTINEL)
    bank=root/'target20'/'pool62'/'shared.pt'
    assert doc['bank']==digest(bank)==BANK
    d=torch.load(bank,weights_only=True,map_location='cpu')
    sel=torch.randperm(len(d['cells']),generator=torch.Generator().manual_seed(120486))[:WIDTH]
    assert torch.equal(sel,doc['slots'])
    assert len(doc['stages'])==2
    out=[]
    for i,t in enumerate(doc['stages']):
        row=summarize(t,WIDTH,bool(i))
        assert row['n']==(HORIZON if phase=='formal' else 16)
        assert lines.count(f"AUTO_TRACK {i} {row['n']} {row['resets']} {row['first']['total']}")==1
        assert torch.equal(t['mesh'][0],doc['stages'][0]['mesh'][0])
        out.append(row)
    return dict(phase=phase,source=sig,collector=CODE,log=digest(log),bank=BANK,model=MODEL,
                stamp=BASELINE,markers=list(SENTINEL),flags=list(KEYS),gpu=device,
                surfaces=list(SURFACES),assets=list(ASSETS),stages=out)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(audit(Path(sys.argv[1]),sys.argv[2],sys.argv[3],int(sys.argv[4])),allow_nan=False,indent=2))
