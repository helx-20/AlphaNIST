"""Synthetic paired-lane cases, complete peer coverage and deliberately corrupted records."""
from tensordict import TensorDict
import torch
from drift_first import SEED,PLANS,groups,conditions,FLAGS,fingerprint,LANES
from drift_first_report import audit
from guard import limits


def main():
    torch.manual_seed(11)
    ids=torch.arange(174)+800
    focus=ids[1::14][:12]
    slots=groups(focus,ids)
    assert len(slots)==LANES and torch.equal(slots.unique(),ids)
    assert torch.equal(slots,groups(focus,ids))
    cap=limits('cpu',.9)
    x=torch.randn(LANES,8)
    actors={it:dict(mean=torch.randn_like(x)*3,sd=torch.full_like(x,i+.3)) for i,it in enumerate(PLANS)}
    actions={it:r['mean']+x*r['sd'] for it,r in actors.items()}
    tests=conditions(actions,cap)
    assert (tests['53000_cap'][:,:7].abs()<=cap).all() and (tests['53000'][:,:7].abs()>cap).any()
    assert torch.equal(tests['hold_grip_54000'][:,7],actions[54000][:,7])
    assert not tests['hold_grip_54000'][:,:7].any()
    assert not tests['zero_open'].any() and (tests['zero_closed'][:,7]==-1).all()
    sig=fingerprint(TensorDict(dict(test=x),batch_size=[LANES]))
    rows={}
    for k,a in tests.items():
        force=torch.zeros(LANES)
        force[slots==focus[0]]=50. if k=='zero_open' else 51.
        f=torch.zeros((LANES,6),dtype=torch.bool)
        f[:,2]=force>50.
        f[slots==focus[1],3]=True
        rows[k]=dict(force=force,flags=f,actions=a,signature=sig)
    d=dict(seed=SEED,base=sig,plans=PLANS,focus=focus,slots=slots,threshold=50.,bound=cap,
           flags=list(FLAGS),policy=actors,rows=rows)
    out=audit(d,focus,ids)
    assert out['focus']['conditions']['54000']['unsafe']==256
    assert out['focus']['paired']['53000_to_zero_open']['first_only']==128
    assert out['other']['conditions']['53000']['affected']==0
    for obj,index in [(slots,0),(rows['zero_closed']['actions'],(1,1)),
                      (rows['53000']['flags'],(3,0)),(rows['54000']['force'],0),
                      (actors[53000]['mean'],(0,0))]:
        backup=obj[index].clone()
        obj[index]=(~backup if obj.dtype==torch.bool else (100 if backup<50 else 0))
        try:
            audit(d,focus,ids)
        except AssertionError:
            pass
        else:
            raise AssertionError('tamper missed')
        obj[index]=backup
    print('DRIFT_FIRST_OK')


if __name__=='__main__':
    torch.set_num_threads(1)
    main()
