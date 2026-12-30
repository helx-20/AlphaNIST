"""Validate the fixed controls on the identical trial keys from the earlier 24-step run."""
from pathlib import Path
import sys,json,torch
import numpy as np
from case_motion_check import verify
from case_motion_rows import merged,MODES,ARMS,STEPS
from case_original import collect,SEEDS,digest
from case_card import original,value
from switch_replay import DESIGN


def summary(root,lab):
    d=root/'case120switch'/'designa.pt'
    assert digest(d)==DESIGN
    labels=torch.load(d,weights_only=True,map_location='cpu')['labels']
    data,cert=verify(root,lab,'formal','a')
    z,proof=collect(root)
    tab=original(z)
    first=(z['n'][...,6]==1)&(z['a'][...,6]==1)
    name={int(z['slotid'][k]):v['anon'] for k,v in tab.items() if first[k]}
    rows=[]
    for j,seed in enumerate(SEEDS):
        assert cert['banks'][j+1]==digest(root/'fiveBanks'/str(seed)/'bank.pt')
        q=merged(data,j+1)
        np.testing.assert_array_equal(q['slot'][:,0],z['slot'][j].ravel())
        for i,slot in enumerate(q['slot'][:,0]):
            key=int(j*8192+slot)
            if key not in name:
                continue
            p=(j,)+np.unravel_index(i,z['slot'][j].shape)
            a=labels[len(rows)]
            assert a['key']==name[key] and bool(first[p])==a['first']
            assert a['orig']==z['a'][p+(6,)] and a['case']==(tab[p]['number'] if first[p] else 0)
            y=q['all_flags'][i]
            n=q['n'][i]
            assert not y[:,[0,5]].any()
            code=np.where(y[:,1],1,np.where(y[:,2],2,np.where(y[:,3],3,np.where(y[:,4],4,0))))
            assert ((code!=0)|(n==STEPS)).all()
            rows.append(dict(key=a['key'],trial=a['case'],orig=a['orig'],n=n,y=y,code=code,
                high=q['high'][i],early=(n==1)&y[:,2],low_grip_mm=q['lowgrip'][i]*1000))
    assert len(rows)==len(labels)==64
    kinds=np.array(['always' if v['witness']==4 else 'varied' if v['first'] else 'won' for v in labels])
    groups={}
    for kind in set(kinds):
        use=kinds==kind
        outcomes=np.stack([q['code'] for q in rows])[use]
        a=np.stack([q['early'] for q in rows])[use]
        groups[kind]=dict(n=use.sum(),first_force=a.sum(0),counts=[np.bincount(x,minlength=5) for x in outcomes.T],
                          all_early=a[:,::2].all(1).sum(),any_win=(outcomes[:,::2]==4).any(1).sum())
    return value(dict(motion=cert,source=proof,design=DESIGN,controls=[(k,j) for k in MODES for j in ARMS],
                      steps=STEPS,rows=rows,groups=groups))


if __name__=='__main__':
    torch.set_num_threads(2)
    a=summary(*map(Path,sys.argv[1:3]))
    with Path(sys.argv[3]).open('x') as f:
        json.dump(a,f,allow_nan=False,sort_keys=True,separators=(',',':'))
        f.write('\n')
    print(a['groups'])
