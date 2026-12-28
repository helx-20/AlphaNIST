"""Quantify replay discordance of already-recorded controls, without replacing any registered trial."""
from pathlib import Path
import json,sys
import torch
import numpy as np
import scale_path_source as duplicate
from aim_reduced_source import (BASES,CONTROL,PIN,HERE,SEEDS,CARDS,BANKS,old_panel,parent,
                                load,digest,identical,verify,audit,five_log,record,check_slots,batch,EVAL)

ALT='1dd776aace0bf36633353bffcdd5850ac502bc69ed0280e821be0b6c42558044'
PAIR={74:'e01d8b979f9418a474a7260f23e3a6fd146cf14ab262df566b6191409048c3ef',
      78:'fde88665996033f61e5c3ca31a4d528f92f11b5d81fbaf6929112c7f98a0e152'}


def run(root):
    old=old_panel()
    path=Path('scalePathResult76.json')
    assert digest(path)==digest(HERE/path)==ALT
    other=json.loads(path.read_bytes())
    assert verify(other)==verify(old)
    refs={}
    for a,h in PAIR.items():
        n=BASES[a][0]
        k=f'z76r{a}'
        m=duplicate.metadata(f'pair{a}')
        assert digest(m)==digest(HERE/m)==h
        d=json.loads(m.read_bytes())
        assert d['base']==EVAL and d['program']==digest(Path(duplicate.__file__))
        x=d['models'][k]
        assert x['gpu']==CARDS and x['multiplier']==.6
        q=duplicate.endpoint(root,k)
        assert digest(q)==x['sha']==other['totals'][k]['sha']
        orig,v,token,_,_=parent(root,a,old)
        first=load(orig)
        second=load(q)
        assert first['diagnostic']['source']==x['source']==second['diagnostic']['source']
        u,w=first['actor_state_dict'],second['actor_state_dict']
        assert u.keys()==w.keys() and all(identical(u[z],w[z]) for z in u)
        refs[n]=(orig,v,token,old)
        refs[k]=(q,x['sha'],h,other)
    actors={n:(n,r[0]) for n,r in refs.items()}
    slots=[]
    blocks=[]
    for i,(s,h) in enumerate(BANKS.items()):
        folder=root/'fiveBanks'/str(s)
        assert s==SEEDS[i] and digest(folder/'bank.pt')==h
        rec,_,ids=audit(folder,s,actors)
        slots.append(ids)
        keys=None
        y=[]
        for name,(p,sha,token,ref) in refs.items():
            row=rec['models'][name]
            observed=ref['records'][i]
            assert row==observed['models'][name] and row['sha']==sha
            log=five_log('original',name,s,row,p,token,folder)
            assert log==observed['logs'][name] and log['gpu']==CARDS[i]
            z,keys=record(root,rec,name,keys)
            y.append(z)
        np.testing.assert_array_equal(batch([v['slots'] for v in keys]),ids)
        blocks.append(np.stack(y))
    check_slots(np.stack(slots))
    outcomes=np.stack(blocks,axis=1)
    rows=[]
    names=list(refs)
    for i,a in enumerate(PAIR):
        u,v=outcomes[2*i:2*i+2]
        q=np.stack([[np.bincount(j,minlength=9).reshape(3,3) for j in r] for r in 3*u+v])
        t=q.sum((0,1))
        n,k=names[2*i:2*i+2]
        assert (t.sum(),t[0].sum(),t[:,0].sum())==(102400,old['totals'][n]['success'],other['totals'][k]['success'])
        rows.append(dict(age=a,main=n,duplicate=k,main_success=int(t[0].sum()),other_success=int(t[:,0].sum()),
                         different=int(t.sum()-t.trace()),net=int(t[0].sum()-t[:,0].sum()),
                         matrix=t.tolist(),by_bank_task=q.tolist()))
    return dict(controls=PIN,prior=ALT,pairs=PAIR,names=names,models={k:v[1] for k,v in refs.items()},
                rows=rows,mean_shift=sum(r['net'] for r in rows)/4/1024)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
