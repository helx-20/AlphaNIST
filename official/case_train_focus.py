"""Training-only examination of all reset slots that produced a mechanical force alarm."""
from pathlib import Path
import sys,json
import numpy as np
from case_train_join import audit,digest,origin,COLS,SPLITS,TAGS,brief


def focus(root,folder,src):
    c,h,m,ready=origin(root)
    law=np.fromfile(src,dtype=np.uint8)
    assert len(c)==len(law) and law.max()<16
    indices=np.where(law!=0)[0]
    assert len(indices)==18
    # T01 through T18 use catalog order; do not export the source keys.
    groups={'T%02d'%(j+1):(np.arange(len(c))==ix) for j,ix in enumerate(indices)}
    lost=h[:,1]==h[:,2]
    groups.update(other_lost=lost&(law==0),train_only=lost&(law==15),any_hit=law!=0)
    d=audit(root,folder,src)
    assert d==json.loads(Path('caseLedger119all.json').read_bytes())
    entries={}
    for i,j in enumerate(indices):
        entries['T%02d'%(i+1)]=dict(history=h[j].tolist(),mask=int(law[j]),task=int(c[j]%5),
                                    tag=int(c[j]//5),copies=int(m[j]),ready=bool(ready[j]))
    for name in ('other_lost','train_only','any_hit'):
        x=groups[name]
        entries[name]=dict(history=h[x].sum(0).tolist(),tasks=np.bincount(c[x]%5,minlength=5).tolist(),
                            tags=np.bincount(c[x]//5,minlength=7).tolist(),count=int(x.sum()))
    for tag in TAGS:
        u=v=0
        for seed in SPLITS:
            with np.load(folder/f'{tag}{seed}.npz',allow_pickle=False) as r:
                u=u+r['stats']
                v=v+r['bounds']
                p=r['p']
        cum=brief(u,v,p,groups,True)
        assert cum['any_hit']['both']==d['totals'][tag]['any_hit']['both']
        assert cum['train_only']['both']==d['totals'][tag]['all4_lost']['both']
        for key,v in cum.items():
            entries[key][tag]={n:{a:y[a] for a in ('finish','fail','safety','timeout','steps','force1_low','force1_high','won','terminal_weight')}
                               for n,y in v.items() if n!='p'}
            if key.startswith('T'):
                assert cum[key]['both']['on']==1 and cum[key]['both']['finish']>0
        for fld in ('finish','fail','safety','timeout','steps','won','terminal_weight'):
            assert np.isclose(sum(x[tag]['both'][fld] for k,x in entries.items() if k.startswith('T')),
                              d['totals'][tag]['any_hit']['both'][fld])
    return dict(source=digest(Path('caseLedger119all.json')),mechanical=digest(src),rows=entries)


if __name__=='__main__':
    print(json.dumps(focus(*map(Path,sys.argv[1:])),sort_keys=True,allow_nan=False))
