"""Measure the usage of all training starts with gate or collision flags, without evaluation labels."""
from pathlib import Path
import sys,json
import numpy as np
from case_train_join import digest,origin,COLS,SPLITS,TAGS,brief
from case_gate_code import flags


def slices(c,h,law):
    gp=flags(law)
    lost=h[:,1]==h[:,2]
    assert lost.sum()==73
    for k in ('any','same','over','same_pass','over_pass','warn','warn_pass','passed'):
        gp[k+'_lost']=gp[k]&lost
        gp[k+'_won']=gp[k]&~lost
    return gp


def aggregate(x,groups,stats):
    ids={k:v for k,v in zip(COLS,stats.sum(0))}
    for key,b in groups.items():
        best=ids['finish']>ids['fail']
        assert x[key]['both']['won']==int((best&b).sum())
        assert int(ids['finish'][b].sum())==x[key]['both']['finish']
        assert int(ids['fail'][b].sum())==x[key]['both']['fail']
    for field in ('finish','fail','safety','timeout','steps','won','terminal_weight'):
        for stage in ('both','normal','retry'):
            for a,b,c in [('total','any','passed'),('warn','warn_pass','warn_any'),('same','same_warn','same_calm')]:
                assert np.isclose(x[a][stage][field],x[b][stage][field]+x[c][stage][field])


def report(root,folder,src):
    c,h,_,_=origin(root)
    law=np.fromfile(src,dtype=np.uint8)
    assert len(c)==len(law)==262144
    groups=slices(c,h,law)
    entries={key:dict(slots=int(x.sum()),history=h[x].sum(0).tolist(),
             tasks=np.bincount(c[x]%5,minlength=5).tolist(),tags=np.bincount(c[x]//5,minlength=7).tolist())
             for key,x in groups.items()}
    paths={}
    ref=json.loads(Path('caseLedger119all.json').read_bytes())
    for tag in TAGS:
        u=v=0
        for seed in SPLITS:
            file=folder/f'{tag}{seed}.npz'
            paths[file.name]=digest(file)
            with np.load(file,allow_pickle=False) as r:
                np.testing.assert_array_equal(r['c'],c)
                np.testing.assert_array_equal(r['h'],h)
                assert r['fields'].tolist()==COLS
                u=u+r['stats']
                v=v+r['bounds']
                p=r['p']
        cum=brief(u,v,p,groups,True)
        aggregate(cum,groups,u)
        assert cum['total']['both']==ref['totals'][tag]['all']['both']
        for key,r in cum.items():
            entries[key][tag]={n:{a:y[a] for a in ('finish','fail','safety','timeout','steps','on','won',
                        'only_losses','terminal_weight','terminal_square')} for n,y in r.items() if n!='p'}
    return dict(inputs=paths,source=digest(Path('caseLedger119all.json')),mask=digest(src),
                counts=np.bincount(law,minlength=256).tolist(),rows=entries)


if __name__=='__main__':
    print(json.dumps(report(*map(Path,sys.argv[1:])),allow_nan=False,sort_keys=True))
