"""Training only: join passive drop tests to real slot usage, without reading evaluation results."""
from pathlib import Path
import sys,json
import numpy as np
from case_train_join import digest,origin,COLS,SPLITS,TAGS,brief


def slices(c,h,law):
    n,f=h[:,1],h[:,2]
    assert n.min()>=2 and (n==f).sum()==73
    assert set(np.unique(law))<={0,4,5,6,7}
    force=(law&2)>0
    edge=(law&1)>0
    fell=law>0
    lost=n==f
    rows=dict(total=n>0,drop=fell,no_drop=~fell,force=force,edge=edge,either=force|edge,
              neither=fell&~(force|edge),all4=force,all4_won=force&~lost,all4_lost=force&lost,
              hit_rod=force&(c%5==3),hit_rj=force&(c%5==4),near=c//5==6,
              near_free=(c//5==6)&fell,near_other=(c//5==6)&fell&~force)
    assert np.array_equal(law==6,force) and np.all(c[force]//5==6)
    assert force.sum()==19 and edge.sum()==66 and not np.any(force&edge)
    for j in range(5):
        rows['full_%d'%j]=force&(c%5==j)
    return rows


def aggregate(x,groups,stats):
    ids={k:v for k,v in zip(COLS,stats.sum(0))}
    for key,b in groups.items():
        best=ids['finish']>ids['fail']
        assert x[key]['both']['won']==int((best&b).sum())
        assert int(ids['finish'][b].sum())==x[key]['both']['finish']
        assert int(ids['fail'][b].sum())==x[key]['both']['fail']
    for field in ('finish','fail','safety','timeout','steps','won','terminal_weight'):
        for stage in ('both','normal','retry'):
            ref=x['all4'][stage][field]
            assert np.isclose(ref,sum(x[j][stage][field] for j in ('all4_won','all4_lost')))
            assert np.isclose(ref,sum(x['full_%d'%j][stage][field] for j in range(5)))


def report(root,folder,src):
    c,h,_,_=origin(root)
    law=np.fromfile(src,dtype=np.uint8)
    assert len(c)==len(law)==262144 and law.max()<8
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
                counts=np.bincount(law,minlength=16).tolist(),rows=entries)


if __name__=='__main__':
    print(json.dumps(report(*map(Path,sys.argv[1:])),allow_nan=False,sort_keys=True))
