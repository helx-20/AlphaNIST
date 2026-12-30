"""Training only: join four no-policy boundary tests to real slot usage, without reading evaluation results."""
from pathlib import Path
import sys,json
import numpy as np
from case_train_join import digest,origin,COLS,SPLITS,TAGS,brief


def slices(c,h,law):
    n,f=h[:,1],h[:,2]
    assert n.min()>=2 and (n==f).sum()==73
    a,b,d,g=[(law&(1<<i))>0 for i in range(4)]
    any_o=a|b|d|g
    raised=b&g
    pair=a&d
    all4=pair&raised
    lost=n==f
    rows=dict(total=n>0,any_o=any_o,pair=pair,raised=raised,saved_only=pair&~raised,
              raised_only=raised&~pair,either_raised=b|g,either_saved=a|d,
              all4=all4,all4_won=all4&~lost,all4_lost=all4&lost,lost=lost,neither=~any_o)
    assert np.array_equal(law==15,all4)
    for j in range(5):
        rows['full_%d'%j]=all4&(c%5==j)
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
    assert len(c)==len(law)==262144 and law.max()<16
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
