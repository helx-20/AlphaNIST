"""Read signed trial outcomes via the matching locked routing version, without GPU replay."""
import sys,json
from pathlib import Path
import numpy as np
from bridge_read import load_verified
from bridge_rules import ORIGINAL,CONFIRM,TEST,digest,source

CARDS=['j0','j1','j2','j3','j0','j1','j2']


def archive(root,folder,name,report,sha):
    assert digest(report)==sha
    d=json.loads(report.read_bytes())
    assert d['name']==name and d['old']==ORIGINAL and d['model']==source(root,name)['sha']
    doc={}
    codes=['high'] if name.endswith('ezd120') else ['new','high']
    for code in codes:
        arr=[]
        for i,(seed,card) in enumerate(zip(TEST,CARDS[2:],strict=True)):
            a,b=load_verified(root,name,code,seed,card)
            assert a==d['records']['test'][code][i]
            assert a['spec']['seed']==seed and a['spec']['card']==card and a['spec']['code']==code
            assert a['spec']['old']==ORIGINAL and a['spec']['new']==d['model']
            assert a['spec']['risk']==d['risk'] and a['spec']['lock']==d['lock'] and a['spec']['factor']==.4
            if code=='high':assert a['spec']['level']==d['level']
            assert b['y'].shape==b['slots'].shape==(20480,)
            assert np.bincount(b['y'],minlength=3).tolist()==a['counts']
            arr.append(b['y'])
            if code==codes[0]:
                doc['s'+str(i)]=b['slots']
            else:assert np.array_equal(doc['s'+str(i)],b['slots'])
        doc[code]=np.stack(arr)
    doc['parent']=np.array(digest(report))
    p=folder/('compare-'+name+'.npz')
    if not p.exists():
        with p.open('xb') as f:
            np.savez(f,**doc)
    with np.load(p,allow_pickle=False) as z:
        assert set(z)==set(doc)
        for k,v in doc.items():assert np.array_equal(z[k],v)
    print(digest(p))


if __name__=='__main__':
    src=Path(sys.argv[1])
    archive(src,src/'training/new146',sys.argv[2],Path(sys.argv[3]),sys.argv[4])
