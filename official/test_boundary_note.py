"""End-to-end fixture for the three receipts and deterioration safeguards."""
from hashlib import sha256
import json,tempfile
from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
import numpy as np
from boundary_note import render,validate,CODE,CENTER,NEW,MODEL,INDEX
from boundary_rule import train
from boundary_stats import summary


def data(i):
    rng=np.random.default_rng(i)
    g=rng.uniform(.25,1.,(8,5))
    g[:,1]*=.6
    return dict(base=np.array([52.,480.,909.,1900.,460.,970.,1910.,98.]),
                fit=g,low=g,tail=np.column_stack((g[:,0],g[:,1],g[:,2])),
                fresh=4,high=5,tied=False,pair=rng.uniform(.5,2.,(5,3)))


def fixture(folder):
    raw=[data(i) for i in range(576)]
    priors={}
    for stage,(begin,n) in INDEX.items():
        rec=[dict(index=i,rank=j,file=str(2*i+j),rng=str(2*i+j),reference=52,starts=98,
                  fresh=4,positive=5,low=8,kept=5) for i in range(begin,begin+n) for j in range(2)]
        pilot=stage=='pilot'
        m=8 if pilot else 192
        model,fit=train(raw[:m])
        meta=dict(version=CODE,actual=NEW,refit=MODEL,center=dict(sha=CENTER),window=[352,384],
                  cap=128,ref=640,end=768,mode=stage,count=n,records=rec,max_gap=.00001 if pilot else None,
                  prior=priors,proofs=[1] if pilot else [],fit=fit)
        if stage=='formal':
            meta['held']=summary(model,raw[192:],fit,True)
        b=json.dumps(meta,allow_nan=False).encode()
        (folder/f'boundary76{stage}.json').write_bytes(b)
        priors[stage]=sha256(b).hexdigest()


def test(root):
    fixture(root)
    h=StringIO()
    with redirect_stdout(h):
        render(*validate(root))
    assert 'E 减 D' in h.getvalue() and '退道' in h.getvalue()
    p=root/'boundary76formal.json'
    for case in range(6):
        x=json.loads(p.read_bytes())
        if case==0:x['prior']['fit']=''
        if case==1:x['held']['stats']['differences']['E-B']['raw']['value']+=.01
        if case==2:x['fit']['price']*=2.
        if case==3:x['held']['capacity'][0][0][0]+=1.
        if case==4:x['held']['measure'][0][5]+=100.
        if case==5:x['held']['profile']['impact']['binary']['raw']['signed']+=10.
        b=p.read_bytes()
        p.write_text(json.dumps(x))
        try:validate(root)
        except AssertionError:pass
        else:raise AssertionError(case)
        p.write_bytes(b)
    print('three chained fixture receipts, renderer and six corruptions OK')


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as d:
        test(Path(d))
