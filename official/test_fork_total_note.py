"""Detect swapped parents, wrong cost denominators, and a corrupted simultaneous band."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from io import StringIO
from contextlib import redirect_stdout
import json
import numpy as np
from fork_total import infer,pack,SOURCES
from fork_total_note import render,verify


def make(root):
    log=json.dumps(dict(head='trained')).encode()
    (root/'refitLog76.json').write_bytes(log)
    rng=np.random.default_rng(10)
    for mode in ('pilot','formal'):
        inputs=[]
        rec={}
        n=4 if mode=='pilot' else 288
        for j,name in enumerate(SOURCES):
            x=rng.uniform(5.,10.,(n,17 if j==0 else 14))
            x[:,0]=10
            x[:,4]=40
            x[:,1:4]*=100.
            x[:,5:]*=2.
            adj=np.column_stack((x[:,1:4]*rng.uniform(.90,1.15,(n,3)),np.full(n,10),np.full(n,11)))
            r=dict(records=[dict(new=20,reference=5,rng=f'{name}{mode}{i}') for i in range(2*n)],
                   mode=mode,count=n,policy='actor',table='q',refit=sha256(log).hexdigest(),center=dict(sha='center'),
                   measure=x.tolist())
            b=json.dumps(r).encode()
            (root/f'{name}76{mode}.json').write_bytes(b)
            rec[name]=dict(parent=sha256(b).hexdigest(),references=10*n,candidates=40*n,
                           min=.8,max=1.2,measure=adj.tolist())
            inputs.append(pack(name,x,adj))
        d=dict(groups=n*4,mode=mode,policy='actor',model='trained',center='center',table='q',records=rec,
               stats=infer(*inputs) if mode=='formal' else None)
        (root/f'forkTotal76{mode}.json').write_text(json.dumps(d,allow_nan=False))


def test(root):
    make(root)
    out=StringIO()
    with redirect_stdout(out):
        render(verify(root))
    assert '固定 Adam' in out.getvalue() and '16 项' in out.getvalue()
    p=root/'forkTotal76formal.json'
    body=p.read_bytes()
    for i in range(6):
        d=json.loads(body)
        if i==0:d['records']['loan']['parent']=''
        if i==1:d['records']['loan']['measure'][2][0]+=100
        if i==2:d['records']['mirror']['candidates']+=1
        if i==3:d['stats']['items']['loan/large']['high'][1]+=.1
        if i==4:d['stats']['detail']['mirror']['ess']+=.1
        if i==5:d['model']=sha256((root/'refitLog76.json').read_bytes()).hexdigest()
        p.write_text(json.dumps(d))
        try:verify(root)
        except AssertionError:pass
        else:raise AssertionError(i)
    print('joint baseline note and six corruption paths OK')


if __name__=='__main__':
    with TemporaryDirectory() as d:
        test(Path(d))
