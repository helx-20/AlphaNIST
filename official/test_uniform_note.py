"""Exercise both independent families and the rendered text using synthetic matched data."""
import tempfile
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import json
import numpy as np
from uniform_cost import old,read,review,ARMS
from uniform_reference import PROPOSAL
from uniform_note import render


def main(root):
    rng=np.random.default_rng(20261228)
    z=rng.uniform(.01,.2,size=(288,38))
    z[:,:3]=rng.integers([200,12000,3500],[600,50000,3900],size=(288,3))
    z[:,3:6]=rng.integers(500,2500,size=(288,3))
    z[:,[6,10]]+=3.
    u=rng.uniform(0.85,1.15,size=(288,5))
    u[:,0]*=z[:,1]
    u[:,1:3]*=2.
    u[:,3]=z[:,0]
    u[:,4]=1.2*z[:,0]
    data=old(z)
    rec=[]
    for j,x in enumerate(data):
        for k in (0,1):
            rec.append(dict(index=52100+j,rank=k,file=f'{2*j+k:064x}',
                           reference=(int(x[0])+k)//2,new=(int(x[4])+k)//2))
    def put(name,body):
        p=root/name
        p.write_text(json.dumps(body))
        return read(p)[1]
    sig=put('fv94formal.json',dict(mode='formal',arms=ARMS[1:],count=288,records=rec,measure=data.tolist()))
    card=[[r['index'],r['rank'],r['file'],r['reference']] for r in rec]
    put('uniform94formal.json',dict(mode='formal',reference=sig,limits=[.1,1.9],cards=card,proposal=PROPOSAL,
                                    measure=u.tolist()))
    put('hermite95formal.json',dict(mode='formal',reference=sig,count=192,held_out=[52196,52388],
             locked=dict(alpha=.5),stats=dict(alpha=.5),measure=z[96:].tolist()))
    payload=review(root,'formal')
    assert payload==review(root,'formal')
    (root/'uniformReview94.json').write_bytes(payload)
    out=StringIO()
    with redirect_stdout(out):
        render(root)
    assert '288' in out.getvalue() and '192' in out.getvalue()
    d=json.loads(payload)
    assert d['full']['family']==8 and d['test']['family']==16
    p=root/'uniform94formal.json'
    for field,value in [('reference','0'*64),('proposal','b'*64),('cards',card[::-1])]:
        orig=read(p)[0]
        put(p.name,{**orig,field:value})
        try:
            review(root,'formal')
        except AssertionError:
            pass
        else:
            raise AssertionError(field)
        put(p.name,orig)


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as d:
        main(Path(d))
    print('OK uniform report, repeated resampling and record substitution tests')
