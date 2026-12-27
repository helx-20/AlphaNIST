from pathlib import Path
import tempfile
import torch
import numpy as np
import gae_run as run
from gae_run import PILOT,FIRST,SECOND,THIRD,save,load,open_rows,centers,get_center,products,groups,pack


def check():
    assert [(k.start,k.stop) for k in groups('formal')]==[(52100,52148),(52148,52196),(52196,52388)]
    v=torch.randn(3,13,251,dtype=torch.double)
    s=torch.rand(251,dtype=torch.double)
    gram=np.array([np.einsum('mki,nji->mknj',q,q) for q in [v.numpy(),(v*s).numpy()]])
    np.testing.assert_allclose(products(v,s,40),pack(gram),atol=1.e-12)
    with tempfile.TemporaryDirectory() as tmp:
        base=Path(tmp)
        work=base/'work'
        out=base/'gae95pilotv1'
        for p in work,out:
            p.mkdir()
        table={}
        bundle='1234567'
        seq=[PILOT+i for i in range(4)]
        ref=dict(measure=[[8,40,6.,4.]]*4)
        pin=save(work/'fv94pilot.json',ref)
        for i in seq:
            rows=[]
            for j in [0,1]:
                t=f'test-{i}-{j}'
                table[i,j]=dict(rows=dict(reference=dict(sha=t,rows=20)),reference=4)
                rows.append(dict(rank=j,tape=t,count=4,steps=20,mass=10.+j,gap=.0003,
                                 variance=[[1.,2.,3.],[2.,5.,3.]],raw=[3.,2.]))
            x=save(out/f'y-{i}.pt',dict(index=i,binding=pin,sum=v[:,i-PILOT].clone()))
            b=dict(index=i,binding=pin,code=bundle,policy=run.POLICY,center=None,cards=rows,vector=x,lam=run.LAM)
            if i==PILOT+2:
                h=centers(out,'pilot',table,bundle,pin)
                k,c=get_center(out,'pilot',bundle,pin)
                assert k==h
                torch.testing.assert_close(c,v[:,:2].transpose(0,1)/21.)
            if i>=PILOT+2:
                b['center']=h
            f=out/f'block-{i}.json'
            save(f,b)
            open_rows(f,i,table,bundle,pin,b['center'])
            try:
                open_rows(f,i,table,bundle,pin,'altered')
            except AssertionError:
                pass
            else:
                raise AssertionError('wrong center')
        run.frozen=lambda *args:(None,None,None,s)
        run.report(base,work,out,'pilot',table,bundle,pin)
        r=load(work/'gae95pilot.json')
        assert r['stats'] is None and r['pairs'] is None and r['max_gap']==.0003
        assert r['rows']==[[8,40,2,4,6,4,10,6]]*2
        bad=out/f'block-{PILOT}.json'
        bad.write_bytes(bad.read_bytes()+b' ')
        try:
            get_center(out,'pilot',bundle,pin)
        except AssertionError:
            pass
        else:
            raise AssertionError('binding')
    print('GAE_RUN_OK')


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.manual_seed(298321)
    check()
