"""CPU checks of the two-layout exclusion rule and independent replacement draws."""
from pathlib import Path
import json
import numpy as np
import torch
from initial_mask import classify,draw
from initial_screen import STREAMS,SEEDS,BANKS,N,KEYS,BLOCK
from clean_build import SCREEN,digest


def check():
    torch.set_num_threads(2)
    path=Path(__file__).parent
    y=np.zeros((2,10,2,3,6),bool)
    y[:,0:4,:,(0,2),2]=True
    y[0,0,0,0,2]=False
    y[1,1,1,2,2]=False
    y[1,1,1,2,1]=True
    y[:,2,:,1,2]=True
    y[:,4:,:,:,3]=True
    bad,count,moved=classify(y)
    assert np.flatnonzero(bad).tolist()==[1,2,3]
    assert count.tolist()==[7,8,8,8]+[0]*6 and moved.tolist()==[0,0,4]+[0]*7
    for i in (0,5):
        yy=y.copy()
        yy[1,-1,1,1,i]=True
        try:classify(yy)
        except AssertionError:pass
        else:raise RuntimeError('missed invalid control')
    cells=torch.arange(8192)%35
    for n in (0,1,27,1024):
        invalid=torch.arange(len(cells))<n
        for s in SEEDS[1:]:
            before,after=draw(cells,s,invalid)
            g=torch.Generator().manual_seed(s)
            orig=[]
            for i in range(5):
                a=torch.where(cells%5==i)[0]
                orig.append(a[torch.randint(len(a),(BLOCK,),generator=g)])
            assert torch.equal(before,torch.cat(orig)) and not invalid[after].any()
            assert torch.equal(before!=after,invalid[before])
            assert torch.equal(after,draw(cells,s,invalid)[1])
    for f,h in SCREEN.items():
        b=(path/f).read_bytes().rstrip()
        assert any(digest(b+b'\n'*i)==h for i in range(1,9))
    record=json.loads((path/'screen130.json').read_bytes())
    assert record['banks']==list(BANKS) and record['flags']==list(KEYS) and record['order']==list(STREAMS)
    assert record['collector']==SCREEN['initial_screen.py'] and record['rule']==SCREEN['initial_mask.py']
    assert [r['drop'] for r in record['rows']]==[17,1,1,0,0,0]
    for j,r in enumerate(record['rows']):
        assert r['n']==r['keep']+r['drop']==sum(r['mechanical'])==(N if j==0 else 8192)
        assert r['drop']==r['mechanical'][8]==sum(r['task'])==sum(r['tag'])==sum(r['raised'])
    assert [sum(r['replaced']) for r in record['rows'][1:]]==[5,4,0,0,0]
    print('mechanical exclusion and exact replacement coverage OK')


if __name__=='__main__':check()
