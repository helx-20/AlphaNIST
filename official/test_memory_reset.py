"""Check the full importance bound and independently derive each updated law."""
from copy import deepcopy

import torch
from target_reset import probabilities
from online_starts import options,MEMORY
from test_online_starts import test as simulate,reject
from online_report import verify
from search_trial import Trial
from advantage_check import compare
from risk_window import RiskWindow


def bounds():
    cells=torch.arange(15)
    score=(cells<5).double()
    for mix in (.25,.5,.75):
        if mix==.75:
            try:
                probabilities(cells,score,mix=mix)
            except ValueError:
                pass
            else:
                raise AssertionError('legacy bound bypassed')
        p,q=probabilities(cells,score,mix=mix,strong=mix==.75)
        torch.testing.assert_close(q,(1-mix)*p+.2*mix*score)
        ratio=p/q
        limit=1./(1-mix)
        torch.testing.assert_close(ratio[5:],torch.full_like(ratio[5:],limit))
        w=ratio.float()
        mask=score.bool()
        window=RiskWindow('cpu',max_weight=limit)
        window.add(cells,w,mask,~mask)
        x=cells.float()
        data=torch.stack((x,(x-x.mean())/(x.std()+1e-8),w)).view(1,3,3,5)
        compare(data,max_weight=limit)
        if mix==.75:
            reject(lambda:compare(data))
            reject(lambda:RiskWindow('cpu').add(cells,w,mask,~mask))
        bad=data.clone()
        bad[0,2,-1,-1]+=.0001
        reject(lambda:compare(bad,max_weight=limit))


def direct(result,mix,life):
    s=result['draw_summary']
    cells=result['slots']['cells']
    task=cells.long()%5
    h=torch.zeros((len(cells),3),dtype=torch.float64)
    end,_,slot,length,term,_,_=s['rows'].long().T
    issued=end-length
    for j in (1,2):
        take=(issued>=(j-1)*1600)&(issued<j*1600)
        assert take.any() and (term[take]!=0).all()
        h*=.5**(50/life)
        h.index_add_(0,slot[take],torch.stack((length[take],term[take]>0,term[take]>=2),1).double())
        for k in range(5):
            sel=task==k
            c,n,f=h[sel].T
            rate=(f.sum()+1)/(n.sum()+100)
            steps=(c.sum()+640)/(n.sum()+10)
            x=((f+32*rate)/(c+32*steps)).sqrt()
            nominal=.2*((1-mix)/len(x)+mix*x/x.sum())
            torch.testing.assert_close(nominal,s['laws'][j][sel],rtol=1e-12,atol=1e-15)


def test():
    bounds()
    assert MEMORY=={'mild':(.25,300),'strong':(.75,300),'recent':(.5,100),'long':(.5,900)}
    assert options('history')==options('rms')==(.5,9600)
    for name,(mix,life) in MEMORY.items():
        t=Trial(name,90,1000)
        assert t.arm=='control' and t.control.name=='ordinary' and t.entropy==0
        assert options(name)==(mix,life*32)
        d,c=simulate(method=name)
        direct(d,mix,life)
        reject(lambda:verify(0,d,c,64))
        changed=deepcopy(d)
        changed['draw_summary']['half']+=1
        reject(lambda:verify(0,changed,c,64,method=name))
    print('MEMORY_RESET_OK')


if __name__=='__main__':
    test()
