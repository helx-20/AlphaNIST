"""Fit and freeze one classifier for selection during training and evaluation."""
import sys,json,torch
from pathlib import Path
from teach_fit import fit,signature,load,digest,Risk
from initial_screen import BANK

SLOTS=262144
SCREEN='8a39d2abd3999ab73c34db2476849cddf303ce389b35826850f9a700589b4a90'


def audit(files,cells,actor,collector,first,order_seed):
    for rank,f in enumerate(files):
        z=load(f)
        assert z['actor']==actor and z['collector']==collector
        assert z['bank']==BANK and z['screen']==SCREEN and z['repeat']==4
        assert z['rank']==rank and z['seed']==first+rank
        assert not any(z['engine'][k] for k in ('solver','skip','sort'))
        g=torch.Generator().manual_seed(order_seed+rank)
        m=z['meta'].long()
        assert torch.equal(m[:,0],torch.randperm(SLOTS,generator=g))
        assert (m[:,1]<=350).all() and (m[:,1]>m[:,2]).all()
        assert ((m[:,3]==1)|(m[:,4]==0)).all() and ((m[:,3]!=2)|(m[:,1]==350)).all()
        assert torch.equal(m[:,5],cells[m[:,0]]%5)
        assert int(m[:,1].sum())<=int(z['steps'])*2560
        print('RANK',rank,len(m),int(m[:,1].sum()),int(m[:,4].sum()),flush=True)


@torch.inference_mode()
def rescore(state,files):
    model=Risk(3)
    model.load_state_dict(state,strict=True)
    model.eval()
    total=torch.zeros(SLOTS,dtype=torch.float64)
    for f in files:
        d=load(f)
        risk=torch.cat([model(x).double().softmax(1)[:,1:].sum(1) for x in d['x'][:,0].split(8192)])
        total.index_add_(0,d['meta'][:,0].long(),risk)
    score=total/len(files)
    assert torch.isfinite(score).all() and (score>=0.).all() and (score<=1.).all() and score.sum()>0.
    return score


def run(bank,old,oldsha,tag,collector,actor,at,first,order_seed,base):
    assert digest(bank)==BANK and digest(old)==oldsha and at in (113000,116000,118000,120000)
    cells=load(bank)['cells'].long()
    files=[base/(tag+str(i)+'.pt') for i in range(4)]
    audit(files,cells,actor,collector,first,order_seed)
    z=fit(old,files,8)
    t=z['summary']
    assert t['previous']==signature(load(old)['model']) and t['old_sha']==oldsha
    assert 1<=t['best_epoch']<=8 and t['current']==signature(z['model'])
    assert t['validation_ce'][t['best_epoch']]==min(t['validation_ce'][1:])
    t.update(at=at,actor=actor,method='unbranched',factor=.4,screen=SCREEN,
             collector=collector,fit=digest(Path(__file__).with_name('teach_fit.py')),reducer=digest(Path(__file__)))
    z['scores']=rescore(z['model'],files)
    t['score_signature']=signature({'scores':z['scores']})
    dest=base/(tag+'Risk.pt')
    with dest.open('xb') as f:torch.save(z,f)
    h=digest(dest)
    with (base/(tag+'Risk.json')).open('x') as f:json.dump(dict(sha=h,summary=t),f,allow_nan=False,sort_keys=True,indent=2)
    print('RECALC_DONE',t['best_epoch'],t['current'],h,flush=True)


if __name__=='__main__':
    torch.set_num_threads(6)
    run(Path(sys.argv[1]),Path(sys.argv[2]),*sys.argv[3:7],*map(int,sys.argv[7:10]),Path(sys.argv[10]))
