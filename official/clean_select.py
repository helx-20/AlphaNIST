"""Verify the pre-policy screen and every repeated label, then lock a score vector before PPO."""
from pathlib import Path
import json,sys,os
import torch
from clean_fit import fit,digest,load,Risk,signature
from initial_mask import read
from initial_screen import BANK
from clean_labels import START,RISK
from clean_law import CERT,law

SOURCE='78d395548503c1570bf6137ba3b3e6436f20e82e2d815ad11a5c3a5df89c05fc'
FIT='a6c91e8a1211a1b740dbe1f70c80b494616e8b51760263c588864b977dd0fb39'


def book(files,mask,b):
    valid=torch.where(~mask)[0]
    g=torch.Generator().manual_seed(1318000)
    expected=torch.cat([valid[torch.randperm(len(valid),generator=g)] for _ in range(4)])
    for rank,f in enumerate(files):
        z=load(f)
        assert z['actor']==START and z['bank']==BANK and z['repeat']==4
        assert z['screen']==CERT and z['rank']==rank and z['seed']==131480+rank
        assert z['collector']==SOURCE and z['engine']==b['engine']
        m=z['meta'].long()
        assert torch.equal(m[:,0],expected[rank::2])
        assert (m[:,1]<=350).all() and (m[:,1]>m[:,2]).all()
        assert ((m[:,3]==1)|(m[:,4]==0)).all()
        assert ((m[:,3]!=2)|(m[:,1]==350)).all()
        assert torch.equal(m[:,5],b['cells'][m[:,0]]%5)
        assert int(m[:,1].sum())<=int(z['steps'])*2560
        print('MATCHED',rank,len(m),int(m[:,1].sum()),int(m[:,4].sum()),flush=True)
        del z,m


@torch.inference_mode()
def rescore(weights,files,mask):
    model=Risk()
    model.load_state_dict(weights)
    model.eval()
    total=torch.zeros(len(mask),dtype=torch.float64)
    for f in files:
        z=load(f)
        ids=z['meta'][:,0].long()
        risk=torch.cat([model(x).double().softmax(1)[:,1:].sum(1) for x in z['x'][:,0].split(8192)])
        total.index_add_(0,ids,risk)
        del z
    score=total/4
    assert torch.equal(score==0,mask) and (score<=1).all()
    return score


def gate(summary):
    b=summary['before']['initial']
    a=summary['after']['initial']
    return summary['best_epoch']>0 and a['log_loss']<b['log_loss']


def main(base,screen,out):
    torch.set_num_threads(6)
    assert digest(Path(__file__).with_name('clean_fit.py'))==FIT
    old=base/'target20/search/SearchGrowplainS78U4000/risk-128000.pt'
    assert digest(old)==RISK
    mask,info=read(screen/'v1',0,CERT)
    assert len(mask)==262144 and info['keep']==262127
    files=[screen/f'gather{i}-a.pt' for i in (6,7)]
    p=base/'target20/pool62/shared.pt'
    assert digest(p)==BANK
    bank=load(p)
    cells=bank['cells']
    del bank
    b=json.loads((screen/'v1/screen130.json').read_bytes())
    book(files,mask,dict(cells=cells,engine=b['engine']))
    out.mkdir(exist_ok=False)
    z=fit(old,files,8)
    summary=z['summary']
    refresh=gate(summary)
    chosen=z['model'] if refresh else load(old)['model']
    assert signature(chosen)==summary['current' if refresh else 'previous']
    with (out/'selected.pt').open('xb') as f:torch.save(z,f)
    print('SELECTED',summary['best_epoch'],refresh,flush=True)
    score=rescore(chosen,files,mask)
    result=dict(refresh=refresh,selected=digest(out/'selected.pt'),learner=FIT,gate=digest(__file__),summary=summary,law={})
    for kind in ('base','risk','root'):
        p,q,_=law(cells,score,mask,kind)
        v=p[~mask]/q[~mask]
        result['law'][kind]=dict(min_ratio=float(v.min()),max_ratio=float(v.max()),
                                 ess=float(1/(q[~mask]*v.square()).sum()),
                                 task=torch.bincount(cells%5,weights=q).tolist())
    packet=dict(scores=score,bank=BANK,screen=CERT,refresh=refresh,model=signature(chosen),
                selected=result['selected'],source=[digest(f) for f in files])
    with (out/'scores.pt').open('xb') as f:torch.save(packet,f)
    result['table']=digest(out/'scores.pt')
    with (out/'cleanFit131.json').open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
    print('SEALED',result['table'],digest(out/'cleanFit131.json'),flush=True)


if __name__=='__main__':main(*map(Path,sys.argv[1:]))
