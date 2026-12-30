"""A reconstructed half-lane switch on the prior capture, including negative controls."""
from pathlib import Path
import sys
from copy import deepcopy
import torch
from mesh_check import audit,STAGES


def run(root):
    f=root/'case120matter'/'pilota.pt'
    d=torch.load(f,weights_only=True,map_location='cpu')
    h=d['history']
    init=h[-1][1]['flat']
    stages=[]
    calls=[]
    body=d['base']['body']
    active=torch.full_like(body,-1,dtype=torch.int32)
    m0,m1=[z[1]['map'].flatten() for z in h[:2]]
    active[m0]=0
    active[m1]=1
    defaults=torch.tensor([.75,.75])
    full=torch.zeros(int(body.max())+1,dtype=torch.int32)
    def copy(rows):
        nonlocal mu
        old=mu.clone()
        mu[rows]=.75
        owners=body[rows]
        calls.append(dict(stage=phase,old=full,new=full,indices=owners.int(),variants=full[owners],
                          active=active,materials=defaults,before=old,after=mu.clone(),stack=[]))
    mu=init.clone()
    for name in STAGES:
        phase='startup' if name=='entry' else name
        if name in ('entry','ordinary','restore'):
            copy(m0)
            copy(m1)
        if name in ('refill','before_restore'):
            mu=init.clone()
        if name=='same_held_asset':
            copy(m0[::2])
        if name=='same_fixed_asset':
            copy(m1[1::2])
        x=deepcopy(d['base'])
        x['where']=name
        for v in x['coefficients']:
            v['flat']=mu.clone()
            v['selected']=mu[v['map']]
        x['materials'][:,:,0]=mu[x['binding']]
        stages.append(x)
    r=audit(h,stages,calls)
    assert len(r['events'])==8
    assert [x['raw']['held_asset']['default'] for x in r['states']]==[2560,2560,0,1280,1280,0,2560]
    for t,i in [(stages[3]['materials'],(1,13,0)),(calls[4]['before'],0),
                (calls[5]['after'],m1[1]),(calls[2]['materials'],0),(calls[0]['variants'],1),
                (stages[1]['binding'],(2,13))]:
        old=t[i].clone()
        t[i]=old+1
        try:
            audit(h,stages,calls)
        except AssertionError:
            pass
        else:
            raise AssertionError('missed mutation')
        finally:
            t[i]=old
    print('mesh check: 7 stages, 8 selections, 6 mutations')


if __name__=='__main__':
    torch.set_num_threads(1)
    run(Path(sys.argv[1]))
