"""What can be inferred about a different force clock without simulating missing suffixes?"""
import json,sys
from pathlib import Path
import numpy as np
import torch
from phase_stats import profile,totals
from phase_check import hashed
from phase_probe import BASE,digest,MODEL,KEYS,BLOCK
from case_original import classify
from case_card import value

ORIGINAL='c8a51482bcae13e6ff388ffcc23dc4ca04961008c823425367c75bbab0e2cf04'
PIN='acafc70e19a0023c86c70aec81c6040a367e84d43b54a4cd82851f246de02444'
STEPS=(32,16,8,4,2,1)


def load_data(root):
    file=BASE/'phase120formal.json'
    assert digest(file)==ORIGINAL and digest(BASE/'phase_stats.py')==PIN
    audit=json.loads(file.read_bytes())
    path=root/'case120phase'/'formala.pt'
    assert hashed(path)==audit['proof']['archive']
    d=torch.load(path,mmap=True,map_location='cpu',weights_only=True)
    assert d['flags']==list(KEYS) and d['model']==MODEL and d['phase']=='formal' and len(d['rows'])==40
    parts=[]
    for j,r in enumerate(d['rows']):
        n=r['length'].numpy().astype(np.int64)
        y=r['y'].numpy()
        t=classify(y[:,1:],n)
        assert len(t)==2560 and np.array_equal(t==1,y[:,2]) and not y[:,0].any()
        # The only other active flag on a force termination in these recordings is success.
        assert not y[t==1][:,[1,3,5]].any()
        z=r['samples'].numpy()
        p=profile(z,n,r['path'][:,7].numpy(),t==1)
        p.update(task=np.arange(len(t))//BLOCK,bank=np.full(len(t),j//8),slot=r['slots'].numpy(),
                 code=t,arrived=y[:,4],maxhits=np.maximum.reduceat((z>50).sum(1),np.cumsum(n)-n))
        parts.append(p)
    p={k:np.concatenate([r[k] for r in parts]) for k in parts[0]}
    assert totals(p)==audit['panels']
    p['unit']=p['bank']*8192+p['slot']
    assert (p['slot']>=0).all() and (p['slot']<8192).all() and np.unique(p['unit']).size==37530
    return p,d['rows'],audit['proof']['archive']


def outcomes(p,hit):
    # A shifted check can end the same episode earlier. If the original force stop is removed,
    # an originally simultaneous success remains known. Other force-only paths are right censored.
    c=p['code']
    lost=(c==0)&hit
    saved=(c==1)&p['arrived']&~hit
    open_=(c==1)&~p['arrived']&~hit
    sure=(c>1)|hit
    win=((c==0)&~hit)|saved
    assert np.all(sure.astype(int)+open_+win==1)
    return dict(force=hit,sure=sure,win=win,unknown=open_,added=lost,retained=(c==1)&hit,saved=saved)


def masks(p):
    x=p['phases']
    assert x.shape==(len(p['code']),32) and np.array_equal(x[:,31],p['code']==1)
    result={f't{j+1}':z for j,z in enumerate(x.T)}
    for step in STEPS:
        result[f'h{step}']=x[:,step-1::step].any(1)
    assert np.array_equal(result['h32'],result['t32'])
    assert np.array_equal(result['h1'],p['peak']>50)
    for a,b in zip(STEPS,STEPS[1:]):
        assert (result[f'h{a}']<=result[f'h{b}']).all()
    return result


def clock(p):
    cols={}
    for k,hit in masks(p).items():
        a=outcomes(p,hit)
        c={t:int(z.sum()) for t,z in a.items()}
        c['upper']=c['win']+c['unknown']
        if k.startswith('h'):
            assert c['saved']==c['unknown']==0
        assert c['win']+c['added']-c['saved']==np.sum(p['code']==0)
        assert c['unknown']+c['saved']+c['retained']==np.sum(p['code']==1)
        cols[k]=c
    return cols


if __name__=='__main__':
    torch.set_num_threads(1)
    p,_,source=load_data(Path(sys.argv[1]))
    groups={}
    for j in range(-1,5):
        q=p if j<0 else {k:v[p['task']==j] for k,v in p.items()}
        groups[str(j)]=clock(q)
    main=groups['-1']
    for k in main:
        for field,num in main[k].items():
            assert sum(groups[str(t)][k][field] for t in range(5))==num
    print(json.dumps(value(dict(archive=source,original=ORIGINAL,rule=digest(Path(__file__)),results=groups)),sort_keys=True,allow_nan=False))
