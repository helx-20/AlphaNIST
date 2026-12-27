"""Read the archived lambda=.9 batch vectors. Never open held-out vectors during calibration."""
from pathlib import Path
import os,sys
import torch
import numpy as np
from whole_adam import extract
from hermite_io import sha,load,save
from hermite_runtime import POLICY,CODE,records,frozen,DIM
from gae_run import groups,open_rows,material,get_center,LAM
from hist_axis import calibrate,grams
from hist_stats import packed,analyze


def vectors(out,names,inputs,code,pin,key):
    x=torch.empty(len(names),DIM,dtype=torch.double)
    refs=[]
    for j,i in enumerate(names):
        path=out/f'block-{i}.json'
        b=open_rows(path,i,inputs,code,pin,key)
        v=material(out,i,b)
        assert v.shape==(3,DIM)
        x[j]=v[0]
        refs.append([i,sha(path),b['vector']])
    return x,refs


def divide(y,scale):
    """Normalize only to validate the independently derived row layout."""
    assert scale.shape==y.m.shape==y.v.shape==(DIM,)
    check=1./((y.v*y.b2/(1.-y.b2**(y.step+1))).sqrt()+y.eps)
    torch.testing.assert_close(scale,check,rtol=0.,atol=0.)
    return y.shapes


def run(jobs,work,out,mode,phase):
    assert mode in ('pilot','formal') and out.is_dir() and out.name.startswith('gae95'+mode)
    assert phase in ('fit','report','pilot') and (phase=='pilot')==(mode=='pilot')
    torch.set_num_threads(4)
    assert LAM[0]==.9
    pin,inputs=records(work,mode)
    code=os.environ['HERMITE_CODE']
    assert load(out/'code.json')['code']==code
    hcode=os.environ['HIST_CODE']
    assert len(hcode)==64 and int(hcode,16)>0
    cfg=dict(code=hcode,trace_code=code,simulation=CODE,policy=POLICY,source=pin)
    ckpt,=(jobs/'SearchGrowplainS72U5000'/'logs/rsl_rl/nist').glob('*/model_72000.pt')
    assert sha(ckpt)==POLICY
    state=extract(torch.load(ckpt,map_location='cpu',weights_only=True))
    actor,_,_,scale=frozen(jobs,work,'cpu')
    shape=divide(state,scale)
    assert tuple(state.names)==tuple(k for k,v in actor.named_parameters() if v.requires_grad)
    cfg.update(names=state.names,shapes=shape)
    a,b,c=groups(mode)
    train=list(a)+list(b)
    fitted=work/'histFit95.json'
    testkey,_=get_center(out,mode,code,pin)
    if phase=='report':
        assert fitted.is_file()
        fit=load(fitted)
        assert fit['code']==hcode
    x,proof=vectors(out,train,inputs,code,pin,None)
    h=x.sum(0)
    if phase=='pilot':
        law={k:dict(alpha=1.) for k in ('moment','history')}
    else:
        law=calibrate(x,shape,state.m)
    del x
    if phase=='fit':
        print('FIT',save(fitted,dict(**cfg,law=law,train=proof)),law,flush=True)
        return
    if phase=='report':
        import json
        assert fit==json.loads(json.dumps(dict(**cfg,law=law,train=proof)))
    gae=work/('gae95'+mode+'.json')
    g=load(gae)
    assert (g['mode'],g['reference'],g['policy'],g['lam'],g['code'],g['center'])==(mode,pin,POLICY,list(LAM),code,testkey)
    val,valproof=vectors(out,c,inputs,code,pin,testkey)
    assert [s[0] for s in proof+valproof]==[r['index'] for r in g['blocks']]
    for r,(_,digest,fid) in zip(g['blocks'],proof+valproof,strict=True):
        assert r['vector']==fid and r==load(out/('block-%d.json'%r['index']),digest)
    gram=grams(val,shape,state.m,h,law,scale)
    del val
    pairs=packed(gram)
    result=dict(**cfg,mode=mode,reference=sha(gae),test=valproof,
                counts=[list(map(int,k[:2])) for k in g['rows']],pairs=pairs.tolist())
    if phase=='report':
        # Recompute the unweighted cross products of distinct batches from the original trace.
        np.testing.assert_allclose(pairs[:,:,0].T*2,np.asarray(g['pairs'])[:,:,0],rtol=1.e-10,atol=1.e-8)
        result.update(fit=sha(fitted),stats=analyze(pairs))
    else:
        assert len(pairs)==1
        result.update(fit=None,stats=None)
    dest=work/('hist95'+mode+'.json')
    print('RESULT',save(dest,result),len(pairs),flush=True)
    if phase=='report':
        print('DECISION',result['stats']['decision'])


if __name__=='__main__':
    run(*map(Path,sys.argv[1:4]),*sys.argv[4:6])
