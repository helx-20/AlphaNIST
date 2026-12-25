"""Pin the three independent reference samples and the two training-bank feature inventories."""
from pathlib import Path
import os,sys,json
import numpy as np
import torch
from moment_replay import SOURCES,law_and_features,read_all,sha,LAW,POLICY,REFERENCE,parent_risk,BANK
from moment_law import propose,NAMES
from moment_stats import pack
from pool_catalog import location,SEEDS
from state_risk import load,predict,Risk
from search_trial import SAFETY

GATE='4f48573e8a609015b24c535b7f6a69519e93d16263a063c0c59da34b700273da'
TAGS=('fit','review','holdout')
SIZE=262144


def write(path,numpy_writer,*args,**kwargs):
    tmp=path.with_suffix(path.suffix+f'.tmp-{os.getpid()}')
    with tmp.open('xb') as raw:
        numpy_writer(raw,*args,**kwargs)
    try:
        if path.exists():
            assert sha(tmp)==sha(path)
        else:
            os.link(tmp,path)
    finally:
        tmp.unlink()
    return sha(path)


@torch.no_grad()
def features(root,q):
    folder=location(root)
    f=folder/'reference.pt'
    assert sha(f)==REFERENCE
    ref=load(f)
    assert ref['model']==SAFETY and ref['bank']==BANK
    parent=parent_risk(root,'growplain',REFERENCE)
    net=Risk(3)
    net.load_state_dict(parent['model'])
    net.eval()
    a=[]
    pred=[]
    for i,seed in enumerate(SEEDS):
        path=folder/f'inputs-{seed}.pt'
        assert sha(path)==ref['parts'][i]
        part=load(path)
        assert part['seed']==seed and part['bank']==BANK and part['model']==SAFETY
        x=part['features']
        assert x.shape==(SIZE,294) and x.dtype==torch.float32 and torch.isfinite(x).all()
        a.append(x)
        pred.append(predict(net,x).softmax(1)[:,1:].double().sum(1))
    m=(pred[0]+pred[1])*.5
    torch.testing.assert_close(m,parent['scores'],rtol=0.,atol=0.)
    np.testing.assert_array_equal(q,(.5/SIZE+.5*m/m.sum()).numpy())
    x=torch.cat(((a[0]+a[1])*.5,(a[0]-a[1]).abs(),torch.stack(pred,1).float()),1).numpy()
    assert x.shape==(SIZE,590) and np.isfinite(x).all()
    return x,ref['parts']


def run(jobs,root,work):
    gate=work/'moment76both.json'
    assert sha(gate)==GATE
    old=json.loads(gate.read_bytes())
    assert tuple(old['names'])==NAMES and old['table']==LAW and old['policy']==POLICY
    assert old['candidate'] and old['size']==SIZE
    m,seen,law,p,q=law_and_features(root,work)
    x,files=features(root,q)
    f=write(work/'slotFrame80.npy',np.save,x,allow_pickle=False)
    print('inputs verified',x.shape,f,file=sys.stderr,flush=True)
    del x
    data={'p':p,'q':q}
    starts=set()
    for name,s in zip(TAGS,SOURCES,strict=True):
        src=old['data'][name]
        path=work/(s[0]+'.json')
        assert path.name==src['file'] and sha(path)==src['sha']
        obj=json.loads(path.read_bytes())
        assert obj['center']['sha']==old['center']
        z=read_all(jobs,obj,s,m,seen,law,starts)
        assert len(z['slot'])==src['n'] and len(np.unique(z['slot']))==src['distinct']
        assert np.isfinite(z['values']).all() and (z['steps']>0).all() and (z['steps']<=350).all()
        np.testing.assert_array_equal(z['weight'],law[1][z['slot']])
        if name=='fit':
            bins,t,model=propose(q,z['slot'],z['steps'],z['values'][:,0])
            assert json.loads(json.dumps(model,allow_nan=False))==old['model']
            data.update(bins=bins,base=t[:,3])
        np.testing.assert_array_equal(pack(z,t,288),np.array(src['totals']))
        for col in ('block','slot','steps','values'):
            data[name+'_'+col]=z[col]
    assert len(starts)==old['start_digests']==1728
    g=write(work/'slotSample80.npz',np.savez,**data)
    return dict(gate=GATE,law=LAW,policy=POLICY,center=old['center'],reference=REFERENCE,
                source=files,bank=BANK,inputs=f,sample=g,sizes=[old['data'][s]['n'] for s in TAGS])


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(*map(Path,sys.argv[1:4])),allow_nan=False,indent=1))
