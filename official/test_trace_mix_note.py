"""Synthetic independent archive and altered identity/diagonal tests."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
import torch
import copy
from trace_mix import packed,analyze,collect
from trace_mix_note import format_report,verify


def main():
    ref=json.loads(Path(__file__).with_name('traceMix95pilot.json').read_text())
    common={k:ref[k] for k in ('shapes','names','source','trace_code','code','policy','simulation')}
    x=dict(**common,mode='formal',fit='fit',reference='reference',counts=[[4,20]]*192)
    torch.set_num_threads(1)
    u=np.random.default_rng(442)
    mat=u.normal(size=(96,3,23))+u.normal(size=(1,3,23))
    mix=collect(torch.tensor(mat),((4,5),(3,)),torch.tensor(u.normal(size=23)))
    f=dict(**common,model=mix)
    x['law']=copy.deepcopy(mix['law'])
    g=dict(reference=common['source'],policy=common['policy'],version=common['simulation'],
           code=common['trace_code'],mode='formal',lam=[.9,.5,0.],rows=x['counts'])
    g['blocks']=[dict(index=i,vector=str(i)) for i in range(52100,52388)]
    keys=[[b['index'],sha256(json.dumps(b,sort_keys=True,indent=1).encode()).hexdigest(),b['vector']] for b in g['blocks']]
    f['train']=keys[:96]
    x['test']=keys[96:]
    rng=np.random.default_rng(31)
    v=rng.normal(size=(2,3,192,17))
    gram=np.stack([v[:,i]@v[:,j].transpose(0,2,1) for i,j in ((0,0),(0,1),(1,1),(0,2),(2,2))],axis=1)
    pair=packed(gram)
    x.update(pairs=pair.tolist(),stats=analyze(pair,12))
    g['pairs']=np.moveaxis(2*pair[:,:,:5],1,0).tolist()
    verify(x,f,g,'fit','reference',ref,12)
    assert '38 项' in format_report(x,f,[('data','a'*8)])
    for affected,key,value in [(x,'fit','bad'),(x,'reference','bad'),(f['model']['law']['axis'],'base',1.5),
                               (x['law']['trace']['coeff'],0,1.7),(f['model']['moments']['axis']['same'][0],3,2.),
                               (g['blocks'][7],'vector','bad'),(x['test'][3],1,'bad'),(g['pairs'][0][13],0,99.)]:
        original=affected[key]
        affected[key]=value
        try:
            verify(x,f,g,'fit','reference',ref,12)
        except AssertionError:
            pass
        else:
            raise AssertionError(key)
        affected[key]=original
    print('TRACE MIX REPORT OK')


if __name__=='__main__':
    main()
