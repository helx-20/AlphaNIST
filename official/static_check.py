"""Join static feasibility to recorded nudge trials by full reset, preserving all attempts."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import torch
from static_replay import DESIGN,EVAL,READER,LANES,INITIAL,digest,COND,GATE,BASE
from nudge_replay import which
from nudge_check import COLLECTOR
from case_card import value

SHA='90e29a88ac06bd4140bebf0a07ce7f228ff5f7dbeee6409324a1927b85437a8d'


def verify(root,phase,ver,gpu,motion):
    assert phase in ('pilot','formal') and ver.islower() and len(ver)==len(motion)==1 and gpu in ('0','1')
    src=root/'case120nudge'
    design=src/'designa.pt'
    control=src/(phase+motion+'.pt')
    marker=BASE/('nudge120'+phase+'.json')
    record=json.loads(marker.read_bytes())
    assert digest(design)==DESIGN==record['proof']['design'] and digest(control)==record['proof']['source']
    ref,a=[torch.load(f,weights_only=True,map_location='cpu',mmap=True) for f in (design,control)]
    assert a['collector']==COLLECTOR and a['phase']==phase and a['design']==DESIGN
    path=root/'case120static'/(phase+ver+'.pt')
    h=digest(path)
    key=f'five-static120{phase}{ver}-8741'
    log=Path(key+'.log')
    lines=log.read_text(errors='replace').splitlines()
    assert lines.count(f'EVAL_VERIFIED {key} {gpu}')==lines.count(f'MECH_FINISH {key} {h}')==1
    data=torch.load(path,weights_only=True,map_location='cpu')
    assert data['design']==DESIGN and data['collector']==SHA and data['eval']==EVAL and data['reader']==READER
    assert data['phase']==phase and data['initial']==list(INITIAL) and data['gate']==GATE
    assert data['gates']==list(COND) and len(data['rows'])==len(which(phase))==len(a['rows'])//2
    assert lines.count(f"MECH_SAVED {phase} {len(data['rows'])} {h}")==1
    sample=data['sample']
    assert sample.shape==(5,256,3) and torch.isfinite(sample).all()
    prior=root/'case119accept'/'formala.pt'
    if prior.exists():
        check=torch.load(prior,weights_only=True,map_location='cpu',mmap=True)
        assert check['collector']==GATE and torch.equal(sample,check['sample'])
    kk=ref['lane']
    ix=ref['ix']
    calls=[]
    out={k:[] for k in ref['names']}
    for j,(i,r) in enumerate(zip(which(phase),data['rows'],strict=True)):
        assert r['index']==i and torch.equal(r['q'][kk],ref['states'][i,ix,13:22])
        for t in a['rows'][j*2:j*2+2]:
            assert t['index']==i and torch.equal(r['q'],t['q'])
            # Compare the cold Euler read to the cold one and every warm read to the warm one.
            if j==0 and t['mode']=='close':
                keep=[0,1,2,*range(6,13)]
                assert torch.equal(r['start'][:,keep],t['start'][:,keep])
                e=(r['start'][:,3:6]-t['start'][:,3:6]).abs()
                assert e.max()<1.e-4 and e[kk].max()<1.e-5
            else:
                assert torch.equal(r['start'],t['start'])
        gap,y=r['gap'],r['y']
        assert gap.shape==(LANES,2) and gap.dtype==torch.float32 and torch.isfinite(gap).all()
        assert y.shape==(LANES,3) and y.dtype==torch.bool
        assert torch.equal(y[:,:2],gap>=torch.tensor([-.0005,-.002]))
        calls.append(f'STATIC_BATCH {i} {len(kk)} {(~y[kk]).sum(0).tolist()}')
        for k,name in enumerate(ref['names']):
            lanes=kk[ix==k]
            ok=y[lanes]
            fail=(~ok).sum(0)
            same=(ok.all(1)).numpy()
            row=record['cases'][name]['rows'][j]
            assert row['row']==i and len(lanes)==8
            good=(np.asarray(row['mask']).reshape(2,8)&14)==0
            out[name].append(dict(row=i,all_ok=int(same.sum()),failed=fail.tolist(),
                depth_min_mm=(gap[lanes].amin(0)*1000).tolist(),mask=same,ok_and_safe=int((same&good).sum())))
    assert sorted(calls)==sorted(k for k in lines if k.startswith('STATIC_BATCH '))
    proof=dict(source=h,log=digest(log),nd=digest(marker),collector=SHA,gpu=int(gpu),phase=phase,
           samples=hashlib.sha256(sample.numpy().tobytes()).hexdigest(),gate=GATE)
    return value(dict(proof=proof,checks=list(COND),rows=out))


if __name__=='__main__':
    torch.set_num_threads(2)
    result=verify(Path(sys.argv[1]),*sys.argv[2:6])
    with Path(sys.argv[6]).open('x') as f:
        json.dump(result,f,allow_nan=False,separators=(',',':'),sort_keys=True)
        f.write('\n')
    print('full passes',sum(v['all_ok']==8 for a in result['rows'].values() for v in a))
    for k in ('R02','R06','R08','T05'):
        print(k,[v['row'] for v in result['rows'][k] if v['all_ok']==8])
