from copy import deepcopy
from pathlib import Path
import sys
import torch
from nested_reset import TASK_MIX,floor as lower
from reset_schedule import SCHEDULE
from risk_bands import groups,prepare,verify,BANDS,reference
from online_starts import propose
from online_report import verify as replay
from target_reset import probabilities
from search_trial import Trial
from state_risk import load
from test_online_starts import test as simulate,reject


def test():
    torch.set_num_threads(1)
    cells=torch.arange(5*103)%5
    probs=torch.tensor([[.75,.125,.125]]).repeat(len(cells),1)
    uniform,_=probabilities(cells)
    j=torch.arange(len(cells))
    n=(j%37).double()
    h=torch.stack((n*(j%350+1),n,(j%7==0)*n),1)
    for m in BANDS:
        g=groups(cells,probs,m)
        # ceil(1.03/5.15/10.3/25.75/51.5) per task. Equal scores favor low IDs.
        assert g[::5].tolist()==[0]*2+[1]*4+[2]*5+[3]*15+[4]*26+[5]*51
        info=dict(groups=g,probabilities=probs)
        for past in (h,h*0):
            q=propose(cells,past,m,info,refresh=10)
            ref=reference(cells.numpy(),past.numpy(),m,info,refresh=10)
            torch.testing.assert_close(q,torch.from_numpy(ref),rtol=1e-12,atol=1e-15)
            floor=lower(m) if m in TASK_MIX else (1-max(SCHEDULE[m]) if m in SCHEDULE else .5)
            assert (q>=floor*uniform).all()
            if not past.any():
                torch.testing.assert_close(q,uniform,rtol=1e-13,atol=1e-15)
        t=Trial(m,102,1000)
        assert t.control.seeds==t.seeds and t.arm=='control' and t.entropy==0.
        z=torch.arange(13,dtype=torch.int32)
        small=dict(groups=groups(z,probs[:13],m),probabilities=probs[:13])
        result,cov=simulate(method=m,band_info=small)
        altered=deepcopy(result)
        altered['draw_summary']['band_info']['groups'][0]=4
        reject(lambda:replay(0,altered,cov,64,method=m))
    probs[-1]=torch.tensor([.1,.05,.85])
    assert groups(cells,probs,'band')[-1]==5 and groups(cells,probs,'bandtotal')[-1]==0
    from online_starts import options
    assert options('bandtotal')==(.5,9600)
    assert options('bandlong')==options('bandvar')==(.5,28800)
    g=groups(cells,probs,'bandtotal')
    info=dict(groups=g,probabilities=probs)
    for m in ('bandlong','bandvar','bandfloor','bandlimit'):
        assert torch.equal(groups(cells,probs,m),g)
    same=propose(cells,h,'bandtotal',info)
    assert torch.equal(same,propose(cells,h,'bandlong',info))
    assert not torch.equal(same,propose(cells,h,'bandvar',info))
    for m in ('bandfloor','bandlimit'):
        assert options(m)==(.5,9600)
        updated=propose(cells,h,m,info)
        assert not torch.equal(same,updated)
        if m=='bandlimit':
            assert (updated<=4*uniform).all()
    print('RISK_BANDS_OK')


def with_model(root):
    f=root/'rollouts'
    ref=load(f/'StableScale20.pt')['summary']
    cells=torch.arange(8192)%35
    x=torch.randn((8192,294),generator=torch.Generator().manual_seed(439))
    state=torch.get_rng_state()
    info=prepare(f,ref,list(x.split(4096)),cells,'band','catalog',55)
    r=verify(f,info,cells,'band','catalog',55)
    assert r['score_error']==0 and torch.equal(state,torch.get_rng_state())
    reject(lambda:verify(f,info,cells,'band','wrong',55))
    info['features'][0,0]+=1
    reject(lambda:verify(f,info,cells,'band','catalog',55))
    print('BAND_MODEL_OK',r['model'][:8])


if __name__=='__main__':
    test()
    if len(sys.argv)>1:
        with_model(Path(sys.argv[1]))
