"""Regress counterfactual law reconstruction and match sampled failures to PPO exactly."""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import torch

from rolling_build import build


def reject(f):
    try:
        f()
    except AssertionError:
        return
    raise AssertionError('corruption accepted')


def run():
    from rolling_audit import law_effects,match_ppo
    from rolling_samples import schedule
    from rolling_law import snapshot
    from state_risk import Risk
    from test_online_starts import test
    cells=torch.arange(13,dtype=torch.int32)
    x=torch.randn(len(cells),294)
    def version(t):
        return snapshot(Risk(3).state_dict(),t,cells,x)
    info=version(0)
    info['versions']=[version(c.at) for c in schedule(128)]
    result,coverage=test(method='rolling',band_info=info)
    d=result['draw_summary']
    summary=law_effects(cells,d)
    assert len(summary)==2 and [v['version'] for v in summary]==[1,2]
    for j,v in enumerate(summary):
        assert v['windows']==1 and v['switch']['first']==1950+1600*j
        assert v['switch']['crossing_different']>0
        assert v['switch']['crossing']>=v['switch']['crossing_different']
    q=d['laws'].clone()
    q[1,0]*=1.1
    reject(lambda:law_effects(cells,dict(d,laws=q)))
    rows=d['rows'].clone()
    ids=(rows[:,0]>1950)&(rows[:,0]-rows[:,3]<1950)
    rows[ids,5]+=1
    reject(lambda:law_effects(cells,dict(d,rows=rows)))
    end,lane,slot,length,result,bits,tickets=d['rows'].long().T
    n=64
    a=torch.stack(((end-1)*n+lane,(end-length)*n+lane,slot,length,0*lane,
                   (result==3).long()+2*(result==2).long(),bits,cells[slot]%5,tickets),1)
    for c in schedule(128):
        start=end-length
        m=a[(start>=c.start)&(start<c.stop)].int()
        out=match_ppo(dict(meta=m),coverage,c,n)
        assert out['failures']==int((m[:,5]!=0).sum())>0
        m[m[:,5]!=0,6]+=1
        reject(lambda:match_ppo(dict(meta=m),coverage,c,n))


if __name__=='__main__':
    torch.set_num_threads(2)
    torch.manual_seed(607)
    with TemporaryDirectory() as tmp:
        d=Path(tmp)/'code'
        build(Path(__file__).resolve().parents[1],d,True)
        sys.path.insert(0,str(d))
        run()
    print('ROLLING_AUDIT_OK')
