"""Run CPU checks against the actual isolated training tree, not a separately patched clone."""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import torch

from rolling_build import build


def reject(f):
    try:
        f()
    except (AssertionError,RuntimeError,ValueError):
        return
    raise AssertionError('accepted invalid rolling history')


def test_samples():
    from rolling_samples import Paths,Cohort,crosscheck,validate,weights
    n=5
    cohort=Cohort(353,3,1)
    lanes=torch.arange(n)
    age=torch.zeros(n,dtype=torch.long)
    paths=Paths(n,'cpu',11)
    x=lanes[:,None].expand(-1,294).float()
    paths.observe(x,age,lanes)
    paths.observe(x+10,age+1,lanes,torch.tensor([.7,.3,.2,.75,.1]))
    done=torch.ones(n,dtype=torch.bool)
    unsafe=torch.tensor([False,True,False,True,False])
    w=torch.tensor([.442,1.004,1.98037,.0134,.887])
    paths.close(2,cohort,lanes,age+1,lanes,lanes,w,done,unsafe,unsafe,lanes)
    roots=lanes+2*n
    paths.observe(x+20,age,roots)
    paths.close(352,cohort,roots,age+349,lanes,lanes,w,done,done,~done,lanes+n)
    paths.close(353,cohort,roots,age,lanes,lanes,w,~done,~done,~done,lanes+n)
    data=paths.collect(cohort)
    assert data['x'][:,0,0].tolist()==[0,1,2,3,4,20,21,22,23,24]
    assert data['x'][:,1,0].tolist()==[0,11,12,3,14,20,21,22,23,24]
    assert validate(data,cohort,n).tolist()==[False]*5+[True]*5
    assert torch.equal(weights(data['meta']),w.repeat(2))
    field=torch.ones_like(lanes)
    bits=w.view(torch.int32)
    rows=torch.cat([torch.stack((field*2,lanes,lanes,field*2,1+unsafe.long()*2,bits,lanes),1),
                    torch.stack((field*352,lanes,lanes,field*350,field*2,bits,lanes+n),1)]).int()
    assert crosscheck(data,cohort,rows,lanes,n)==10
    from types import SimpleNamespace
    from rolling_samples import live_rows
    # The last terminal is still in the unflushed block. Ignore non-terminal garbage.
    buf=torch.full((128,n,5),-1,dtype=torch.int32)
    buf[:,:,2]=0
    buf[51,:]=rows[5:,2:]
    draw=SimpleNamespace(ticks=353,sealed=False,offset=300,block=128,chunks=[rows[:5]],buf=buf)
    assert torch.equal(live_rows(draw,cohort),rows)
    assert draw.offset==300 and len(draw.chunks)==1
    draw.offset=353
    draw.chunks.append(rows[5:])
    assert torch.equal(live_rows(draw,cohort),rows)
    for col in range(rows.shape[1]):
        changed=rows.clone()
        changed[1,col]+=1
        reject(lambda:crosscheck(data,cohort,changed,lanes,n))
    for col in (0,1,2,3,5,6,7,8):
        m=data['meta'].clone()
        m[0,col]=-1
        reject(lambda:validate(dict(data,meta=m),cohort,n))


def test_fit(folder):
    from rolling_samples import Cohort,META
    from rolling_fit import train,signature
    from state_risk import Risk,load
    n=64
    cohort=Cohort(400,50,10)
    old=Risk(3).state_dict()
    paths=[]
    for rank in range(2):
        i=torch.arange(n*50)
        label=torch.randint(2,(len(i),))
        ones=torch.ones_like(i)
        w=torch.rand(len(i))+.12
        m=torch.stack([i,i,i%n,ones,ones*0,label,w.view(torch.int32),i%5,i],1)
        file=folder/f'row-{rank}.pt'
        torch.save(dict(at=400,rank=rank,fields=META,network=signature(old),meta=m.int(),
                        x=torch.randn(len(i),1,294).expand(-1,2,-1).contiguous()),file)
        paths.append(file)
    before=torch.random.get_rng_state()
    with torch.inference_mode(),torch.device('cpu'):
        a=train(old,paths,cohort,n)
    assert torch.equal(before,torch.random.get_rng_state())
    d=load(paths[0])
    d['x'][-640:]*=5
    d['meta'][-640:,5]=1
    torch.save(d,paths[0])
    b=train(old,paths,cohort,n)
    assert a['summary']['current']==b['summary']['current']!=signature(old)
    assert a['summary']['before']!=b['summary']['before']
    assert a['summary']['sources'][0]['held']['paths']==640
    d['meta'][:2500,6]=torch.tensor(.03).view(torch.int32)
    torch.save(d,paths[0])
    assert train(old,paths,cohort,n)['summary']['current']!=b['summary']['current']


def test_laws():
    from rolling_samples import schedule
    from rolling_law import at_refresh,snapshot,first_after
    from risk_bands import BANDS,reference
    from online_starts import propose,options
    from test_online_starts import test
    from state_risk import Risk
    from search_trial import Trial
    from rolling_hook import Rolling
    assert BANDS['rolling']==(8,'any') and options('rolling')==(.5,28800)
    assert [first_after(c.at) for c in schedule(6000)]==[64350,128350]
    for u in (128,6000):
        t=Trial('rolling',66,u)
        assert t.arm=='control' and t.entropy==.006 and t.catalogs==(66,67)
    reject(lambda:Trial('rolling',66,1000))
    reject(lambda:Trial('rolling',142,6000))
    cells=torch.arange(8192)%35
    x=torch.randn(len(cells),294)
    def record(t):
        return snapshot(Risk(3).state_dict(),t,cells,x)
    info=record(0)
    info['versions']=[record(c.at) for c in schedule(6000)]
    count=torch.rand(len(cells),dtype=torch.float64)*500
    h=torch.stack((count*77,count,count*torch.rand_like(count)**5),1)
    for j,k in [(1,-1),(39,-1),(40,0),(79,0),(80,1),(119,1)]:
        v=at_refresh(info,j)
        assert v is (info if k<0 else info['versions'][k])
        q=propose(cells,h,'rolling',v,refresh=j)
        want=reference(cells.numpy(),h.numpy(),'rolling',info,refresh=j)
        torch.testing.assert_close(q,torch.from_numpy(want),atol=1.e-15,rtol=1.e-12)
    info['versions'][0]['first']-=1
    reject(lambda:at_refresh(info,40))
    cells=torch.arange(13,dtype=torch.int32)
    x=x[:13]
    info=record(0)
    info['versions']=[record(c.at) for c in schedule(128)]
    result,_=test(method='rolling',band_info=info)
    assert result['draw_summary']['boundaries']==[0,1950,3550]


if __name__=='__main__':
    torch.set_num_threads(2)
    torch.manual_seed(6172)
    with TemporaryDirectory() as d:
        root=Path(d)
        repo=Path(__file__).resolve().parents[1]
        v=build(repo,root/'v',True)
        assert v==build(repo,root/'v',False)
        sys.path.insert(0,str(root/'v'))
        test_samples()
        test_fit(root)
        test_laws()
        x=root/'v'/'commit_guard.py'
        x.write_text(x.read_text()+'\n')
        reject(lambda:build(repo,root/'v',False))
    print('ROLLING_OK')
