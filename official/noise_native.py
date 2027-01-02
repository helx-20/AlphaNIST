"""Build larger collectors from the sealed native gradient sampler. Use a 0.4 multiplier inside the Gaussian in training and evaluation."""
from pathlib import Path
from clean_high import sealed,write
import sys
ENGINE='ebb037f17e69529cd6aad28a71a2da69aa617143134014304b36585e542b7b04'
READER='ac118c1e8d493565caac65b52497149d9988370264301be897793b24d920e1c0'
EXTRA='364ad64d33cf25bb417ac729b6cf765486d6cf5816d0adc110543f715a005a2f'


def build(w,ver,devices,kind,nstep=7000):
    ranks=len(devices)
    assert ranks in (2,4,8) and len(set(devices))==ranks and set(devices)<=set(range(8))
    assert ver.isalpha() and ver.islower() and kind in ('random','scale','tiles','mean','even')
    assert nstep in (2000,4000,6000,8000,10000,12000,14000,16000)
    b=sealed(w/'clean130gdpa','version.sha',ENGINE)
    t=sealed(w/'preflight155gdpav','files.sha',READER)
    s=sealed(w/'strata97a','list.sha',EXTRA)
    a='core/'
    def mod(file,x,y,k=1,obj=b):
        key=a+file+'.py' if obj is b else file+'.py'
        assert obj[key].count(x)==k,(key,x,obj[key].count(x),k)
        obj[key]=obj[key].replace(x,y)
    def review(file,x,y,k=1):mod(file,x,y,k,t)
    assert b[a+'global_quota.py'].replace('d in (4,8)','d in (4,8,16)')==s['global_quota.py']
    b[a+'global_quota.py']=s['global_quota.py']
    mod('clean_ancestor',"'gdpa'",repr(ver))
    mod('continuation','world_size() != 4',f'world_size() != {ranks}')
    mod('continuation','four synchronized',f'{ranks} synchronized')
    mod('continuation','[None] * 4',f'[None] * {ranks}')
    mod('commit_guard','tick=ticks,ranks=4,',f'tick=ticks,ranks={ranks},')
    mod('pool_runtime','world_size()==4',f'world_size()=={ranks}')
    mod('search_trial','self.first+4',f'self.first+{ranks}')
    mod('search_trial','world_size()==4',f'world_size()=={ranks}')
    mod('search_trial','(8,7000)',f'(8,{nstep})')
    mod('risk_draw','organize(self,order,w.flatten(),4)',f'organize(self,order,w.flatten(),{ranks})')
    mod('risk_draw','size=n//8',f'size=n//{2*ranks}')
    mod('risk_draw','expected=(2.5*w.',f'expected=({10/ranks}*w.')
    mod('risk_coverage','n*20//8',f'n*20//{2*ranks}')
    mod('global_draw','R=2 or 4',f'R={ranks}')
    mod('global_draw','ranks in (2,4)',f'ranks=={ranks}')
    if kind not in ('random','even'):
        assert a+'strata_order.py' not in b
        b[a+'strata_order.py']=s['strata_order.py']
        signal={'scale':'sigma','tiles':'sigma,mu','mean':'mu'}[kind]
        mod('global_draw','    pick=layout(count,order,shift,d)',f"""    from strata_order import sorted_order,signals
    sigma,mu=signals(drawer.st,drawer.alg.actor.distribution,drawer.alg.entropy_coef)
    ranked=sorted_order(count,order,{signal})
    # Bound the conditional variance of the stratified order by 20/19 times the random-order bound.
    proof[2:7]*=20./19.
    pick=layout(count,ranked,shift,d)""")
    if kind=='even':
        assert ranks==4
        mod('global_draw','    count=quota(value,d)',"""    assert ranks==4 and d==8 and N%2==0
    count=2+(torch.randperm(N,device=w.device,generator=drawer.gen)%2==0).long()
    torch._assert_async((count.sum()==N*5//2)&((count==2).sum()==N//2),'near-equal counts')""")
        mod('global_quota','price=check_optimal(v,count)','price=check_optimal(torch.ones_like(v),count)')
    b[a+'noise_law.py']=(Path(__file__).resolve().parent/'noise_law.py').read_text()
    mod('pool_schedule','1000,2000,4000,7000)',f'1000,2000,4000,7000,{nstep})')
    mod('commit_guard','    unwrapped_act=alg.act',"""    from noise_law import install as apply_noise
    apply_noise(alg,int(raw.cfg.seed))
    unwrapped_act=alg.act""")
    mod('clean_four','param.clamp(lo,hi)==std','param.clamp(lo,hi)*0.4==std')
    mod('clean_four','entropy)/std*((param>=lo)','entropy)/std*0.4*((param>=lo)')
    if 'core/strata_order.py' in b:
        mod('strata_order','beta)/std*((p>=lo)','beta)/std*0.4*((p>=lo)')
    review('clean_review',"        data[seed]=dict(first=one('CLEAN_FIRST'),table=prob,weight=weight,","        details=[x[1:] for x in fields(log,'ACTUAL_NOISE') if x[0]==seed]\n        assert len(details)==32\n        def bound(row,j):\n            tick,mult,base,eff,old,ratio,recon,mean,square=map(float,row)\n            assert tick==j and mult==.4 and 0.<base<1.e4\n            assert abs(eff-.4*base)<1.e-6*base\n            assert 0<=old<5.e-5 and 0<=ratio<1.e-5 and 0<=recon<1.e-5\n            assert abs(mean)<.1 and .85<square<1.15\n            return (old,ratio,recon)\n        chk=[bound(row,j) for j,row in enumerate(details)]\n        assert len({tuple(row[1:4]) for row in details})==1\n        scale=dict(multiplier=.4,base4=float(details[0][2]),effective4=float(details[0][3]),\n                   samples=32*4096,errors=[max(a) for a in zip(*chk)],token=stamp(sum(details,[])))\n        data[seed]=dict(noise=scale,first=one('CLEAN_FIRST'),table=prob,weight=weight,")
    for f in ('clean_review','clean_snapshot'):
        review(f,'(8,7000)',f'(8,{nstep})')
        review(f,"'gdpa'",repr(ver))
    review('clean_review','R=4',f'R={ranks}')
    review('clean_review','R==4',f'R=={ranks}')
    review('clean_review','CleanRowsgdpaGrow',f'CleanRows{ver}Grow')
    review('clean_review',"['4', '5', '6', '7']",repr([str(j) for j in devices]))
    review('clean_review',"'0']]*4","'0']]*R")
    review('clean_review',"fields(log,'SOLVE_ENGINE'))==4","fields(log,'SOLVE_ENGINE'))==R")
    review('clean_snapshot','steps=4*N*cut',f'steps={ranks}*N*cut')
    review('global_reconcile','in (2,4)','in (2,4,8)',3)
    review('global_reconcile','return dict(ranks=r,updates=n',f'return dict(layout={kind!r},ranks=r,updates=n')
    for obj in b,t:
        for name,txt in obj.items():
            if name.endswith('.py'):compile(txt,name,'exec')
    print('WIDE_BUILD',ver,write(w/('clean130'+ver),b,'version.sha'),write(w/('preflight155'+ver),t,'files.sha'),flush=True)


if __name__=='__main__':
    _,root,ver,dev,k,length=sys.argv
    build(Path(root),ver,list(map(int,dev)),k,int(length))
