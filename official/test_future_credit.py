"""Check dense temporal score products, prefix alignment, absorption and fitted slopes."""
from unittest.mock import patch
import torch
import numpy as np
from test_control_credit import risk,store,direct
from test_control_fit import Net
from control_rows import layout
from control_fit import WIDTH,PENALTY
from control_batch import pack,unpack
from control_cross import eligible
from future_credit import configure,PILOT,FORMAL
from future_trace import RHO,innovations,by_hand,recede
from future_fit import moments,solve,merge,model
from future_batch import FitTape
from future_cross import HeldTape


def exact(noise,live):
    z=torch.zeros_like(noise,dtype=torch.double)
    for i,t in zip(*torch.where(live),strict=True):
        for k in range(int(t)):
            if live[i,k]:
                z[i,k]+=RHO**int(t-k)*noise[i,t]
    return z


def boundary():
    torch.manual_seed(8610)
    t=torch.arange(32)
    for cut in (0,1,8,16,24,31):
        end=max(0,cut-4)
        a=torch.randn(32,dtype=torch.double)
        b=torch.randn(32,dtype=torch.double)
        z=torch.stack((a,torch.where(t<cut,a,b)))
        live=torch.stack(((t>=end)&(t<=cut),(t>=end)))
        post=live&(t[None,:]>=cut)
        c=recede(z*post,live)
        torch.testing.assert_close(c,by_hand(z*post,live))
        torch.testing.assert_close(c[0]-c[1],(exact(z,live)[0]-exact(z,live)[1]))
        assert c[0,cut]==0 and c[1,31]==0 and (c[:,:end]==0).all()
        if cut:
            torch.testing.assert_close(c[0,cut-1],RHO*a[cut])
            # For the original lane, averaging the two R at the fork gives the
            # same prefix correction as averaging the two replayed paths.
            both=exact(z,live)
            prefix=both.mean(0)
            p=(z[:,cut]+both[:,cut]).mean()
            for i in range(cut-1,end-1,-1):
                torch.testing.assert_close(RHO*p,prefix[i])
                p=RHO*p+a[i]
            old=(t>=0)&(t<cut)
            before=by_hand(b[None,:],old[None,:])
            assert before[0,cut-1]==0
    try:
        recede(z,torch.stack((t!=5,t<8)))
    except RuntimeError:
        pass
    else:
        raise AssertionError('crossed reset')
    # Conditional expectation over mutually independent zero-mean signs.
    vals=torch.tensor([-1.,1.],dtype=torch.double)
    e=torch.cartesian_prod(*([vals]*4))
    score=e[:,:3]
    shock=e[:,1:]*(1.+score)
    assert torch.equal((score*shock).mean(0),torch.zeros(3,dtype=torch.double))
    assert (score*e[:,:3]).mean()==1.


def regression():
    rng=np.random.default_rng(61)
    x=np.c_[np.ones(120),rng.normal(size=(120,7)),np.full(120,.4)]
    y=rng.normal(size=(120,8))
    w=np.exp(rng.normal(size=120))
    m=x.T@(w[:,None]*x)
    u=x.T@(w[:,None]*y)
    diag=np.r_[w.sum(),(w[:,None]*y).sum(0),(w[:,None]*abs(y)).sum(0)]
    out=solve(m,u,diag)
    assert out['used']==8
    a=np.asarray(out['coef'])
    reg=m[1:8,1:8].diagonal()-(m[0,1:8]**2)/m[0,0]
    eye=np.diag(np.r_[0.,reg])*PENALTY
    expected=np.linalg.solve(m[:8,:8]+eye,u[:8])
    np.testing.assert_allclose(a[:8],expected,rtol=1.e-10,atol=1.e-10)
    assert (a[8]==0.).all()


@torch.no_grad()
def run():
    torch.manual_seed(32480)
    net=risk()
    actor=Net()
    params,_,dim=layout(actor)
    assert configure(FORMAL[0][1],net,'cpu','',{}).keywords['beta'] is None
    beta=configure(PILOT,net,'cpu','',{}).keywords['beta']
    assert beta[0].shape==(WIDTH,) and beta[1].shape==(WIDTH,8)
    centers=tuple(torch.randn(dim,dtype=torch.double)*.005 for _ in range(2))
    scale=torch.rand(dim,dtype=torch.double)+.1
    held=HeldTape(net,beta,centers,scale,True)
    fit=FitTape(net,centers,True)
    ids=[123456,654321,0,1]
    data={k:[] for k in ids}
    for t in (0,32):
        st=store(actor,3)
        if not t:
            for v in (*st.observations.values(),st.actions,st.values,*st.distribution_params):
                if v.stride()[0]:v[:8,2]=v[:8,1]
        age=torch.arange(t,t+32)[:,None].expand(32,3).clone()
        time=age[:,0].clone()
        age[time>=9,0]-=9
        adv=torch.randn(32,3)
        lane=torch.tensor([0,0,1,2])
        frame=pack(st,adv,age,lane)
        pre=torch.stack((time<9,(time>=9)&(time<44)))
        sides=torch.stack((time<36,time<52))
        tails=eligible(sides,t,torch.tensor([8,8]))
        keep=torch.cat((pre,tails))
        live=torch.cat((pre,sides))
        fit.add(ids[:2],frame[:2],pre)
        with patch('stream_scores.DIM',dim):
            held.add(actor,st,lane,ids,frame,live,keep,None)
        for key,row,mask in zip(ids,frame,live,strict=True):
            data[key].append(row[mask])
    coef=[]
    true=[]
    diag=[]
    for k in ids:
        tape=torch.cat(data[k])
        args,x,adv=unpack(net,tape)
        score=direct(actor,params,args)
        y=adv.double()@score
        now=x@beta[0]
        h=x@beta[1]
        shock=(h*innovations(*args[1:])).sum(1)
        cross=torch.zeros_like(score)
        past=torch.zeros_like(shock)
        for t in range(len(score)):
            for i in range(max(t-int(tape[t,-2]),0),t):
                cross[t]+=RHO**(t-i)*score[i]
                past[i]+=RHO**(t-i)*shock[t]
        torch.testing.assert_close(past@score,shock@cross)
        true.append(torch.stack((y,now@score,past@score)))
        if k>=4096:
            w=1.7 if k==ids[0] else .27
            direction=y-len(x)*sum(centers)/2.
            coef.append(moments(x,x.new_full((len(x),),w),score.square().sum(1),score@direction,adv,
                                cross.square().sum(1),cross@direction,innovations(*args[1:])))
        first=0 if k>=4096 else 8
        diag.append(torch.stack((h[first:].square().sum(),shock[first:].square().sum())))

    z=torch.stack(true)
    diag=torch.stack(diag)
    w=torch.tensor([1.7,.27])
    dt=torch.tensor([9,35])
    fit.closed(actor,ids[:2],z[:2,0].float(),dt,w)
    fitdata=fit.finish()
    assert len(fitdata['checks'])==2 and len(fitdata['trace_checks'])==1
    learned=merge([fitdata])
    model(learned,'cpu')
    for k in coef[0]:
        torch.testing.assert_close(fitdata[k],coef[0][k]+coef[1][k],atol=.0002,rtol=5.e-5)
    held.close(ids[:2],z[:2,0].float(),dt,w,False)
    pair=torch.tensor([[28,44]])
    y=z[2]-z[3]
    held.close([0],y[:1].float(),pair,torch.ones(1),True)
    out=held.finish()
    torch.testing.assert_close(out['ref_diag'],diag[:2]*w.double()[:,None].square(),rtol=5.e-6,atol=1.e-6)
    torch.testing.assert_close(out['pair_diag'],(diag[2:3]+diag[3:])/4,rtol=5.e-6,atol=1.e-6)
    for key,X,times,weights in [('reference',z[:2],dt,w.double()),('pairs',y[None],torch.tensor([-16]),[.5])]:
        for j,(m,d,g) in enumerate(zip(X,times,weights,strict=True)):
            for i,h in enumerate((torch.ones_like(scale),scale)):
                for v in ([1.,0.,0.],[1.,-1.,0.],[1.,0.,-1.],[1.,-1.,-1.],[0.,.5,.7]):
                    a=torch.tensor(v,dtype=torch.double)
                    l,r=[(a@m-d*a[0]*c)*h*g for c in centers]
                    torch.testing.assert_close(a@out[key][j,i]@a,l@r,rtol=5.e-5,atol=1.e-5)



if __name__=='__main__':
    torch.set_num_threads(2)
    boundary()
    regression()
    run()
    print('Temporal regression, exact scores, shared prefix, absorption and two scales passed')
