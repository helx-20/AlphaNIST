from balance_read import records,aggregate
import torch


def test():
    torch.manual_seed(911)
    torch.set_num_threads(2)
    for beta in (0.,.0024):
        u=401
        z=torch.randn((u,20,7,8),dtype=torch.double)
        z[:,:,4]=torch.rand((u,20,8)).double()+.01
        z[:,:,5]=(z[:,:,4].float()*.4).double()
        m=(z[:,:,4]<.985).double()
        z[:,:,6]=m
        z[:,:,0]*=m
        z[:,:,2]*=m
        mass=.5+torch.rand(u,1,1,dtype=torch.double)
        drawn=.5+torch.rand(u,20,1,dtype=torch.double)
        z[:,:,1]=mass*m
        z[:,:,3]=drawn*m
        stats=torch.zeros(u,16,dtype=torch.double)
        stats[:,7]=mass.flatten()
        stats[:,10]=drawn.mean(1).flatten()
        doc=dict(balance=z,stats=stats,coef=beta)
        a=records(doc,u,beta)
        b=a.clone()
        b[:,:,0]*=2
        obj=aggregate([a,b],beta)
        assert len(obj['windows'])==3 and obj['whole']['positions']==u*20
        for i in range(8):
            g=(1.5*a[:,0,0,i]-beta*a[:,0,1,i]).mean().item()
            assert abs(g-obj['whole']['first']['assigned'][i])<1.e-12
        for bad in (dict(coef=beta+.1),dict(stats=stats+1),dict(balance=z+1),dict(balance=z[:-1])):
            try:records({**doc,**bad},u,beta)
            except AssertionError:pass
            else:raise RuntimeError('bad monitor')
    print('SCALE_MEASURE_OK')


if __name__=='__main__':test()
