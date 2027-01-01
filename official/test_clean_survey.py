"""Enumerate exact slot/replicate probabilities; a constant score reproduces uniform."""
import torch
from clean_survey import table
from clean_law import law


def test():
    t=torch.arange(25,dtype=torch.long)%5
    n=torch.arange(25,dtype=torch.long)%5
    f=(torch.arange(4)[None,:]<n[:,None]).double()
    c=1+torch.arange(100,dtype=torch.float64).reshape(25,4)%60
    risk=torch.linspace(0,1,25,dtype=torch.float64)
    plans=table(t,f.mean(1),c.mean(1),{'r':risk,'c':torch.ones_like(risk)})
    for k in ['risk','root']:
        a=plans['r_'+k]
        p,q,_=law(t,risk,t<0,k)
        w=p/q
        obs=f*w[:,None]
        mu=float((q[:,None]*obs).sum()/4)
        v=float((q[:,None]*(obs-mu).square()).sum()/4)
        assert abs(a['variance']-v)<1.e-12 and abs(mu-.5)<1.e-12
        assert abs(a['step_product']-v*float((q[:,None]*c).sum()/4))<1.e-12
        assert abs(plans['c_'+k]['save_per_start'])<1.e-12 and abs(plans['c_'+k]['save_per_step'])<1.e-12
    print('CLEAN_SURVEY_OK',len(plans))


if __name__=='__main__':test()
