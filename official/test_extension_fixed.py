"""Closed-form checks for fixed-input tail comparisons."""
import math
import torch
from extension_fixed import compare


def main():
    task=torch.arange(5).repeat_interleave(2)
    a=torch.ones(8,dtype=torch.float64)
    x=a.new_zeros(len(task),8)
    cap=a[:7].clone()
    fixed=compare((x,a),(x,a),cap,task)['macro']
    assert fixed['n']==10 and fixed['mean_only']==0
    assert abs(fixed['both']-(1.-math.erf(1./math.sqrt(2))**7))<1.e-12
    for k in ('interaction','mean_change','sd_change'):
        assert fixed[k]==0.
    y=x.clone()
    y[:3,2]=2.
    y[3:,3]=-1.
    y[:,7]=50.  # The gripper does not enter the union.
    b=a*.5
    mean=compare((x,a),(y,a),cap,task)['macro']
    scale=compare((x,a),(x,b),cap,task)['macro']
    assert mean['mean_only']==.3 and abs(mean['sd_change'])<1.e-12 and mean['mean_change']>0
    assert scale['mean_change']==0 and scale['sd_change']<0
    both=compare((x,a),(y,b),cap,task)['macro']
    assert both['new_mean']==mean['both'] and both['new_sd']==scale['both']
    assert abs(both['interaction'])>.01
    reverse=compare((y,b),(x,a),cap,task)['macro']
    for k in ('mean_change','sd_change'):
        assert abs(reverse[k]+both[k])<1.e-12
    for labels in (task[:-1],task*0,task+1):
        try:
            compare((x,a),(y,b),cap,labels)
        except AssertionError:
            pass
        else:
            raise AssertionError('invalid task labels accepted')
    print('EXTENSION_FIXED_OK')


if __name__=='__main__':
    main()
