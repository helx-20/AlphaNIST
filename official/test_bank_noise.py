import torch
from copy import deepcopy
from bank_review import paired_noise,sig


def main():
    z=torch.arange(3*5*8).view(3,5,8).float()
    h='f'*64
    rows={}
    for i,k in enumerate(['d1','d2','s1','s2','n1','n2']):
        n=torch.tensor(([5,4,3] if i<2 else [1,2,2]))
        eps=torch.cat([a[:j] for a,j in zip(z,n)])
        rows[k]=dict(draw=9,noise=h,length=n,eps=eps,raw=z[:,0].clone())
    ref=dict(draw=9,noise='a'*64,first=sig(z[:,0].clone()))
    x=paired_noise(rows,ref,False)
    assert len(x['steps'])==15 and x['steps']['d1_d2']==12 and x['steps']['d1_n1']==5
    for k in range(7):
        r=deepcopy(rows)
        if k==0:
            r['d1']['eps'][4,0]+=1
        if k==1:
            r['s2']['noise']='b'*64
        if k==2:
            r['n1']['raw'][1,2]+=1
        if k==3:
            r['s1']['draw']=8
        if k==4:
            del r['s2']
        if k==5:
            r['n2']['length'][0]=0
        try:
            paired_noise(r,ref,k==6)
        except AssertionError:
            pass
        else:
            raise AssertionError(k)
    ref['noise']=h
    assert paired_noise(rows,ref,True)['prior_match']
    print('passed 15 pair overlaps, exact prior and seven mismatches')


if __name__=='__main__':
    main()
