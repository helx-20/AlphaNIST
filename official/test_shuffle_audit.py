"""Red-team the allocation, replay seeds, movements and first minibatch variance on CPU."""
import copy
import hashlib
import torch
from whole_audit import verify_rank
from shuffle_audit import sequence,loaded,D
from shuffle_moment import group_variance


def reject(f):
    try:
        f()
    except AssertionError:
        return
    raise AssertionError('bad packet accepted')


def main():
    torch.set_num_threads(2)
    age=torch.zeros(4096,dtype=torch.long)
    age[5:]=44
    weight=torch.ones(4096)
    pred=torch.ones(4096,2,dtype=torch.double)
    pred[16:20,0]=100.
    score=(pred[:,0]-89.64052278119091).clamp_min(0.)
    z=dict(t=8,weight=weight,prediction=pred,score=score,age=age,prob=weight*.1,
           lineage=weight,task=age%5,src=torch.tensor([16,17]),choice=torch.tensor([1,0]),dst=torch.tensor([1,0]))
    counts=[360,4091,5,4,2]
    assert verify_rank('price',z,counts,8).sum()==2
    reject(lambda:verify_rank('price',z,[360,4091,5,20,2],8))
    reject(lambda:verify_rank('price',dict(z,src=z['src'].flip(0)),counts,8))
    pred[:,0]=1.
    score.zero_()
    reject(lambda:verify_rank('price',z,counts,8))
    empty=z['src'][:0]
    assert verify_rank('price',dict(z,src=empty,dst=empty,choice=empty),[360,4091,5,0,0],8).sum()==0
    d={k:torch.full((D,),float(i)) for i,k in enumerate(['original','a','b'],1)}
    keys=[hashlib.sha256(x.numpy().tobytes()).hexdigest() for x in d.values()]
    v,y,u=loaded(d,keys)
    assert (v==1.).all() and (y==2.5).all() and u==D/2
    reject(lambda:loaded(d,keys[::-1]))
    i,j=14910,1
    orders=[dict(step=1440020,seed=25760000+16*i+4*j+k,order=str(k)*64,normalization='a'*64,
                 actor='b'*64,critic='c'*64,rates=[.0001]*20) for k in [0,1,0]]
    rpt=dict(rates=True,identical=True,peak=0.,relative=0.)
    r=dict(replay=dict(records=orders,repeat=rpt),oracle=0.,replay_max=0.,initial_gradient=keys[0],move=keys[1:],
           row=dict(gap=0.,error=0.,full2=[2.]*2,sum2=[400000.]*2,
                    conditional=[group_variance(131072,400000.,2.)]*2))
    s,p,a=sequence(r,i,j,True)
    assert s==(('0'*64,'1'*64),) and p[0]==keys
    assert a['post_buffers']=='a'*64
    other=copy.deepcopy(r)
    for step in other['replay']['records']:
        step['normalization']='f'*64
    s2,p2,a2=sequence(other,i,j,True)
    assert s2==s and p2!=p and a2['post_buffers']!=a['post_buffers']
    different=copy.deepcopy(r)
    different['replay']['records'][1]['order']='d'*64
    assert sequence(different,i,j,True)[0]!=s
    reject(lambda:sequence(r,i,0,True))
    reject(lambda:sequence(r,i,j,False))
    for k,w in [('step',1440000),('order','0'*64),('normalization','0'*64),('rates',[.1]*20)]:
        t=copy.deepcopy(r)
        t['replay']['records'][1][k]=w
        reject(lambda:sequence(t,i,j,True))
    t=copy.deepcopy(r)
    t['row']['sum2'][0]+=50
    reject(lambda:sequence(t,i,j,True))
    print('SHUFFLE_AUDIT_OK')


if __name__=='__main__':
    main()
