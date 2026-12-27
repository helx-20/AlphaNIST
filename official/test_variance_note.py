import copy
import numpy as np
from variance_note import verify,render,match,CODE,BUNDLE,CLOCK,NAMES
from variance_stats import inference,aggregate


def synthetic():
    rng=np.random.default_rng(9832)
    rec=[]
    card=[]
    x=[]
    for index in range(52100,52388):
        pieces=[]
        for rank in (0,1):
            # Three overlapping sets. Quota loss, candidate shortage, nonpositive net priority.
            users=np.array([[1,1,1],[1,0,1],[1,1,0],[1,0,0],[0,1,0],[0,1,0]],bool)
            n=len(users)
            steps=rng.integers(1,60,(n,2))
            vec=np.c_[steps.mean(1),rng.random((n,2))*[11.,40.]]
            ref=int(rng.integers(98,126))
            base=[ref,ref*int(rng.integers(54,64)),ref*rng.uniform(30.,50.),ref*rng.uniform(110.,150.)]
            new=int(rng.integers(380,600))
            row=dict(base=base,denominator=new,use=users,steps=steps,vec=vec,quota=5,
                     eligible=[4,4,8],short=[1,1,0],ties=[1,2,0],blocked=[0,0,3])
            card.append(row)
            rec.append(dict(index=index,rank=rank,initial=str((index,rank)),reference=ref,new=new,union=n,
                    rows=dict(pairs=dict(paths=2*n),reference=dict(paths=ref)),counts=users.sum(0).tolist(),
                    **{k:row[k] for k in ('quota','eligible','short','ties','blocked')}))
            pieces.append(np.r_[base,new,(users.T@vec).ravel()])
        x.append(np.sum(pieces,0))
    v=np.stack(x)
    return dict(version=CODE,sensor=BUNDLE,mode='formal',arms=NAMES,times=list(CLOCK),
                count=288,window=[352,384],reference_window=[352,416],checks=47,
                measure=v.tolist(),detail=aggregate(card),records=rec,stats=inference(v.reshape(3,96,14),45))


def main():
    d=synthetic()
    t=verify(d,45)
    assert t==576
    s=render(d,t,[('input.json','98765')])
    assert '92,160' in s and '三者共有 576 对' in s and '1,728' in s
    for bad in range(7):
        e=copy.deepcopy(d)
        if bad==0:
            e['measure'][99][1]+=1.
        if bad==1:
            e['records'][395]['short'][0]+=1
        if bad==2:
            e['detail']['overlap'][0][1]-=1
        if bad==3:
            e['records'][19]['rank']=0
        if bad==4:
            e['stats']['scales']['raw']['action_minus_none']['upper']+=.05
        if bad==5:
            e['records'][0]['rows']['pairs']['paths']-=1
        if bad==6:
            e['detail']['methods']['net']['cost']*=1.01
        try:
            verify(e,45)
        except AssertionError:
            continue
        raise AssertionError(bad)
    print('VARIANCE_NOTE_OK')


if __name__=='__main__':
    main()
