"""Check the offline write/revisit index against a clock-by-clock replay, including ties."""
import numpy as np
from short_offer import tally


def explicit(seed):
    w=8
    ticks=830
    rng=np.random.default_rng(seed)
    task=np.arange(5)
    coins=np.random.Generator(np.random.PCG64(seed+907000))
    resets=[]
    fail=[]
    label=[]
    active={}
    archive={}
    x=np.zeros((8,5,8),int)
    raw=np.zeros((8,5,11),int)
    first=np.zeros_like(raw)
    seen=set()
    coin_seen=set()
    for lane in range(w):
        tag=lane%5
        active[lane]=(0,tag,0,None,False,False)
        resets.append([lane,tag])
    for t in range(ticks):
        writes={}
        for lane in range(w):
            root,slot,offset,old,toss,is_first=active[lane]
            length=t-root+1
            if (t==0 and lane in (0,5)) or (t==1 and lane in (1,6)):
                bad=True
            elif rng.random()>.22 and length<16:
                continue
            else:
                bad=bool(rng.integers(2))
            if old and old[0]<=8 and root<=ticks-350:
                a=old[0]
                val=np.array([1,toss,not bad,bad and length<=8,bad and 8<length<=32,
                              bad and length>32,0,length,bad and length<=a,bad and length==a,toss*length])
                raw[a-1,slot]+=val
                if is_first:
                    first[a-1,slot]+=val
            if bad:
                fail.append([t*w+lane,root*w+lane,slot,1,1,1,0])
                if offset==0:
                    if length<=8:
                        x[length-1,slot,0]+=1
                    writes.setdefault(slot,(length,t*w+w-1-lane))
            key=int(rng.integers(5))
            old=archive.get(key)
            toss=bool(coins.integers(0,2**32,dtype=np.uint32)<2**31)
            a,code=old or (0,-1)
            offset=max(a-8,0) if toss else 0
            f=code not in seen
            if 1<=a<=8 and t+1<ticks:
                out=x[a-1,key]
                out[6]+=1
                out[7]+=toss
                out[2]+=f
                out[4]+=int(f and t+1<=ticks-350)
                seen.add(code)
                if toss:
                    out[5]+=code not in coin_seen
                    coin_seen.add(code)
            resets.append([(t+1)*w+lane,key])
            label.append([code if offset else -1,offset])
            active[lane]=(t+1,key,offset,old,toss,f)
        for slot,(a,k) in writes.items():
            if a<=8:
                x[a-1,slot,1]+=1
                x[a-1,slot,3]+=t<=ticks-352
        archive.update(writes)
    rec=np.asarray(resets)
    rows=np.array(fail)
    lab=np.array(label)
    u,v=tally(rows,rec,lab,w,ticks,task,seed)
    np.testing.assert_array_equal(u,x)
    np.testing.assert_array_equal(v['all'],raw)
    np.testing.assert_array_equal(v['first'],first)
    lab[0,0]+=1
    try:
        tally(rows,rec,lab,w,ticks,task,seed)
    except AssertionError:
        return
    raise AssertionError('mismatched assignment accepted')


if __name__=='__main__':
    for seed in range(24):
        explicit(seed)
    print('24 clocks replayed exactly, 24 mismatched source records rejected')
