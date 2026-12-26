"""Check post-fork occupancy by enumerating active pairs on each step."""
import numpy as np
from opposed_ledger import occupancy,compare_pairing,W,combine


def test():
    ticks=96
    scenarios=[
        # fork, task, next reset of original and duplicate. None means live at end.
        (8,0,31,32),(8,1,32,33),(8,1,33,34),(8,1,96,96),(8,2,96,None),
        (16,2,17,17),(24,3,34,35),(32,3,40,41),(32,3,42,41),(32,3,None,None),
        (48,4,None,96),(64,4,80,80),(88,4,None,None)]
    buf=[]
    moves=[]
    tasks=[]
    expected=[]
    for j,(t,k,a,b) in enumerate(scenarios):
        src=2*j
        dst=src+1
        buf.extend([src,t*W+dst])
        if a is not None:
            buf.append(a*W+src)
        if b is not None:
            buf.append(b*W+dst)
        moves.append([t,src,dst])
        tasks.append(k)
        x=[u for u in range(t,ticks) if a is None or u<a]
        y=[u for u in range(t,ticks) if b is None or u<b]
        z=sorted(set(x)&set(y))
        later=[u for u in z if u//32>t//32]
        end=z[-1]+1
        expected.append(dict(count=1,paired=len(z),same_block=len(z)-len(later),past_block=len(later),
           past_pairs=int(bool(later)),crossed=len([u for u in later if u%32==0]),
           exits=int(end in (a,b)),active=int(end not in (a,b)),src_end=int(end==a),dst_end=int(end==b),
           both=int(end==a==b),source=len(x),copy=len(y),source_alone=len(x)-len(z),copy_alone=len(y)-len(z)))
    d=occupancy(np.sort(buf),ticks,np.array(moves),np.array(tasks))
    assert d==[combine([v for v,k in zip(expected,tasks,strict=True) if k==i]) for i in range(5)]
    one=combine(d)
    obs=dict(**one,error=0.,matched=32)
    v=dict(original_steps=one['source'],steps=one['copy'],selected=len(scenarios),cross_steps=one['past_block'])
    compare_pairing(one,obs,v)
    for field in ('count','paired','crossed','exits','active','src_end','dst_end','both','error','matched'):
        r=dict(obs)
        r[field]+=1 if field!='matched' else -32
        try:
            compare_pairing(one,r,v)
        except AssertionError:
            continue
        raise AssertionError(field)
    print('OPPOSED_LEDGER matched 13 lifetime cases, 10 rejected corrupted fields')


if __name__=='__main__':
    test()
