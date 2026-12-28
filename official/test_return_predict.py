"""Compare a literal scan to vectorized labels. At the last close time an offer is ineligible."""
import numpy as np
from return_predict import ends,classify,panel


def compare(d,finish):
    info=classify(d,finish)
    all_ends=np.full(len(d['coins']),-1)
    all_ends[d['coins']]=finish
    seen=0
    for sid in range(len(d['write'])):
        ids=np.flatnonzero(d['id']==sid)
        uses=ids[d['coins'][ids]]
        if len(uses)<2:
            continue
        row=seen
        seen+=1
        u,v=uses[:2]
        goal=max(all_ends[u],all_ends[v])
        assert info['ids'][row]==sid and info['initial'][row]==goal
        assert info['cls'][row]==int(d['y'][u]>0)+int(d['y'][v]>0)
        after=[j for j in ids if d['draw'][j]>goal]
        expect=-1 if not after else int(d['coins'][after[0]])*3+d['y'][after[0]]
        assert info['offer'][row]==expect
        a=[d['y'][j] for j in after if d['coins'][j]]
        assert info['more'][row]==len(a)
        assert list(info['walk'][row])==(a+[-1,-1])[:2]
    assert len(info['ids'])==seen
    return info


def main():
    assert list(ends(np.array([0,1,2,3,5,6,11],np.int64),3))==[1,-1,1,2,3,-1,-1]
    d=dict(id=np.zeros(7,int),y=np.array([0,2,2,2,0,0,1]),coins=np.array([1,1,1,1,0,1,1],bool),
           draw=np.array([1,1,3,9,10,11,11]),write=np.array([1]),task=np.array([1]),prior=np.array([12]))
    r=compare(d,np.array([9,4,7,12,18,19]))
    a=panel(r)[1]['summary']
    assert (a['changed'],a['eligible'],a['tie'],a['skipped'])==(1,1,1,2)
    assert a['offered']==[[1,0,0],[0,0,0]] and a['pairs'][0][1]==1
    random=np.random.default_rng(107)
    for _ in range(150):
        n=random.integers(1,151)
        m=random.integers(0,1600)
        d=dict(id=random.integers(n,size=m),y=random.integers(3,size=m),
               coins=random.random(m)<.5,draw=np.sort(random.integers(1,250,size=m)),write=np.arange(n),
               task=random.integers(5,size=n),prior=random.integers(1,343,size=n))
        finish=d['draw'][d['coins']]+random.integers(1,31,size=d['coins'].sum())
        compare(d,finish)
    print('150 histories, ties, overlapping starts, same-clock exclusion and next-lane resets passed')


if __name__=='__main__':
    main()
