"""Small adversarial examples for inherited history, two-generation forks and censoring."""
import numpy as np

from grow_novel import resolve,mark,failures,coverage,compare


def rejects(f,*args):
    try:
        f(*args)
    except AssertionError:
        return
    raise AssertionError('invalid input accepted')


def ancestry():
    width=8
    at=np.r_[np.arange(8),20*8,21*8+1,22*8+2,350*8+np.arange(3,8)]
    moves=np.array([[8,0,1],[16,1,2],[352,4,6]])
    end=np.array([19*8,20*8+1,349*8+4])
    where=np.array([0,0,4])
    y=resolve(at,end,where,moves,360,width)
    natural,cut,open_=y
    assert list(natural)==[3,0,0,1,1,1,1,1]+[0]*8
    assert np.flatnonzero(cut).tolist()==[1,2,14]
    assert open_.tolist()==[0]*8+[1,1,1,1,2,1,0,1]
    rejects(resolve,at,end,np.array([0,1,4]),moves,360,width)
    rejects(resolve,at,end,where,np.array([[8,0,1],[16,0,1]]),360,width)
    rejects(resolve,at,end,where,moves,380,width)
    rejects(resolve,at,end,where,moves[::-1],360,width)
    return y


def test():
    outcomes=ancestry()
    tasks=np.arange(10)%5
    seen=mark(np.array([4]),10)
    ids=np.array([1,2,3,2,4,5,6,7,2,3,9,1,8,4,0,7])
    r=dict(slots=ids,where=np.array([0,0,4]),slot=np.array([1,1,4]),terminal=np.array([10,11,349]))
    v,mask,new=coverage([r],[outcomes],[16],seen,tasks)
    assert v['draws']==16 and v['ended']==6 and v['displaced_only']==3 and v['pending_only']==7
    assert v['failed_paths']==3 and v['failed_roots']==2
    assert mask[[0,1,2,3,4]].tolist()==[1,3,3,2,3]
    assert np.flatnonzero(new).tolist()==[1]
    assert np.flatnonzero(failures([r],0,11,10)).tolist()==[1]
    assert not failures([r],12,349,10).any()
    assert np.flatnonzero(failures([r],349,350,10)).tolist()==[4]

    def tiny(slots,fail,cuts):
        slots=np.asarray(slots)
        idx=np.asarray(fail)
        h=dict(when=np.array([0,0,0,0,0,0,1,2,3,4,20,21]),slots=slots,where=idx,slot=slots[idx])
        dropped=np.isin(np.arange(12),cuts)
        late=(h['when']>10)&~dropped
        y=((~(late|dropped)).astype(int),dropped,late.astype(int))
        return [h,h],[y,y]

    a=tiny([0,1,2,3,4,5,6,7,0,1,2,3],[1,3,4,6,7],[])
    b=tiny([1,2,3,4,5,6,7,8,9,9,0,3],[1,2,4,6],[])
    c=tiny([1,2,3,4,5,6,7,8,9,9,0,3],[3,4,5,6,7],[1,2])
    cmp=compare([a,b,c],tasks,seen,360)
    for kind in ('full','common'):
        d=cmp[kind]
        assert d['union']['total']==7
        assert [d['cells'][k]['total'] for k in ('A','B','C','AB','AC','BC','ABC')]==[1]*7
        assert d['exclusive']['B']['matrix'][3][1]==1
        assert d['exclusive']['C']['matrix'][0][3]==1
    assert cmp['full']['arms']['C']['displaced_only']==4
    assert cmp['common']['arms']['C']['draws']==20
    bad=tiny([1,2,3,4,5,6,7,8,9,9,0,3],[1,2],[1])
    rejects(compare,[a,b,bad],tasks,seen,360)
    c[0][0]['slots'][5]=8
    rejects(compare,[a,b,c],tasks,seen,360)
    print('novelty, clock boundaries, reset identity, complete versus displaced, shared prefix and seven Venn cells passed')


if __name__=='__main__':
    test()
