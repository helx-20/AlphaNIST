"""First-hit corruption, coincident terminations and complete triple enumeration."""
from itertools import product
import numpy as np
from failure_bits import binary,EndIndex,FIRST,FULL,END


def rejects(f):
    try:f()
    except AssertionError:return
    raise AssertionError('invalid outcome accepted')


def run():
    t=FIRST
    end=np.array([t*FULL+1,t*FULL+17,(t+1)*FULL+1,(t+349)*FULL+2,(END-1)*FULL+11],np.int32)
    reset=np.c_[np.r_[np.arange(FULL),end+FULL],np.zeros(FULL+len(end),np.int32)]
    bits=np.array([1,3,2,0,1],np.int8)
    a=EndIndex(end,bits,reset)
    assert a.overlap==1
    times=np.array([t,t,t+1,t,END-1])
    lanes=end%FULL
    spans=np.array([1,1,1,350,1])
    np.testing.assert_array_equal(a.at(times,lanes,spans),[0,1,1,2,0])
    rejects(lambda:a.at(times,lanes,spans+[1,0,0,0,0]))
    rejects(lambda:a.at(times,lanes,spans-[0,0,0,1,0]))
    rejects(lambda:a.at(times,lanes+100,spans))
    rejects(lambda:EndIndex(end,bits+1,reset))
    rejects(lambda:EndIndex(end,bits,reset[:-1]))
    rejects(lambda:EndIndex(end[::-1],bits,reset))
    from failure_bits import population,incidence
    from types import SimpleNamespace
    mini=SimpleNamespace(on_pool=np.ones(5,bool),window=np.array([1,0,1,1,0],bool),
                         start=times,lane=lanes,clocks=lambda mask:spans[mask],
                         weight=np.array([2.,.5,1.]),slot=np.array([1,0,0,2,1]))
    np.testing.assert_array_equal(population(a,mini),[[1,1,.5,.25],[1,1,2.,4.],[1,350,1.,1.]])
    rows=np.array(list(product(range(3),repeat=3)))
    np.testing.assert_array_equal(incidence(rows),[6.,6.])
    np.testing.assert_array_equal(incidence(np.array([[0,1,0]])),[.5,.25])
    np.testing.assert_array_equal(incidence(np.array([[2,1,0]])),[0.,.5])
    w=np.linspace(.17,1.99,len(rows))
    lengths=np.arange(1,rows.size+1).reshape(-1,3)
    x=binary(rows,lengths,w)
    np.testing.assert_allclose(x,sum(binary(r[None,:],k[None,:],w[i:i+1])
                                  for i,(r,k) in enumerate(zip(rows,lengths,strict=True))))
    np.testing.assert_allclose(binary(rows[:,[1,0,2]],lengths[:,[1,0,2]],w),x[[0,1,2,3,5,4,6]])
    np.testing.assert_array_equal(binary(rows[:0],lengths[:0],w[:0]),np.zeros(7))
    assert x[0]==lengths[:,:2].sum()/2 and x[2]==lengths[:,:2].sum()/4+lengths[:,2].sum()/2
    assert np.isclose(x[1]-x[3],(x[4]+x[5]-2*x[6])/8.)
    print('First of adjacent terminations, end-of-buffer reset, overlap and 27 triples verified')


if __name__=='__main__':
    run()
