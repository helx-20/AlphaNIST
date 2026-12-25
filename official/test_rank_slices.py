"""Reported rank groups must match the original staggered resets, including ties."""
import numpy as np
import torch
from rank_slices import ranks,unit_rows,breakdown,NAMES
from stream_evidence import inspect
from refit_check import Replay
from refit_stats import aggregate
from test_stream_evidence import mock


def check():
    lane=np.array([2,7,9,15,18])
    x=np.array([9.,11.,-1.,9.,12.])
    m=x>0
    assert ranks(lane,x,m).tolist()==[4,1,0,3]
    m[2]=True
    try:
        ranks(lane,x,m)
    except AssertionError:
        pass
    else:
        raise AssertionError('ranked a nonpositive score')
    for span in (48,144):
        r,f,j=mock(8,True,span=span)
        records=inspect(r,f,j,8,None,False,Replay())
        bands=unit_rows(f,r)
        totals=breakdown(bands,aggregate([records]))
        for name in NAMES:
            for item in totals[name]:
                if item['n']:
                    for k in (0,1):
                        assert (item['change'][k]<0)==(item['per_step'][k]>item['threshold'][k])
        f['panels'][-1]['offset']+=1
        try:
            unit_rows(f,r)
        except AssertionError:
            pass
        else:
            raise AssertionError('bad record offset')


if __name__=='__main__':
    torch.set_num_threads(2)
    check()
    print('Winner ranks, ties, gate, terminal costs, signed marginal tests and totals OK')
