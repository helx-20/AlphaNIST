"""Ensure the scalar cancellation allowance never reaches a gradient field or a variance."""
from copy import deepcopy
from pathlib import Path
import json
import numpy as np
from piece_read import validate,C

def test():
    rows=[q for r in json.loads(Path(__file__).with_name('pieceTrace97.json').read_bytes())['cards'] for q in r['rows']]
    flips=[]
    bad=0
    for r in rows:
        for name,q in r['items'].items():
            d=int(name[-1])
            v,h,s,e,m,b=validate(q,d,r)
            if m[4]<0:
                flips.append((float(m[4]),-m[4]/(e[4]*C)))
                assert m[4]==q['squared_sum'][4]
            for field,i,x in [('squared_sum',4,-2*np.finfo(float).eps*e[4]*C),
                              ('squared_sum',0,-1.e-10),('squared_sum',3,-1.e-10),
                              ('uniform',4,-1.e-10),('shuffled',0,-1.e-10)]:
                z=deepcopy(q)
                z[field][i]=x
                try:validate(z,d,r)
                except AssertionError:bad+=1
                else:raise AssertionError((field,i,name))
    assert len(rows)==22 and len(flips)==14 and bad==880
    assert max(v for _,v in flips)<5.e-19
    print('22 pools, 176 configurations, 880 negative tests',min(flips))

if __name__=='__main__':test()
