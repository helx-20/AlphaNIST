"""Cost bounds for a tree with independent children and equal weight within siblings."""
import json,math,sys
from pathlib import Path
from split_bound import report as one_report


def chord(z,after_two=False):
    """1/k interpolated at integers. When retaining the first binary split, k must be even."""
    stride=2 if after_two else 1
    assert math.isfinite(z) and z>=stride
    lo=stride*math.floor(z/stride)
    hi=lo+stride
    return (hi-z)/(stride*lo)+(z-lo)/(stride*hi)


def ratio_floor(d,q,L,cap=None):
    assert d>=0 and 0<=q<=1 and L>=0 and (cap is None or isinstance(cap,int) and cap>=1)
    if not q:
        return 1+d
    z=1+L*d/q
    if cap is not None:
        z=min(cap,z)
    return (1+d)*(1-q+q*chord(z))


def extra_floor(d,c,r,L,after_two=True):
    assert 0<=c<=1 and d>=c and 0<=r<=1 and L>=0
    if r==0:
        return 1+d
    return (1+d)*(1-r+r*chord(2+L*(d-c)/r,after_two))


def threshold(c,r,k=4):
    assert 0<=c<=1 and 0<r<=1 and k>=3
    return 2*(k*(1-r)+r)/(1+c)


def needed_multiplier(q,s,binary=False):
    """Infimum of regional remaining variance/cost ceilings compatible with a saving >s.

    The set is empty at q<=s. At q=1 the infimum is approached as k tends to infinity.
    """
    assert 0<=q<=1 and 0<s<1
    if q<=s:
        return math.inf,None
    if q==1:
        return 1/(1-s),None
    z=(q+math.sqrt(q*s*(1-s)/(1-q)))/(q-s)
    m=math.floor(z)
    if binary:
        lo=1<<(m.bit_length()-1)
        candidates=(lo,lo*2)
    else:
        candidates=(m,m+1)
    viable=[k for k in candidates if (q-s)*k>q]
    return min(((k-1)*q*((1-q)*k+q)/((q-s)*k-q),k) for k in viable)


def summary(root):
    records=one_report(root/'fv94formal.json')
    assert records==json.loads((root/'splitBound102.json').read_bytes())
    result={}
    for name,x in records['raw'].items():
        cases={}
        for side,y in x.items():
            c,r=y['cost'],y['share']
            assert 0<c<1 and 0<r<1
            cases[side]=dict(c=c,r=r,first_mean=r/c,any_cost_cap=r,first_required_cap=(1+c)*r-c,
                             first_can_grow=threshold(c,r,3),first_stays_two=threshold(c,r,4),
                             half_same_cost_needs=2+1/c)
        result[name]=cases
    return dict(original=records['source'],methods=result)


if __name__=='__main__':
    print(json.dumps(summary(Path(sys.argv[1])),indent=2,sort_keys=True,allow_nan=False))
