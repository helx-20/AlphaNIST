"""All phase positions, earlier endings, adjacent and remote events at boundaries."""
import numpy as np
from retry_hit import locate,table,DETAIL


def run(t,n,events,k,success=False):
    z=np.zeros((n,32))
    for q,r,f in events:
        z[q-1,r-1]=f
    h,d=locate(t,z,success,False)
    assert h==k
    return t,h,d


def main():
    a=[]
    for n in [1,2,8,9,32,33,375]:
        for j in range(1,33):
            r=run(n,n,[(n,j,50.00001)],'end' if j==32 else 'interior',j!=32)
            x=dict(zip(DETAIL,r[-1]))
            assert x['at_any'] and x['at_end']==(j==32)
            assert x['end_within_5ms']==(j>28) and x['end_within_10ms']==(j>24)
            a.append(r)
        a.append(run(n,n,[(n,32,50)],'none',True))
    a.extend([run(14,12,[(11,4,51)],'cut',True),run(8,9,[(9,32,51)],'next_to'),
              run(4,18,[(3,2,51),(15,1,52)],'next_to'),run(1,3,[(3,31,53)],'elsewhere',True),
              run(8,9,[(9,32,51),(8,10,52)],'interior')])
    q=table(a)['all']
    assert q['anchors']==236 and q['passed_earlier']==q['passed_cut_peak']==1
    assert q['at_any']==225 and q['at_end']==7 and q['passed_at_any']==217
    print('OK',q['anchors'],q['partition'])


if __name__=='__main__':
    main()
