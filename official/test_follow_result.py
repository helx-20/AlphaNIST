"""Ensure escapes, replacement failures, true wins and repeated wins do not collapse."""
import numpy as np
from follow_check import read,comparison,FIXED,outcome


def check():
    ids=[*FIXED,*range(101,119)]
    scale=[]
    scan=[]
    for p in range(2):
        for k in range(5):
            n=np.full(960,100)
            c=np.zeros(960,dtype=int)
            n[:96]=1
            c[:96]=1
            if k==1:
                c[0]=0
                n[1]=2
                c[2]=2
                c[96]=1
            scale.append(dict(tag='scale',j=p,k=k,code=c,n=n))
        for k in range(4):
            n=np.ones(512,int)
            c=np.ones(512,int)
            if k==1:
                n[:3]=2
                c[:2]=0
                c[3]=3
                c[4]=int(not p)
            clear=(n>1)|(c==0)
            scan.append(dict(tag='scan',j=p,k=k,code=c,n=n,first_clear=clear))
    a=read(ids,scale+scan,dict(phase='formal'))
    q=a['groups']['always']['1']
    assert q['first_saved']==q['gained']==2 and q['first_other']==4
    assert q['counts'][5]==q['counts'][2]==2
    assert a['groups']['varied']['1']['lost']==2
    assert a['groups']['always']['4']['flags_changed']==0
    x=a['grid']['S015']
    assert x['success']==[1021,1,2] and x['both_success']==[256,257]
    assert x['first_clear']==[1020,1,3] and x['after_clear']==[5,0,0,0,0,2]
    assert a['grid']['S081']['success']==[1024,0,0]
    print('PASS six outcomes, transitions, late replacements, once/twice, lane pairs')


if __name__=='__main__':
    check()
