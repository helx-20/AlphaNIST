import numpy as np
from renew_gate import audit
m=np.array([[0,5,0,0],[45,45,15,15],[35,19,12,9],[1,0,0,0],[7,18,5,5]])
s=audit(m,True)
assert s['pre_space_vetoes']==16 and s['vetoes']==7 and s['veto_active']==2
assert s['chosen']==29 and s['unrestricted']==36 and s['limited_by_space']==12
assert s['limited_by_age_or_history']==52 and s['empty']==2
m[:,2]=np.minimum(20,m[:,0])
m[:,3]=np.minimum(m[:,2],m[:,1]//2)
assert audit(m,False)['vetoes']==0
for i,j,k in [(2,2,19),(4,3,5),(1,0,4090),(0,1,-1)]:
    test=m.copy()
    test[i,j]=k
    try:
        audit(test,False)
    except AssertionError:
        continue
    raise AssertionError('inconsistent budget passed')
print('overlap between capacity losses and score vetoes accounted once')
