"""A split root and an independent revisit to the same initial slot."""
import numpy as np
from failure_mass import from_counts,from_cohort,combine

w=np.array([.25,.25,.5,1.,2.])
f=np.array([1.,0.,1.,1.,1.])
slot=np.array([2,2,7])
a=from_cohort(w*f,np.array([.75,1.,2.]),slot)
assert (a['events'],a['roots'],a['slots'])==(4,3,2)
assert a['mass']==3.75 and a['leaf_sq']==5.3125
assert a['root_sq']==5.5625 and a['slot_sq']==7.0625
b=from_counts([0,3,1],[2.,.25,2.])
c=from_cohort([.25,.25,.25,2.],[.25,.25,.25,2.],[1,1,1,2])
assert b==c
assert b['leaf_ess']==b['root_ess'] and b['slot_ess']<b['root_ess']
d=combine([a,a])
assert all(d[k]==2*a[k] for k in a)
assert from_counts([0,0],[2.,2.])['leaf_ess']==0
assert from_cohort([0.],[0.,0.],[0,0])['slot_ess']==0
print('PASS')
