"""Edge cases: unseen repeats, complete agreement, failures of different kinds and timing."""
import numpy as np
from apex_persist import profile,TASKS

s=np.tile(np.array([0,0,1,2,2,3,3,3]),(5,5,1))
y=np.zeros((*s.shape,4),int)
t=np.full_like(y,75)
assert not profile(y,s,t)['totals']
y[0,0,:6]=1
y[0,0,2]=4
y[0,0,3]=[1,2,3,4]
y[0,0,4]=[1,2,3,0]
t[0,0,:3]=1
t[0,0,3:5]=[1,23,55,55]
t[0,0,5]=[1,1,1,2]
q=profile(y,s,t)
p=q['totals']
assert q['tasks'][TASKS[0]]==p
assert q['visits_and_failures']==[[1,1,1],[2,1,1],[2,2,1],[3,1,1]]
assert (p['slots'],p['single'],p['always'],p['sometimes'],p['observed'],p['common'])==(4,1,1,2,8,5)
assert (p['first'],p['first_force'],p['by_five'],p['same_force_time'])==(3,2,4,2)
assert p['first_force_only']==1 and p['first_other_only']==1
print('full agreement, partial recovery, first actions, mixed outcomes ok')
