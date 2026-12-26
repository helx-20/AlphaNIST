import numpy as np
from action_match_shift import panel
n=8
x=dict(state=np.zeros((n,9,3,7)),actions=np.zeros((n,8,3,2)),alive=np.ones((n,9),bool))
x['state'][4:,0,0,1]=1.
x['state'][[0,4,5],1,0,2]=.01
x['alive'][[1,6],1:]=False
x['state'][[1,6],1:,0]=1.e3
x['alive'][2,6:]=False
x['state'][2,1,0,6]=2.
x['state'][7,1,0,6]=.1
x['state'][3,5,0,0]=.04
v=panel(x,np.ones(n,bool),0)
assert v['initial_by_next']==[[2,1,1],[1,2,1]]
assert v['first_nonzero']==[4,1,0,0,0,1,0,0,0,2]
assert v['remaining']==5
assert v['fixed']['cloud'][1][4]==.1
assert v['given_start'][0]['cloud'][4]==2.
assert panel(x,np.ones(n,bool),1)['first_nonzero'][-1]==8
assert panel(x,np.zeros(n,bool),0)['n']==0
print('first mismatch, first end, common survivor and empty subgroup checks ok')
