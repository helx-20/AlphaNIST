import numpy as np
from hundred_shared import breakdown

trial=np.array([[1,1,1,0,7,4,6,6,5,1],[1,1,1,5,7,1,6,5,4,1]],int)
slots=np.array([0,0,1,1,2,3,4,4,5,6])
s=breakdown(trial[:,None,None,:],slots[None,None,:])['detail']
assert [s['first'][k] for k in ('trials','slots','singletons','all_failed_repeated','some_success','all_same_repeated')]==[4,3,1,1,1,1]
assert s['all']['trials']==9 and s['all']['slots']==7
assert s['contact_time_changed']['trials']==1 and s['later']['trials']==1
assert s['outside']['all_failed_repeated']==1 and s['outside']['all_same_repeated']==0
assert s['mixed']['trials']==1 and s['timeout']['singletons']==1
print('distinct repeated states, transfer between causes, singletons and successful siblings checked')
