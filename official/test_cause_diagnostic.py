import json
import numpy as np
from cause_diagnostic import top,snapshot,phase_change,MESH,timing,episode_auc

tasks=np.arange(5).repeat(10)
values=np.tile([1.,2.,3.,4.,5.,6.,7.,8.,9.,9.],5)
unsafe=np.arange(50)%10==9
failed=unsafe|(np.arange(50)%10==8)
report=top(tasks,values,unsafe,failed)
assert report['selected']==5 and report['safety']['captured']==2.5
assert report['safety']['recall']==report['safety']['precision']==.5
assert report['timeout']['captured']==2.5 and report['any']['precision']==1
mesh=np.array(MESH)[tasks]
length=np.full(50,7)
s=np.stack([values,np.arange(50)%10]).repeat(7,axis=1)
s=s+np.tile(np.arange(7),50)*.001
d=dict(age=np.tile(np.arange(7),50),length=length,task=mesh,mesh=mesh.repeat(7),
       prob=s,slot=np.arange(50),safety=unsafe,fail=failed)
out=snapshot(d,0,200)
assert out['safety']['safety_auc']==1 and out['safety']['safety']['precision']==1
assert np.isclose(out['macro_precision']['change_pp'],50)
assert out==snapshot(d,6,200)
clocks=timing(d,d)
assert clocks['safety'][32]['safety_last5_counts']==dict(eligible5=25,high5=25,first5=25)
assert clocks['safety'][1]['safety_last5_counts']==dict(eligible5=5,high5=5,first5=0)
assert clocks['safety'][1]['safety']['recall']==1
a={k:np.array([0,0,0]) for k in ('high5','high10','high20','first5','selected')}
b={k:np.array([1,1,0]) for k in a}
diff=phase_change(np.array([9,9,7]),a,b,2)
assert np.isclose(diff['high5']['pp'],100/3)
assert diff['high5']['interval_pp']==[0,50]
alt=snapshot(d,0,200,('all_steps','equal_steps'))
assert alt['all_steps']==out['binary'] and alt['equal_steps']==out['safety']
lengths=np.array([1,3,2])
safety=np.array([True,True,False])
# A positive episode wins both comparisons. The other ties both comparisons.
assert np.isclose(episode_auc(lengths,safety,np.array([1.,.5,.5,.5,.5,.5])),.75)
assert np.isclose(episode_auc(lengths,safety,np.ones(6)),.5)
json.dumps([out,clocks],allow_nan=False)
print('PASS')
