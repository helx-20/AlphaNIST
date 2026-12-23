"""Conservation and horizon boundaries when two failures descend from the same reset."""
import numpy as np
from global_cohorts import complete, period


def test():
    row=dict(when=np.array([0,1,2,350,351,352,355]),slots=np.array([0,1,0,2,3,4,4]),
             where=np.array([0,1,1,2,3,4,5]),slot=np.array([0,1,1,0,2,3,4]),
             safety=np.array([0,1,1,1,1,0,1]),weight=np.array([1.,.5,.5,1.,1.,1.,1.]),
             normalized=np.array([1.,.5,.5,1.,1.,1.,1.]),birth=np.array([0,1,1,2,350,351,352]),
             terminal=np.array([349,310,350,351,670,700,701]))
    tasks=np.arange(5)
    result=period([row,row],tasks,0,702)
    assert (result['paths'],result['roots'],result['slots'],result['extra'])==(14,12,5,2)
    assert result['loss_root_ess']==result['root_ess']==12 and result['path_ess']>12
    assert period([row,row],tasks,0,350)['roots']+period([row,row],tasks,350,702)['roots']==14
    early=complete([row,row],tasks,0,350)
    assert early['starts']==2 and early['paths']==2 and early['safety']==0
    late=complete([row,row],tasks,351,702)
    assert late['starts']==4 and late['paths']==4 and late['safety']==2


if __name__=='__main__':
    test()
    print('full and uncensored failure cohorts passed')
