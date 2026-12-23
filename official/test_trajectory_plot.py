"""Exercise the curve layouts on synthetic counts. No experimental summaries are written."""
from copy import deepcopy
from io import BytesIO
import numpy as np

from fixed_five import STAMP,SEEDS,TASKS
from long_paired import paired
from long_suite import ARMS
from start_series import timeline
from trajectory_plot import read,plot


def reject(fn):
    try:
        fn()
    except AssertionError:
        return
    raise AssertionError('invalid chart input accepted')


if __name__=='__main__':
    slots=np.broadcast_to(np.arange(4096)//3,(5,5,4096))
    def sample(k):
        y=np.zeros_like(slots)
        y[:,:,:k]=1
        y[:,:,k:k+15]=2
        time=np.where(y==2,375,np.where(slots>1100+k,120,70))
        return np.stack((y,time))
    for study in ('entropy','rolling','panel'):
        if study=='panel':
            keys=['base53','plain54','adaptive54','split54',
                  *[m+str(j) for j in (55,57,59) for m in ('plain','fresh','fixed','adaptive')]]
        else:
            keys=ARMS[study][1]
        panel={k:sample(i+20) for i,k in enumerate(keys)}
        m=timeline(panel,slots,100) if study=='panel' else paired(panel,slots,study,100)
        d=dict(manifest=STAMP,trials=102400,banks=SEEDS,tasks=TASKS,experiment=study,**m)
        stream=BytesIO()
        plot(study,d,stream)
        assert stream.getvalue().startswith(b'\x89PNG')
        t,curves,*_=read(study,d)
        assert all(pts[-1][0]==(54 if k=='weaklong' else 59) for k,_,pts in curves)
        assert (56 in t)==(study!='panel')
        reject(lambda:read(study,dict(d,trials=20480)))
        bad=deepcopy(d)
        for f in ('clean','timeout'):
            x=1 if f=='clean' else -1
            if study=='panel':
                bad['counts'][keys[-1]][f][0]+=x
            else:
                bad['counts'][keys[-1]][f]+=x
        reject(lambda:read(study,bad))
    print('TRAJECTORY_PLOT_OK')
