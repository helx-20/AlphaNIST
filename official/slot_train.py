"""Select a fixed slot law before evaluating any other sample."""
import sys,os,json
from pathlib import Path
import sklearn,numpy as np
from threadpoolctl import threadpool_limits
from slot_data import Data,sha
from slot_fit import fit

PIN='402c7f6a20c988c68421d2b59e6190c7a3f5f1a9dfb35909aa78d95a99873e49'


def run(work):
    d=Data(work,PIN)
    x=d.features()
    z=d.sample('fit')
    with threadpool_limits(limits=4,user_api='openmp'),threadpool_limits(limits=1,user_api='blas'):
        q,description=fit(x,d.q,z,d.base,True)
    name=work/'slotQ80.npy'
    temp=work/('slotQ80.tmp-'+str(os.getpid()))
    with temp.open('xb') as f:
        np.save(f,q,allow_pickle=False)
    try:
        if name.exists():
            assert sha(name)==sha(temp)
        else:
            os.link(temp,name)
    finally:
        temp.unlink()
    return dict(inputs=PIN,source=d.meta['inputs'],fit=d.gate['data']['fit']['sha'],
                slots=len(q),examples=len(z['slot']),law=description,file=sha(name),
                package=dict(sklearn=sklearn.__version__,numpy=np.__version__))


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),allow_nan=False,indent=1))
