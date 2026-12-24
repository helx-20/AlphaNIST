"""Check all columns against independent counts, including half cases and changed task order."""
from copy import deepcopy
import numpy as np
from explore_effect import analyze,METHODS
from explore_note import rebuild,render,STEPS
from test_explore_condition import reject


def test():
    rng=np.random.default_rng(823)
    slots=np.tile(np.arange(4096)//8,(5,5,1))
    z=rng.choice(3,size=(3,2,3,5,5,4096),p=(.982,.015,.003))
    data=analyze(z,slots,100)
    tasks=np.stack([(z==i).sum((3,5)) for i in range(3)],3)
    banks=np.stack([(z==i).sum((4,5)) for i in range(3)],3)
    rebuild(data,tasks,banks)
    reject(rebuild,data,tasks[...,::-1],banks)
    bad=deepcopy(data)
    bad['stats']['flowplain_mean_both']['safety']['net']+=1
    reject(rebuild,bad,tasks,banks)
    bad=deepcopy(data)
    bad['stats']['flatplain_last_142']['ci']['macro']['pp']+=.001
    reject(rebuild,bad,tasks,banks)
    reject(rebuild,dict(data,exploratory=False),tasks,banks)
    family={k:dict(steps=STEPS,failed=1877,safety=1800,timeout=77) for k in METHODS}
    text=render(data,[family,family])
    assert text.count('两组等权')==8 and text.count('RJ45')==2 and '复核结论不变' in text
    print('history summary, all paired signs, treatment labels and per-task totals checked')


if __name__=='__main__':
    test()
