"""Secondary component contrasts must never feed the admission rule."""
import numpy as np

from blend_study import SLATE,CONFIG,SEEDS,BANKS,differences,nominate
from blend_starts import bound,BLENDS
from search_trial import Trial


if __name__=='__main__':
    assert CONFIG==BLENDS and SEEDS==[94,96] and BANKS==list(range(2457000,2457400,100))
    np.testing.assert_allclose([bound(m) for m in SLATE],[16/9,8/3,8/3,4])
    slots=np.arange(5*4096).reshape(5,4096)%122
    zero=np.zeros_like(slots,dtype=np.uint8)
    refs={'thin':zero.copy(),'history':zero.copy()}
    refs['history'][:,10:13]=1
    refs['thin'][:,98:109]=1
    arms={}
    for k,m in enumerate(SLATE):
        for s in [66,966,*SEEDS]:
            t=Trial(m,s,128 if s==966 else 1000)
            assert t.arm=='tree' and t.entropy==0
        a=arms[m]=zero.copy()
        a[:,10:16+k]=1
    out=differences(arms,refs,slots,reps=100)
    for k,m in enumerate(SLATE):
        assert out[m+'_minus_thin']['net']==5*(6+k-11)
        assert out[m+'_minus_history']['net']==5*(3+k)
        assert out[m+'_minus_thin']['lost']==55 and out[m+'_minus_history']['lost']==0
    counts={m:int(a.sum()) for m,a in arms.items()}
    assert nominate(dict(counts,ordinary=45))[1] is None
    assert nominate(dict(counts,ordinary=44))[1]=='widehigh'
    assert nominate(dict.fromkeys(SLATE,45)|{'ordinary':44})[1]=='blendlow'
    print('BLEND_STUDY_OK')
