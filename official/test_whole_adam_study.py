import numpy as np
from whole_adam_study import inference,describe,TRANSFORMS,ARMS
from test_whole_stats import matrix
from whole_stats import analyze


def check():
    rng=np.random.default_rng(76241)
    y=rng.normal(size=(2,4,7,29))
    g={m:matrix(y) for m in ARMS}
    raw={m:matrix(y[:,:3]) for m in ARMS}
    prior=analyze(g,raw,301)
    diag=inference({t:g for t in TRANSFORMS},301)
    assert diag['family']==135
    np.testing.assert_allclose(prior['multiplier'],diag['multiplier'])
    for t in TRANSFORMS:
        for m in ARMS:
            assert prior['arms'][m]['pairs']==diag['transforms'][t][m]
    assert describe([.5,1.-1.e-6,1.,1.01])['count']==2
    print('Repeated channels recover all 45 intervals, clipping at the full-norm boundary checked')


if __name__=='__main__':
    check()
