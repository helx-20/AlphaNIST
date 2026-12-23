"""An error in a single direction must not be diluted in the global mean."""
import copy
from pool_check import review


def run():
    def zero():
        return dict(n=64,mean=0.,median=0.,max=0.)
    r=dict(termination_mismatch={'success':0},copy_error=zero(),per_pair=64,
           results=[dict(source=i,destination=j,pairs=64,live=64,reward=zero(),
                         observation=dict(policy=zero(),perception=zero())) for i in range(5) for j in range(5)])
    assert len(review(r))==9
    for key in ('policy','perception','reward'):
        changed=copy.deepcopy(r)
        pair=changed['results'][3]
        s=pair[key] if key=='reward' else pair['observation'][key]
        s.update(mean=.003,max=.003,median=.003)
        try:
            review(changed)
        except AssertionError:
            continue
        raise AssertionError('direction 0 -> 3 escaped')
    print('OK isolated direction for both observation groups and reward')


if __name__=='__main__':
    run()
