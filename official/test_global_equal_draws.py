"""Equal exposure requires the actual slot sequence and the same random draws."""
import numpy as np
from global_equal_draws import bounds


def test():
    a=np.array
    base=dict(when=a([0,0,1,2,3]),birth=a([0,1,2]),terminal=a([20,350,351]),
              same_until=352,uniforms=a([.1,.2,.3,.4,.5]),slots=a([1,2,3,4,5]))
    alt=dict(base,when=a([0,1,2,3,4]),slots=a([1,2,3,9,8]),birth=a([0,1]),terminal=a([349,350]))
    assert bounds([base],[alt],352)==[3]
    assert bounds([base],[alt],351)==[2]
    for change in [dict(same_until=351),dict(slots=a([1,2,9,4,5])),
                   dict(uniforms=a([.1,.2,.31,.4,.5])),dict(terminal=a([349,352]))]:
        try:
            bounds([base],[dict(alt,**change)],352)
        except AssertionError:
            continue
        raise ValueError('invalid paired resets')


if __name__=='__main__':
    test()
    print('Common CDF, draw order, deadlines and tied births verified.')
