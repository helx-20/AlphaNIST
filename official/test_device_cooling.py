"""Simulate thermal traces without accessing a GPU, sleeping or changing RNG state."""
import random
from unittest.mock import patch
import device_cooling as dc


def test():
    state=random.getstate()
    with patch.object(dc,'temperature',side_effect=[83,84,76,75]) as probe, patch.object(dc.time,'sleep') as wait:
        out=[dc.evaluation_pause(i) for i in range(64)]
        assert out[0]==83 and out[32]==75 and all(x is None for i,x in enumerate(out) if i%32)
        assert probe.call_count==4 and [a.args for a in wait.call_args_list]==[(5,),(5,)]
    with patch.object(dc,'temperature',side_effect=[83,87,88,76,75,73,86,84,73]) as probe, patch.object(dc.time,'sleep') as wait:
        out=[dc.evaluation_pause(i,True) for i in range(33)]
        assert out[::8]==[83,87,73,86,73] and all(x is None for i,x in enumerate(out) if i%8)
        assert probe.call_count==9 and [a.args for a in wait.call_args_list]==[(2,)]*4
    for margin,delay in [(False,5),(True,2)]:
        with patch.object(dc,'temperature',return_value=89),patch.object(dc.time,'sleep') as wait:
            try:
                dc.evaluation_pause(0,margin)
            except RuntimeError as e:
                assert '120 seconds' in str(e)
            else:
                raise AssertionError('hot device accepted')
            assert [a.args for a in wait.call_args_list]==[(delay,)]*(120//delay)
    with patch.object(dc,'temperature',side_effect=[81,75,73,86,87,73,85,80]) as probe, patch.object(dc.time,'sleep') as wait:
        out=[dc.replay_pause(t) for t in range(17)]
        assert out[::4]==[73,86,73,85,80] and all(x is None for i,x in enumerate(out) if i%4)
        assert probe.call_count==8 and [a.args for a in wait.call_args_list]==[(2,)]*3
    assert random.getstate()==state
    print('COOLING_OK')


if __name__=='__main__':
    test()
