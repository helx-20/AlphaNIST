import numpy as np
from trigger_clock import phase_counts


def test():
    rng=np.random.default_rng(23)
    lengths=rng.integers(1,376,size=190)
    events=rng.choice([0,1,2],size=lengths.sum(),p=[.7,.1,.2])
    for period in (32,8,1):
        counts=phase_counts(lengths,events==1,events==2,period)
        frames=np.split(events,np.cumsum(lengths)[:-1])
        for i,trace in enumerate(frames):
            expected=dict.fromkeys(counts,0)
            for offset in range(period):
                times=[a for a in range(1,len(trace)) if (a+offset)%period==0]
                first=next((a for a in times if trace[a]!=0),None)
                selected=first is not None and trace[first]==1
                expected['selected']+=int(selected)
                expected['removed']+=int(first is not None and trace[first]==2)
                if selected:
                    expected['steps']+=len(trace)-first
                for k in (5,10,20):
                    near=[a for a in times if len(trace)-a<=k]
                    expected[f'eligible{k}']+=int(bool(near))
                    expected[f'high{k}']+=int(any(trace[a]==1 for a in near))
                    expected[f'first{k}']+=int(selected and first in near)
            assert all(expected[key]==value[i] for key,value in counts.items())


if __name__=='__main__':
    test()
    print('PASS')
