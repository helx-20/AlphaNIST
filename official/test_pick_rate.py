"""Verify diagonal-normal KL using torch, reject shifted logs, test floor edge cases."""
import torch,numpy as np
from pick_rate_note import measure,verify,at_floor,LOW
from pick_rate_read import logs,consecutive,INIT
from pathlib import Path
import sys


def fails(raw):
    try:
        logs(raw,'W',(84200,))
    except (AssertionError,ValueError,KeyError):return
    raise AssertionError('unvalidated log')


def main(root):
    d,u=verify(root)
    for key,v in d['series'].items():
        prev=d['start']
        for row in v['points']:
            for group in row['move']:
                z=measure(row,prev,d['start'],group)
                t=lambda a:torch.as_tensor(a,dtype=torch.float64)
                s=t(prev['std'])
                a=torch.distributions.Normal(torch.zeros_like(s),s)
                b=torch.distributions.Normal(t(row['move'][group]['rms_move']),t(row['std']))
                kd=torch.distributions.kl_divergence(a,b)
                np.testing.assert_allclose([kd.sum(),kd[3]/kd.sum()],[z['total'],z['share']],rtol=1.e-9)
            prev=row
    rng=np.random.default_rng(118161)
    for n in range(1,250):
        v=(np.where(rng.random(n)<.5,LOW,LOW*2)).tolist()
        a,b=at_floor(v),consecutive(v)
        assert a.keys()==b.keys()
        assert all(a[k]==b[k]for k in a if k!='mean')
        np.testing.assert_allclose(a['mean'],b['mean'])
    raw=(''.join(f'POOL_PARENT {s} {INIT} 84000 1680020 16515203072 5.0625003495952114e-05\n' for s in (80,81))+
         ''.join(f'POOL_UPDATE {s} {i} 0.006 {LOW}\n'for i in range(1,203) for s in (81,80))+
         'VERIFIED /synthetic/model_84200.pt 25600 25984\n').encode()
    assert logs(raw,'W',(84200,))[1]==[LOW]*200
    for k,z in [(b'0.006',b'0.005'),(b'80 1 ',b'80 2 '),(b'80 1 ',b'81 1 '),
                (b'25600',b'6400'),(b'1680020',b'1680021'),(b'84200',b'84400'),
                (str(LOW).encode(),str(LOW*2).encode()),(str(LOW).encode(),b'1e-6')]:
        assert k in raw
        fails(raw.replace(k,z,1))
    print('90 normal KL checks, 249 windows, 8 negative tests passed')


if __name__=='__main__':
    main(Path(sys.argv[1]))
