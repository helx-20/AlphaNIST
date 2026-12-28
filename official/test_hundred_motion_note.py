"""Verify the three-digit endpoint follows the two-digit checkpoints in print and in comparisons."""
from pathlib import Path
import copy,contextlib,io
from hundred_motion_note import brief,read


def test():
    a=read(Path(__file__).resolve().parent,88)
    for t in (92,96,100):
        a['distance'][str(t)]=copy.deepcopy(a['distance']['88'])
        for m in ('M','P','MR'):
            a['models'][m+str(t)]=a['models'][m+'88']
    a['distance']=dict(sorted(a['distance'].items()))
    a['end']=100
    out=io.StringIO()
    with contextlib.redirect_stdout(out):
        brief(a)
    x=out.getvalue()
    assert '88、92、96、100 千轮' in x and x.index('| 96 | MR 与 M')<x.index('| 100 | MR 与 M')
    assert x.count('| MR 与 M |')==8 and x.count('49.8%')>=4
    print('Checked 88k archive, aggregate distances, link to evaluated policies and 3-digit order')


if __name__=='__main__':
    test()
