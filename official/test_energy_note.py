"""Synthetic end-to-end smoke, without simulator, for the coverage report."""
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from io import StringIO
from json import dumps
import numpy as np
from energy_note import get,render
from energy_stats import run


def main():
    rng=np.random.default_rng(11)
    x=rng.normal(size=(96,2,3,7))+.5
    a=x@x.swapaxes(-1,-2)
    b=x@x.sum(0).swapaxes(-1,-2)-a
    card=dict(coverage=[dict(count=16384*int(k==1),mass=[4*int(k==1),0,0,0,0],
                             failed=[6*int(k==1),0,0,0,0],energy=20.*int(k==1)) for k in range(5)],
              failed=6,selection=dict(groups=[dict(original=42,final=33,original_energy=5,
                                                   final_energy=5,replaced=0)]*4),
              entries={'time':[dict(relative_sweep=.002)]})
    data=dict(part='formal',methods=['time','balance','energy'],network=1,actor=1,
              rows=[dict(index=978000+i,cards=[card,card],self=a[i].tolist(),other=b[i].tolist(),
                          within=rng.random((2,3)).tolist(),shuffle=rng.random(3).tolist()) for i in range(96)])
    with TemporaryDirectory() as name:
        root=Path(name)
        raw=root/'energyGram97formal.json'
        raw.write_text(dumps(data))
        (root/'energyGram97pilot.json').write_text(dumps(
            dict(actor=1,network=1,rows=[dict(index=i) for i in (977000,977001)])))
        (root/'energyResults97.json').write_text(dumps(run(raw)))
        out=StringIO()
        with redirect_stdout(out):
            render(get(root))
        text=out.getvalue()
        assert '3,145,728' in text and '24 个' in text and 'RJ45' in text
        print('synthetic 96 pool receipt and 24 simultaneous intervals rendered')


if __name__=='__main__':
    main()
