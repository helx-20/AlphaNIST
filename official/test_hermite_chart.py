from pathlib import Path
import tempfile
from hermite_chart import scope,render,DATA,JOINT


def sample(p):
    def make(k,t):
        return dict(scales={m:{v:dict(value=p*x,lower=p*(x-.013),upper=p*(x+.013))
                              for (_,v),x in zip(k,t,strict=True)} for m in ('raw','adam')})
    return make(DATA,[.019,-.041,-.031]),make(JOINT,[-.009,-.033,.012,.003])


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as folder:
        for a in [.01,1.,19.]:
            x,y=sample(a)
            dst=Path(folder)/'view.png'
            render(dst,x,y)
            assert dst.stat().st_size>50000
    print('HERMITE_CHART_OK')
