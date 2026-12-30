"""Run both report paths on deterministic synthetic outcomes, with no evaluated checkpoints."""
import json,io
from contextlib import redirect_stdout
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from road_result import render,read
from road_figure import plot
from road_stats import analyze,SCALE,NATIVE


def test(root,mode):
    scale=mode=='scale'
    rng=np.random.default_rng(117)
    ages=SCALE if scale else NATIVE
    slots=rng.integers(0,31,(5,5,200))
    y=rng.choice(3,(*slots.shape,len(ages),3),p=[.84,.13,.03])
    d=analyze(y,slots,scale,100)
    d.update(slots=37530,trials=102400,draws=5000,inputs={})
    # Replace the synthetic counts with exact denominators and recompute the expected effects.
    from road_stats import contrast
    c=np.asarray(d['counts'])
    c[0]+=19480
    d['counts']=c.tolist()
    d['window']=c.reshape(3,5,5,-1,3).mean(3).tolist()
    p=contrast(c[0].sum(0)/1024,scale)
    for k,value in p.items():
        v=d['items'][k]
        value=float(value)
        v['se']=v['se']*1000/20480
        h=v['se']*d['critical']
        v.update(joint=[value-h,value+h],pp=value)
    for a in ages:
        from hashlib import sha256
        t=root/str(a)
        t.write_text(str(a))
        d['inputs'][str(a)]=sha256(t.read_bytes()).hexdigest()
    (root/('roadFull117'+mode+'.json')).write_text(json.dumps(d))
    out=io.StringIO()
    with redirect_stdout(out):
        render(root,mode)
    assert out.getvalue().count('## ')==4 and out.getvalue().count('--- |')==29
    _,data,w,t=read(root,mode)
    plot(data,w,t,root/'sample.png')
    assert (root/'sample.png').stat().st_size>1000


if __name__=='__main__':
    with TemporaryDirectory() as folder:
        for m in ('native','scale'):
            test(Path(folder),m)
    print('two synthetic reports and charts passed')
