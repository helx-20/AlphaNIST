"""Exercise the six-tenths summary on artificial outcome tables without using actual eval files."""
import json
import tempfile
import contextlib
import io
import hashlib
import numpy as np
from pathlib import Path
from pick_scaled_note import END,read,note
from pick_scaled_compare import analyze,ORDER


def test():
    rng=np.random.default_rng(170991)
    ids=np.broadcast_to(np.arange(4096)%1535,(5,5,4096)).copy()
    for i in range(5):
        for j in range(5):
            ids[i,j]%=1501+(i==0)
    assert sum(len(np.unique(w)) for b in ids for w in b)==37530
    arr=(rng.random((*ids.shape,12))<.006).astype('int8')*(1+rng.integers(0,2,(*ids.shape,12)))
    data=analyze(arr,ids,reps=5000)
    data.update(inputs={},success={})
    with tempfile.TemporaryDirectory() as td:
        root=Path(td)
        for a in END:
            r=dict(scale=.6,at=a*1000,totals={},codes={},comparisons={})
            for c in 'WRPA':
                k=c+str(a)
                j=ORDER.index((c,a))
                y=arr[...,j]
                x=arr[...,ORDER.index(('W',a))]
                d=(x==0).astype(int)-(y==0)
                counts=[(y==z).sum((0,2)).tolist() for z in range(3)]
                data['success'][k]=sum(counts[0])
                r['codes'][c]=k
                r['totals'][k]=dict(success=sum(counts[0]),by_task=counts[0],safety=counts[1],timeout=counts[2])
                r['comparisons']['W_'+c]=dict(clean=dict(net=int(d.sum()),increases=int((d>0).sum()),
                                                  decreases=int((d<0).sum()),by_task=d.sum((0,2)).tolist()))
            f=root/f'pickScaledPoint{a}.json'
            f.write_text(json.dumps(r))
            data['inputs'][f.name]=hashlib.sha256(f.read_bytes()).hexdigest()
        f=root/'pickScaledAll118.json'
        f.write_text(json.dumps(data))
        out=io.StringIO()
        with contextlib.redirect_stdout(out):
            note(root)
        assert out.getvalue().count('同轮配对')==1
        data['items']['W_A_88']['pp']+=.0001
        f.write_text(json.dumps(data))
        try: read(root)
        except AssertionError: pass
        else: raise AssertionError('bad number accepted')
    print('artificial 12-group result and altered entry checked')


if __name__=='__main__':
    test()
