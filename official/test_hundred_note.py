"""Synthetic terminal scores exercise all captions without creating any experiment records."""
import contextlib,io,sys
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from hundred_note import ORDER,CODES,AGES,END,main,WINDOWS,N
from hundred_stats import analyze,contrast
from hundred_plot import chart
import hundred_scaled_note as scaled


def test(output=None):
    key=np.random.default_rng(110344)
    y=np.zeros((5,5,4096,len(ORDER)),np.int8)
    slots=np.broadcast_to(np.arange(4096)%1500,y.shape[:-1])
    for j,(m,a) in enumerate(ORDER):
        failed=round((N*.010+key.normal()*65)-(.12*(a-84)*120 if m=='MR' else 0))
        ix=key.choice(N,size=failed,replace=False)
        y.reshape(N,-1)[ix,j]=1
        y.reshape(N,-1)[ix[:60],j]=2
    d=analyze(y,slots,100)
    counts=np.asarray(d['counts'])
    t={k:counts[:,:,i] for i,k in enumerate(ORDER)}
    av={(m,w):np.mean([t[m,a] for a in ages],0) for w,ages in WINDOWS.items() for m in CODES}
    records={a:{m:[dict(vs_plain_before={'first_change':None},vs_plain_after={'first_change':None},
                           first_action_matches_pilot=True)]*2 for m in CODES} for a in END}
    with contextlib.redirect_stdout(io.StringIO()) as capture:
        main(d,t,av,contrast(counts),records)
    s=capture.getvalue()
    assert s.count('](hundredPoint')==13 and s.count('](hundredStream')==12
    assert s.count('![上传')==0 and 'NaN' not in s and '末窗减第二窗' in s
    assert s.count('](hundred103.png)')==1 and '第 97–100 千轮' in s
    assert '\\n' not in s
    for x in d['items'].values():
        assert f"{x['pp']:+.3f}" in s
    with TemporaryDirectory() as folder:
        f=output or Path(folder)/'mock.png'
        chart(f,d,t,av,testing=True)
        assert f.stat().st_size>20000
    for mode in ('positive','unresolved','negative'):
        for z in d['status'].values():
            z.update(advantage=mode=='positive',advantage_grew=False)
        with contextlib.redirect_stdout(io.StringIO()) as c:
            main(d,t,av,contrast(counts),records)
        assert ('末窗优势成立' in c.getvalue())==(mode=='positive')
    seq=[('start',84)]+[(m,a) for a in (88,92,100) for m in CODES]
    x=np.stack([t[k] for k in seq],-1)
    pieces=scaled.effects(x)
    scores={k:dict(success=v[0].sum(),safety=v[1],timeout=v[2]) for k,v in zip(scaled.ALL,map(t.get,seq),strict=True)}
    vals={k:dict(pp=v[0].sum()/1024,joint=None) for k,v in pieces.items()}
    with contextlib.redirect_stdout(io.StringIO()) as c:
        scaled.main(dict(items=vals),scores,pieces)
    assert c.getvalue().count('（区间未定）')==12
    print('synthetic charts, 13 checkpoints, three windows, 18 native and 12 scaled comparisons passed')


if __name__=='__main__':
    test(Path(sys.argv[1]) if len(sys.argv)>1 else None)
