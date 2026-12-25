"""Recreate 72k distributions from pinned experiment inputs, using the 72k training overlay."""
from pathlib import Path
import io,os,sys
import torch
import numpy as np
from proposal_draw import eligible,evidence,locked,stamp,sha,OLD,NEW,FIRST
from cut_draw import probabilities,GATE,SLOT
from target_training import fingerprint

FIXED={'ten':NEW,'slot':SLOT}
START='77f3550d887db248dedce4ec35a218d6d08a689a157bdc20d12f283483628531'


def valid(x,expected):
    assert x.shape==(262144,) and x.dtype==np.float64 and np.isfinite(x).all()
    assert stamp(x)==expected and x.min()>=.5/len(x) and abs(x.sum()-1)<2.e-11
    return x


def read(work,name):
    x=np.load(work/f'fixed72-{name}.npy',allow_pickle=False)
    return valid(x,FIXED[name])


def save(work,name,x):
    f=work/f'fixed72-{name}.npy'
    valid(x,FIXED[name])
    buf=io.BytesIO()
    np.save(buf,x,allow_pickle=False)
    tmp=f.with_suffix(f'.tmp-{os.getpid()}')
    try:
        with tmp.open('xb') as stream:
            stream.write(buf.getvalue())
        if not f.exists():
            os.link(tmp,f)
        assert f.read_bytes()==buf.getvalue()
        np.testing.assert_array_equal(read(work,name),x)
    finally:
        tmp.unlink(missing_ok=True)
    return sha(f.read_bytes())


def export(root,work):
    from stream_read import inputs,check,BANK,parent_risk,REFERENCE,score_table
    _,_,law,_=inputs(root,work)
    p,q=score_table(check(root,BANK)['cells'],parent_risk(root,'growplain',REFERENCE)['scores'])
    assert fingerprint([p,q])==START
    np.testing.assert_array_equal(law[1],(p/q).float().numpy())
    first=evidence(work/'moment76review.json',FIRST)
    both=evidence(work/'moment76both.json',GATE)
    assert first['table']==START
    ten=locked(valid(q.numpy(),OLD),eligible(first,both))
    slot=probabilities(work,ten)
    return {k:save(work,k,v) for k,v in [('ten',ten),('slot',slot)]}


if __name__=='__main__':
    torch.set_num_threads(2)
    print(export(*map(Path,sys.argv[1:])))
