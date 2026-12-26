"""Rebuild the diagnostic from the public batch sums. Requires NumPy only."""
import hashlib
import json
from pathlib import Path
import numpy as np

PIN="9b0be84510238b2819f80e1fcbdb02dce365f5b79db06954840be0d7ededeec7"
NAMES=("success","failure","total")


def read(path, expected):
    data=path.read_bytes()
    if hashlib.sha256(data).hexdigest()!=expected:
        raise ValueError(path.name)
    return json.loads(data)


def check(root):
    r=read(root/"nadeDirection82.json",PIN)
    assert tuple(r["order"])==NAMES and r["initials"]==384
    assert (r["seeds"],r["reps"])==(8210001,10000)
    info={}
    for table,start in (("ten",27100),("slot",28100)):
        mirror,pin=r["pins"][table]
        x=read(root/f"failure{table}81formal.json",pin)
        row=r["ledger"][table]
        assert x["policy"]==r["policy"] and x["mirror"]==mirror
        assert x["table"]==table and x["mode"]=="formal"
        assert x["labels"]==["success","safety","timeout"]
        assert [q["index"] for q in x["rows"]]==list(range(start,start+96))
        counts=np.array([q["counts"] for q in x["rows"]],float)
        base=counts[:,:,x["fields"].index("n")]
        assert (base>=0).all() and (base==np.floor(base)).all()
        n=base.sum(1).astype(np.int64)
        old=x["cross"]
        assert old["order"][0]=="raw" and old["variants"][0]=="original"
        assert n.sum()==row["roots"]==old["roots"] and (n>0).all()
        denom=n.sum()**2-n@n
        assert denom==old["denominator"]>0
        gram=np.array(row["gram"])
        diag=np.array(row["diagonal"])
        for a,k in ((gram,"full"),(diag,"diagonal")):
            np.testing.assert_allclose(a,old[k][0][0],rtol=1.e-10,atol=1.e-6)
        pair=(gram-diag)/denom
        np.testing.assert_allclose(pair,old["mean"][0][0],rtol=1.e-10,atol=1.e-11)
        info[table]=dict(n=n.sum(),events=base.sum(0).astype(np.int64),
                         success=pair[0,0],failure=pair[1:,1:].sum(),total=pair.sum())
    # Reconstruct each additive sum, bootstrap the same blocks in all three columns.
    np.testing.assert_array_equal(n,row["sizes"])
    y=np.asarray(row["by_batch"],float)
    assert y.shape==(96,3) and np.isfinite(y).all()
    np.testing.assert_allclose(y[:,0]+y[:,1],y[:,2],rtol=1.e-10,atol=1.e-10)
    point=np.add.reduce(y)/sum(n)
    draw=np.random.default_rng(8210001).choice(96,size=(10000,96))
    freq=np.array([np.bincount(ids,minlength=96) for ids in draw])
    draws=(freq@y)/(freq@n)[:,None]
    se=draws.std(0,ddof=1)
    crit=np.percentile(np.max(np.abs((draws-point)/se),axis=1),95.)
    np.testing.assert_allclose(crit,r["critical"],atol=1.e-10,rtol=0)
    for j,key in enumerate(NAMES):
        stored=r["items"][key]
        expected=[point[j],se[j],point[j]-crit*se[j],point[j]+crit*se[j]]
        np.testing.assert_allclose(expected,[stored["value"],stored["se"],*stored["joint"]],
                                   atol=1.e-10,rtol=0)
    return info,r


if __name__=="__main__":
    info,r=check(Path(__file__).resolve().parent)
    for key,x in info.items():
        print(key,x["n"],x["events"],*(round(x[y],5) for y in NAMES))
    print("critical",r["critical"])
    for key,v in r["items"].items():
        print(key,v["value"],v["se"],v["joint"])
