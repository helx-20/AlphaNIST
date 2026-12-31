"""Validate two rank streams; compute local threshold checks without simulating a new optimizer."""
import hashlib,json,math,struct,sys
from pathlib import Path

START={'wpick':9.999999747378752e-06,'mixed':5.0625003495952114e-05}
ACTOR={'wpick':'b7367437dfd925313103395ae05e2ac5f751832419d909eb4be1933c98e7361e',
       'mixed':'f0233f71fc062a6dde457c6ace0afc3436946d6648789cb31405f1ffb3b06fe9'}


def f32(x):
    return struct.unpack('f',struct.pack('f',x))[0]


def bump(lr,k):
    if k>f32(.02):
        return f32(max(1e-5,lr/1.5))
    if 0<k<f32(.005):
        return f32(min(.01,lr*1.5))
    return lr


def check(x):
    assert x['n']==32768 and 0<x['weight']<=4
    for k in ('dim','motion','old','new'):
        assert len(x[k])==8 and all(math.isfinite(v) for v in x[k])
    assert math.isfinite(x['value']) and math.isfinite(x['pooled'])
    assert x['value']>=-1e-7 and x['pooled']>=-1e-7
    assert math.isclose(sum(x['dim']),x['value'],abs_tol=1e-7,rel_tol=2.e-6)
    for d,m,a,b in zip(x['dim'],x['motion'],x['old'],x['new'],strict=True):
        assert a>0 and b>0 and m>=0 and d>=-1e-7
        ratio=(a/b)**2
        z=.5*(m/b**2+(ratio-1-math.log(ratio))*x['weight'])
        assert math.isclose(d,z,abs_tol=2e-7,rel_tol=5e-6)


def merge(pairs,initial):
    prev=initial
    assert len(pairs)==720
    out=[]
    for j,records in enumerate(pairs):
        a,b=records
        for i,x in enumerate((a,b)):
            assert (x['rank'],x['iter'],x['sub'])==(i,j//20+1,j%20+1)
            check(x)
            assert x['lr0']==prev and x['lr1']==bump(prev,x['pooled'])
        assert f32((a['value']+b['value'])*.5)==a['pooled']==b['pooled']
        assert a['old']==b['old'] and a['new']==b['new']
        if j%20:
            assert a['old']==out[-1]['old']
        mean=lambda k:[(v+w)*.5 for v,w in zip(a[k],b[k],strict=True)]
        rec=dict(iter=j//20+1,sub=j%20+1,lr0=prev,lr1=a['lr1'],k=a['pooled'],dim=mean('dim'),
                 old=a['old'],new=a['new'],motion=mean('motion'),weight=.5*(a['weight']+b['weight']))
        rec.update(down=rec['k']>f32(.02),at_floor=prev==f32(1.e-5))
        out.append(rec)
        prev=a['lr1']
    return out


def summary(rows):
    assert len(rows)==720
    hi=[x for x in rows if x['down']]
    no=[]
    for j in range(8):
        # Drop only the jth non-negative summand from the same weighted batch.
        other=[sum(d for i,d in enumerate(x['dim']) if i!=j) for x in hi]
        no.append(dict(stop=sum(v<=.02 for v in other),
                       close=sum(abs(v-.02)<=1.e-6 for v in other),
                       mean=sum(x['dim'][j] for x in hi)/max(1,len(hi)),
                       alone=sum(x['dim'][j]>.02 for x in hi)))
    tot=sum(x['k'] for x in hi)
    return dict(down=len(hi),actual_down=sum(x['lr1']<x['lr0'] for x in hi),
                already=sum(x['at_floor'] for x in hi),rise=sum(x['lr1']>x['lr0'] for x in rows),
                floors=sum(x['lr1']==f32(1.e-5) for x in rows),
                ends=sum(x['lr1']==f32(1.e-5) for x in rows[19::20]),remove=no,
                fourth=sum(x['dim'][3] for x in hi)/tot if tot else None,
                last7=sum(sum(v for j,v in enumerate(x['dim']) if j!=3) for x in hi)/max(1,len(hi)),
                iterations_with_drop=sum(any(x['down'] for x in rows[t:t+20]) for t in range(0,720,20)),
                near=sum(abs(x['k']-.02)<=1.e-6 for x in hi))


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def run(root,arm,pin):
    assert arm in START
    stem='Kl'+arm+'GrowplainS82U36'
    folder=root/'target20/search'/stem
    files=[folder/('kl-part-%d.jsonl'%j) for j in range(2)]
    parts=[[json.loads(x) for x in p.read_text().splitlines()] for p in files]
    rows=merge(list(zip(*parts,strict=True)),START[arm])
    log=Path(stem+'.log')
    lines=log.read_text().splitlines()
    txt=Path(stem+'.out').read_text().splitlines()
    assert txt[-1]=='DONE' and txt.count('DONE')==1 and all(not z.startswith('STOP') for z in txt)
    assert sum(z.startswith('PACKET_STREAM_OK ') for z in lines)==2
    assert not any(z.startswith(('SOLVER_FAULT','RuntimeError','Traceback','PACKET_STREAM_MISMATCH')) for z in lines)
    assert any(z.startswith('VERIFIED ') and 'model_86036.pt 4608 ' in z for z in lines)
    parents=[z.split() for z in lines if z.startswith("POOL_PARENT ")]
    assert len(parents)==2 and sorted(int(r[1]) for r in parents)==[82,83]
    for _,_,h,a,n,_,lr in parents:
        assert h==ACTOR[arm] and (int(a),int(n),float(lr))==(86000,1720020,START[arm])
    checks=[z.split() for z in lines if z.startswith('POOL_UPDATE ')]
    assert len(checks)==72
    for s in (82,83):
        trace=[(int(i),float(e),float(r)) for _,v,i,e,r in checks if int(v)==s]
        assert trace==[(i+1,.006,x['lr1']) for i,x in enumerate(rows[19::20])]
    return dict(arm=arm,steps=36*128*8192,selected=36*32*8192,start=ACTOR[arm],pin=digest(pin),
                tag=stem,files={p.name:digest(p) for p in [log,Path(stem+'.out'),*files]},
                rows=rows,summary=summary(rows))


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3])),allow_nan=False,separators=(',',':')))
