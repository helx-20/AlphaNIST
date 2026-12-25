"""Private compressed replay tape: only rows nominated before each decision, with no learned features."""
from hashlib import sha256
from pathlib import Path
import json
import os
import sys
import numpy as np

SOURCES={72:('trial','8fc39ccbd098bc354e31af653f437e89cdedb2fe27ace21436072d48aec8fff8'),80:('drift','1e696ac71b0a8587fe6661ce2a1a9c1fd0671cd4d0ea29352aad9fdba9ae3242')}
CACHE='367ddeb57c4aa03326a2874a8059fb58ec5937a114c10492284887f531babd16'
PRICE=89.64052278119091
TIME=tuple(range(8,416,8))


def sha(f):
    return sha256(f.read_bytes()).hexdigest()


def emit(w,name,source,**arrays):
    """Atomic, immutable output. Warm-up outcomes are replaced by zero placeholders."""
    fp=w/f'agePrivate{name}.npz'
    data=dict(source=np.array(source),**arrays)
    q=fp.with_suffix('.tmp-'+str(os.getpid()))
    with q.open('xb') as f:
        np.savez_compressed(f,**data)
    if fp.exists():
        assert sha(fp)==sha(q)
    else:
        os.link(q,fp)
    q.unlink()
    with np.load(fp,allow_pickle=False) as f:
        assert set(f)==set(data)
        for k,x in data.items():
            np.testing.assert_array_equal(x,f[k])
    print(sha(fp),fp.name)


def compact(z,j,idx,actual):
    rows=[]
    sizes=[]
    cursor=0
    used=set()
    for t,info in zip(TIME,z['panels'],strict=True):
        assert info['t']==t
        src=info['src'].numpy()
        assert (np.diff(src)>0).all()
        age=info['ages'].numpy()
        birth=t-age
        assert (birth>=0).all() and (age>=8).all() and (age<=128).all()
        pos=j.at(t,src)
        np.testing.assert_array_equal(j.start[pos],birth)
        flags=info['use'].numpy()
        assert flags.shape==(len(src),4) and flags.any(1).all()
        w=j.weight[j.slot[pos]].astype(np.float64)
        h,d=info['pred'][src,1,:].numpy().T
        score=info['scores'][src,1].numpy()
        np.testing.assert_allclose(score,h*w*w-PRICE*d,rtol=2.e-12,atol=1.e-7)
        flag=flags[:,idx]
        common=flag|flags[:,0]
        identity=src+4096*birth
        assert used.isdisjoint(identity[flag])
        used.update(identity[flag])
        k=info['k']
        assert flag.sum()<=k==min(16,info['fresh']//2)
        if t<352:
            label=np.zeros((len(src),3))
        else:
            assert info['offset']==cursor
            ix=slice(cursor,cursor+len(src))
            np.testing.assert_array_equal(identity,actual['id'][ix])
            np.testing.assert_array_equal(flags,actual['use'][ix])
            np.testing.assert_array_equal(age,actual['age'][ix])
            label=actual['vec'][ix]
            cursor+=len(src)
        rows.append(np.column_stack((src,age,flag,common,h*w*w,d,score,label)))
        sizes.append([len(src),k])
    x=np.concatenate(rows,axis=0)
    assert cursor==len(actual['vec']) and x.shape[1]==10 and np.isfinite(x).all()
    return x,np.array(sizes,dtype=np.int32)


def make(jobs,root,work,age,probe):
    from stream_read import inputs,locate,unit
    from stream_evidence import inspect,vector
    from refit_report import CODE,MODEL,FORMAL,Replay,load_refit
    from stream_order import CHECK,CLOCK
    assert tuple(CHECK)==TIME and tuple(CLOCK)==TIME[-8:]
    f,pin=SOURCES[age]
    file=work/(f+'76formal.json')
    assert sha(file)==pin
    book=json.loads(file.read_bytes())
    if age==72:
        mat,seen,law,head=inputs(root,work)
        model=load_refit(work/'refitHead76.pt',MODEL,head,'cpu')
        assert book['decision']==MODEL and book['version']==CODE
        start=FORMAL
        channel=3
    else:
        import drift_read as dr
        from drift_order import ACTOR,FORMAL as transfer
        mat,seen,law,heads,_=dr.sources(root,work)
        assert book['policy']==ACTOR and book['version']==dr.CODE
        start=transfer
        channel=1
    assert book['arms'][channel]=='new8' and book['arms'][0]=='old32'
    assert len(book['records'])==576 and len(book['measure'])==288
    matrices=[]
    clocks=[]
    points=[]
    first=set()
    for label,lo in start:
        folder,cards=(locate(jobs,'Judge',label,96,'fz23',CODE) if age==72 else dr.batch(jobs,'Judge',label,96))
        for i in range(lo,lo+(2 if probe else 96)):
            p=[]
            for rank in (0,1):
                key=i-start[0][1]
                r,z,j,rec=(unit if age==72 else dr.read_unit)(folder,i,rank,'judge',law,mat,seen,cards)
                assert r['center']==book['center']['sha'] and r['decision']==book['decision']
                assert rec['initial'] not in first
                first.add(rec['initial'])
                if age==72:
                    q=inspect(r,z,j,8,(head,model),False,Replay())
                else:
                    assert tuple(r['rates'])==tuple(book['rates'])
                    q=inspect(r,z,j,8,heads,False,dr.Review(book['rates']),policy_digest=ACTOR)
                rec.update(counts=r['counts'],union=r['union'],reference=r['refs'],quota=q['quota'])
                assert rec==book['records'][2*key+rank]
                x,table=compact(z,j,channel,q)
                matrices.append(x)
                clocks.append(table)
                p.append(vector(q))
            v=np.sum(p,axis=0)
            np.testing.assert_allclose(v,book['measure'][key],rtol=1.e-11,atol=1.e-9)
            points.append(v)
        print(label,len(matrices),len(points),flush=True)
    assert len(points)==(6 if probe else 288)
    if not probe:
        emit(work,age,pin,x=np.concatenate(matrices),clocks=np.stack(clocks),v=np.stack(points))


def random_rows(jobs,work,training):
    from depth_data import held,restore
    from refit_head import fields
    from fork_head import predict_xy
    import torch
    assert sha(training)==CACHE
    net,_,_,_,_,params,meta=restore(training)
    buf=[]
    with torch.no_grad():
        for ver,i,rank,age,p,pool,y in held(jobs,work):
            a=pool[:24]
            u=fields(net,p['x'],p['v'],torch.full((len(p['x']),),age))
            h,d=predict_xy(params,u)[a].numpy().T
            np.testing.assert_array_equal(y[:,0],a)
            w=p['origin'][a].double().numpy()
            np.testing.assert_array_equal(y[:,3],w)
            buf.append(np.column_stack((np.broadcast_to([ver,i,rank,age,len(pool)],(24,5)),
                                        h*w*w,d,y[:,6].numpy(),y[:,4:6].mean(1).numpy())))
    x=np.stack(buf)
    assert x.shape==(512,24,9) and np.isfinite(x).all()
    print(meta['partial'],x.shape)
    emit(work,'Random',CACHE,x=x)


if __name__=='__main__':
    import torch
    torch.set_num_threads(2)
    jobs,root,work=map(Path,sys.argv[1:4])
    if sys.argv[4]=='random':
        random_rows(jobs,work,Path(sys.argv[5]))
    else:
        assert sys.argv[5] in ('probe','run')
        make(jobs,root,work,int(sys.argv[4]),sys.argv[5]=='probe')
