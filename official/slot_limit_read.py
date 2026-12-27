"""Aggregate existing unsplit reference records before any minimization. CPU only."""
import io,json,sys
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch

HASHES={
    "stream76formal.json": "029aea8d4fe76319556c8e02aabc8dac45ef4beb7ebfff2de73914f439cbbd0a",
    "trial76formal.json": "8fc39ccbd098bc354e31af653f437e89cdedb2fe27ace21436072d48aec8fff8",
    "capacity76formal.json": "0944b8efbfc3958e4686c9fd8cb01e787fe2c425902a416dde94157d66e6ff62",
    "cadence79formal.json": "0d1b56df73594e7b894b2488fb74ecf678b74890ac0f2daa8e3b03445c62741f",
    "pace76formal.json": "9272ecf9b29b7214a422256b6c4535ef6b46b0513c973b57526703dcf0d7480e",
    "mirror76formal.json": "c1c48da50134ece77e93f111ce6a5ef83800ea90eacf7531dce528b6f4dae472",
    "loan76formal.json": "3547c0225cf27e6a520de8742b0db6c771415df5020fc597dace89e73389c196"
}
CACHE='ddae26063d75884917848085b954b5aeb57aaed55705872fc21daa451e89c850'
FOLDERS=(20,23,27,28,30,33,36)
FIRST=(12100,13100,15100,16100,18100,21100,23100)
SIZE=262144
KEYS=('policy','table','nets','risk','pin')
COLS=('n','steps','raw','adam','root_raw','root_adam')


def load(path,pin):
    raw=path.read_bytes()
    assert sha256(raw).hexdigest()==pin,path
    return raw


def bank(job,index,rank,meta,center,weight,limit):
    raw=load(job/f'block-{index}-{rank}.json',meta['sha'])
    r=json.loads(raw)
    assert meta['index']==r['index']==index and meta['rank']==r['rank']==rank
    assert r['center']==center and r['file']==meta['file']
    assert r['refs']==meta['reference'] and r['initial']==meta['initial'] and r['random']==meta['rng']
    raw=load(job/f'fit-{index}-{rank}.pt',meta['file'])
    z=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
    q={k:v.numpy() for k,v in z['reference'].items()}
    order=z['order'].numpy()
    np.testing.assert_array_equal(np.sort(order),np.arange(4096))
    row=z['resets'].numpy().astype(np.int64)
    t,lane=np.divmod(row[:,0],4096)
    selected=np.isin(lane,order[:limit])&(t>=352)&(t<416)
    loc=lane*769+t
    assert len(np.unique(loc))==len(t) and t.max()<=768
    ix=np.argsort(loc)
    b=ix[selected[ix]]
    ref=np.lexsort((q['birth'],q['lane']))
    assert len(ref)==len(b)==r['refs']
    np.testing.assert_array_equal(lane[b],q['lane'][ref])
    np.testing.assert_array_equal(t[b],q['birth'][ref])
    np.testing.assert_array_equal(row[b,1],q['slot'][ref])
    nxt=np.searchsorted(loc[ix],loc[b],side='right')
    assert (nxt<len(ix)).all()
    np.testing.assert_array_equal(lane[ix[nxt]],lane[b])
    np.testing.assert_array_equal(t[ix[nxt]]-t[b],q['steps'][ref])
    np.testing.assert_array_equal(weight[q['slot']],q['weight'])
    return tuple(q[k] for k in ('slot','steps','values'))


def reduce_data(s,c,v,block,x,size=SIZE):
    assert s.shape==c.shape==block.shape==(len(v),) and v.shape==(len(s),2)
    assert s.dtype.kind in 'iu' and c.dtype.kind in 'iu' and block.dtype.kind in 'iu'
    assert s.min()>=0 and s.max()<size and c.min()>=1 and c.max()<=350
    assert np.isfinite(v).all() and v.min()>0
    cols=[np.ones(len(s)),c,*v.T,*np.sqrt(v.T*c)]
    a=np.stack([np.bincount(block,weights=k,minlength=len(x)) for k in cols[:4]],1)
    np.testing.assert_allclose(a,x,rtol=3e-12,atol=1e-10)
    return np.stack([np.bincount(s,weights=k,minlength=size) for k in cols],1)


def collect(jobs,work):
    x=np.load(io.BytesIO(load(work/'slotSample80.npz',CACHE)),allow_pickle=False)
    p,q=x['p'],x['q']
    assert p.shape==q.shape==(SIZE,) and (p>0).all() and (q>0).all()
    np.testing.assert_allclose([p.sum(),q.sum()],1.,rtol=0,atol=1.e-11)
    w=(p/q).astype(np.float32)
    cache=('fit','review','holdout')
    out=[]
    common={}
    seen={k:set() for k in ('rng','initial','file')}
    for j,(f,h) in enumerate(HASHES.items()):
        d=json.loads(load(work/f,h))
        code=FOLDERS[j]
        assert d['count']==288 and d['mode']=='formal' and d['horizon']==768
        assert d.get('reference_window',d['window'])==[352,416]
        for k in KEYS:
            assert d[k]==common.setdefault(k,d[k])
        center=d['center']['sha']
        assert center==common.setdefault('center',center)
        assert len(d['records'])==576 and len(d['measure'])==288
        for t,row in enumerate(d['records']):
            assert (row['index'],row['rank'])==(FIRST[j]+t//2,t%2)
            for k,ids in seen.items():
                assert len(row[k])==64 and row[k] not in ids
                ids.add(row[k])
        if j<3:
            args=[x[cache[j]+'_'+k] for k in ('slot','steps','values','block')]
        else:
            pieces=[]
            for b in range(288):
                prefix=('First','Second','Third')[b//96]
                home=jobs/f'FzJudge{prefix}fz{code}'
                if b%96==0:
                    load(home/'freeze.sha',d['version'])
                path=home/'data/target20/search/SearchGrowplainS74U36'
                for rank in (0,1):
                    row=d['records'][2*b+rank]
                    s,c,v=bank(path,FIRST[j]+b,rank,row,center,w,128 if code==36 else 256)
                    pieces.append((s,c,v,np.full(len(s),b,np.int64)))
            args=list(map(np.concatenate,zip(*pieces)))
        y=reduce_data(*args,np.asarray(d['measure'])[:,:4])
        assert y[:,0].sum()==d['detail']['reference']
        print(f,len(args[0]),flush=True)
        out.append(y)
    return np.stack(out),q,common


if __name__=='__main__':
    torch.set_num_threads(1)
    assert len(sys.argv)==4
    jobs,work,dest=map(Path,sys.argv[1:])
    stats,q,ids=collect(jobs,work)
    with dest.open('xb') as out:
        np.savez_compressed(out,stats=stats,q=q,ids=json.dumps(ids,sort_keys=True),names=list(HASHES),columns=COLS)
