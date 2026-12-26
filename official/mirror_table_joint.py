"""Join the three independent rollouts after verifying each triple and the paired old reference."""
from pathlib import Path
from hashlib import sha256
import json,sys
import numpy as np
from mirror_table_stats import TABLES,unpack,compare
from fork_total import evaluate

NAMES=('mirror','mirrorten','mirrorslot')
FIRST=(21100,27100,28100)
STAGES=('pilot','formal')
RISK='a8e49b195781e40a9e1a01ef3b994c82ddcb98f17ce0081c448cd198aa3e9fd8'
ACTIVE=(RISK,'f998fcd05aef7e97f452364a8e165e0658d07fb50530695f5ca4b71495cb7061',
        '99d0674aa15cd824e2d70e3669546b0247152efdd8d338a18c12cd5fce0e5c32')
CODE=('c46d21d84dd305ae27c0bedf495211fb464e7c3aba0c8036d2a12646b9e62ee7',)+2*(
      '299c1dc52f65a42d26a8b6208c876771f417905385c8447df23dfea31dae08d3',)
TRIAL='8fc39ccbd098bc354e31af653f437e89cdedb2fe27ace21436072d48aec8fff8'
RISK_INPUT=('cff3cab0294c722487b0196a029b7fd780909f1928622183fd716809f734531d','c1c48da50134ece77e93f111ce6a5ef83800ea90eacf7531dce528b6f4dae472')
COMMON=('center','head','fit','prior','pin','risk','nets','table','decision','material','policy','refit','holdout')
KINDS=('rng','initial','sha')


def inputs(path,mode,pinned):
    stages=STAGES[:STAGES.index(mode)+1]
    assert len(pinned)==len(stages)*4
    hashes={}
    data={}
    for stage in stages:
        for key in (*NAMES,'forkTotal'):
            name=f'{key}76{stage}.json'
            raw=(path/name).read_bytes()
            h=sha256(raw).hexdigest()
            assert pinned[len(hashes)]==h
            hashes[name]=h
            data[key,stage]=json.loads(raw)
        assert hashes['mirror76'+stage+'.json']==RISK_INPUT[STAGES.index(stage)]
    return stages,hashes,data


def check_one(j,stage,a,base,seen,pilot):
    assert all(a[k]==base[k] for k in COMMON)
    assert a['decision']==TRIAL and a['version']==CODE[j]
    assert a['window']==a['reference_window']==[352,416]
    assert a['times']==list(range(352,416,8)) and a['checks']==51 and a['horizon']==768
    assert a['source']=='new8' and a['early']==8 and a['arms']==['opposite','independent','ac']
    n=4 if stage=='pilot' else 288
    assert a['count']==n and a['mode']==stage and a['trial']==pilot
    if n==4:
        assert a['proofs'] and 0.<=a['max_gap']<.001 and pilot is None
    else:
        assert a['max_gap'] is None and not a['proofs'] and len(pilot)==64
    if j:
        assert a['identifier']==f'fz{40+j}' and a['actual']==ACTIVE[j] and a['original']==RISK
        assert a['proposal_name']==TABLES[j] and len(a['discarded'])==2*n
        assert all(0<=k<65536 for k in a['discarded'])
    start=FIRST[j]+(810 if n==4 else 0)
    rows=a['records']
    assert [(s['index'],s['rank']) for s in rows]==[(i,r) for i in range(start,start+n) for r in (0,1)]
    for field in KINDS:
        ids=set(r[field] for r in rows)
        assert len(ids)==2*n and not ids.intersection(seen[field])
        seen[field].update(ids)
    z=np.array(a['measure'])
    assert z.shape==(n,14) and np.isfinite(z).all()
    assert all(r['counts']==[r['union']]*3 and 0<=r['union']<=r['quota']<=256 for r in rows)
    for field,index,label in [('reference',0,'reference'),('new',4,'openings')]:
        np.testing.assert_array_equal(np.array([r[field] for r in rows]).reshape(n,2).sum(1),z[:,index])
        assert z[:,index].sum()==a['detail'][label]
    lens=np.array([s['lengths'] for s in rows]).reshape(n,2,3).sum(1)
    assert lens.sum(0).tolist()==a['detail']['duration']
    x,y,t=lens.T
    np.testing.assert_array_equal(z[:,[5,8,11]],np.stack(((x+y)/2,(x+y+2*t)/4,(x+t)/2),axis=1))
    assert a['detail']['union']==sum(r['union'] for r in rows)>0
    return z


def read(path,mode,pinned):
    stages,hashes,data=inputs(path,mode,pinned)
    base=data['mirror','pilot']
    seen={k:set() for k in KINDS}
    receipts={}
    for stage in stages:
        batches=[]
        old=data['forkTotal',stage]
        assert old['law']==RISK and old['center']==base['center']['sha'] and old['mode']==stage
        assert all(old[k]==base[k] for k in ('table','policy'))
        alt=old['records']['mirror']
        assert alt['parent']==hashes[f'mirror76{stage}.json']
        for j,key in enumerate(NAMES):
            a=data[key,stage]
            prior=hashes[key+'76pilot.json'] if stage=='formal' else None
            z=check_one(j,stage,a,base,seen,prior)
            ref=alt['measure'] if j==0 else a['uniform']
            ratio=[alt['min'],alt['max']] if j==0 else a['ratio']
            assert 0.<ratio[0]<=ratio[1]<=2.+1.e-8
            x=unpack(z,ref)
            if j==0:
                assert alt['references']==x[:,0].sum() and alt['candidates']==x[:,4].sum()
            batches.append(x)
            receipts[TABLES[j]]=dict(ratio=ratio,union=a['detail']['union'],quota=a['detail']['quota'],
                                       length=a['detail']['duration'],starts=int(x[:,4].sum()),
                                       controls=int(x[:,0].sum()),step_cost=evaluate(x.sum(0,keepdims=True))[0][0].tolist())
    count=(24 if mode=='pilot' else 1752)
    assert all(len(z)==count for z in seen.values())
    checks=compare(*batches) if mode=='formal' else None
    if checks is not None:
        assert checks['defined']==48
        for k in TABLES:
            for i,arm in enumerate(('N','I','M')):
                np.testing.assert_allclose([checks['values'][k+':'+arm+'-U'][a]['value'] for a in ('raw','adam')],
                                           receipts[k]['step_cost'][i],rtol=1.e-11,atol=1.e-12)
    return dict(hashes=hashes,initial=count,trial=TRIAL,policy=base['policy'],mode=mode,metrics=checks,receipts=receipts)


if __name__=='__main__':
    print(json.dumps(read(Path(sys.argv[1]),sys.argv[2],sys.argv[3:]),allow_nan=False,indent=1))
