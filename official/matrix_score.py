"""Fixed candidate audit and held-out single-path scores. No simulator or fitting."""
import os,json,sys
from pathlib import Path
from hashlib import sha256
import numpy as np
from matrix_fit import matrices,log_ratio,FILE,POLICIES,TASKS
from matrix_data import groups,directory,PLAN,INDEX,ACT,BUNDLE
from sensitivity_read import receipt,digest,WIDTH,PARTS

CHOICE='d722cdda05f777992c72505e589c59a6a77f0bec5fed7db0aa4c60b03e73a94a'
TRAIN='97a9807cb82315c9758826a44e60168bb709640c4bacf6dc89784196d0aa9d61'
OLD=dict(hold='9725df381fa5460d918c93229b6681f589d4c167d7d8a077fcc105679eb89dca',
         check='660a85dde8cd09e388fc6c03836fa972f29a0aa24fb88600f24c4050e69a5096')
LAWS=('p','q')
# Additive totals with denominator n for both target and sampling distribution.
KEYS=('mass','W','WR2','actual2','failure','safety','timeout','cost')
BASE=Path(__file__).resolve().parent


def frozen():
    assert digest(Path(FILE))==CHOICE
    raw=json.loads(Path(FILE).read_bytes())
    assert raw['cards']==TRAIN and raw['operator']==digest(BASE/'matrix_fit.py')
    assert raw['data']==digest(BASE/'matrix_data.py')
    assert raw['failed']==14506 and raw['n']==524288
    assert raw['rules']['b2']['lam']==.32 and raw['rules']['b3']['lam'] is None
    policies=matrices(raw)
    assert tuple(policies)==POLICIES
    np.testing.assert_array_equal(policies['three'],policies['b3'])
    for k,rule in raw['rules'].items():
        for m in rule['models']:
            a=np.asarray(m.pop('matrix'),dtype='<f8')
            m['array_sha256']=sha256(a.tobytes()).hexdigest()
            m['deviation']=float(np.linalg.norm(a-np.eye(8)*rule['radius']))
            assert (m['deviation']<1.e-12)==(k=='b3')
    raw['frozen']=CHOICE
    return policies,raw


def audit():
    _,redacted=frozen()
    print('FIT_AUDIT',receipt(Path('matrixSeal92.json'),redacted))


def totals(z,policies):
    n=len(z['w'])
    assert set(z)=={'s','x','task','y','w'} and tuple(policies)==POLICIES
    assert z['w'].shape==z['y'].shape==z['task'].shape==(n,) and (z['w']>0).all()
    assert z['x'].shape==z['s'].shape==(n,8,8) and np.array_equal(z['s'],z['s'].transpose(0,2,1))
    assert np.isin(z['task'],range(5)).all() and np.isin(z['y'],[0,1,2]).all()
    assert all(np.isfinite(v).all() for v in z.values())
    assert (np.trace(z['s'],axis1=1,axis2=2)<=.25+1.e-12).all()
    assert np.linalg.eigvalsh(z['s']).min()>=-1.e-12
    outcomes=np.zeros((5,3),dtype=int)
    sums=np.zeros((len(LAWS),5,len(POLICIES),len(KEYS)))
    tails=np.zeros((len(LAWS),len(POLICIES),n))
    peaks=np.zeros(len(POLICIES))
    for k in range(5):
        keep=z['task']==k
        y=z['y'][keep]
        if not len(y):
            continue
        outcomes[k]=np.bincount(y,minlength=3)
        x,s=[z[name][keep].reshape(-1,64) for name in ('x','s')]
        for j,(label,rule) in enumerate(policies.items()):
            a=rule[k]
            length=s@(a.T@a).ravel()
            limit=dict(zero=0,two=1,three=2.25,b2=1,b3=2.25)[label]
            assert length.min()>=-1.e-12 and length.max()<=limit+1.e-11
            r=np.exp(log_ratio(x,s,a))
            assert (r>0).all() and np.isfinite(r).all()
            peaks[j]=max(peaks[j],float(r.max()))
            for l,w in enumerate((z['w'][keep],np.ones(len(y)))):
                v=w*r
                fail=v*(y>0)
                tails[l,j,keep]=fail
                sums[l,k,j]=[w.sum(),v.sum(),v@r,v@v,fail.sum(),
                             v[y==1].sum(),v[y==2].sum(),w@length]
    assert np.isfinite(sums).all()
    np.testing.assert_allclose(sums[...,4],sums[...,5]+sums[...,6],atol=1.e-10,rtol=1.e-13)
    np.testing.assert_array_equal(sums[:,:,2],sums[:,:,4])
    np.testing.assert_array_equal(tails[:,2],tails[:,4])
    np.testing.assert_array_equal(sums[1,:,0,4],outcomes[:,1:].sum(1))
    return dict(counts=outcomes.tolist(),sums=sums.tolist(),top=np.sort(tails,axis=-1)[:,:,-10:].tolist(),
                peak=peaks.tolist())


def compare(r,rec,z,old):
    assert all(rec[k]==old[k] for k in ('i','rank','raw'))
    assert old['n']==WIDTH and old['failure']==(z['y']>0).sum() and rec['rows']==old['steps']
    fixed=old['data'][2]
    assert fixed['amount']==2
    two=np.array(r['sums'])[1,:,1].sum(0)
    prev=np.array([fixed['wf'],WIDTH+fixed['shift'],fixed['second'],4.*old['used']])
    diff=two[[4,1,2,7]]-prev
    assert np.isfinite(diff).all()
    # The original lookup used float32 GPU passes. Keep the replay differences explicit.
    assert (np.abs(diff)<=.001*np.maximum(1.,prev)).all(),diff
    return diff.tolist()


def run(part):
    assert part in OLD
    rules,_=frozen()
    source=Path(f'sensitivityShift{part.capitalize()}88.json')
    assert digest(source)==OLD[part]
    ref=json.loads(source.read_bytes())
    assert ref['part']==part and ref['input']==INDEX[part] and ref['actor']==ACT
    rows=[]
    for j,((rec,z),old) in enumerate(zip(groups(part),ref['rows'],strict=True)):
        assert (rec['i'],rec['rank'])==(PARTS[part][1]+j//2,j%2)
        r=totals(z,rules)
        r['diff']=compare(r,rec,z,old)
        r.update(i=rec['i'],rank=rec['rank'],raw=rec['raw'])
        rows.append(r)
    assert len(rows)==128
    doc=dict(protocol=PLAN,actor=ACT,head=BUNDLE,index=INDEX[part],choice=CHOICE,previous=OLD[part],
             definition=digest(Path(__file__)),cards=digest(directory(part)/'summary.json'),
             keys=KEYS,laws=LAWS,rules=POLICIES,tasks=TASKS,part=part,rows=rows)
    print('REPLAY_DIFFERENCE',np.abs(np.array([r['diff'] for r in rows])).max(0))
    print('MATRIX_SCORE',part,receipt(Path(f'matrix{part.capitalize()}92.json'),doc))


if __name__=='__main__':
    os.umask(0o077)
    assert len(sys.argv)==2
    audit() if sys.argv[1]=='seal' else run(sys.argv[1])
