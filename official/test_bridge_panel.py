from bridge_stats import *
from bridge_panel import dev
from bridge_rules import DEV, CONFIRM, TEST
from pathlib import Path


def test():
    g=np.random.default_rng(75)
    assert not set(TEST)&set(DEV+CONFIRM)
    n=100
    parts={}
    for key,b in (('confirm',2),('test',5)):
        slots=np.stack([np.stack([1600*t+np.arange(4096)%(1501+(t==0))
                        for t in range(5)]) for j in range(b)])
        data={k:g.integers(0,3,size=slots.shape,dtype='i1') for k in CODES}
        parts[key]=data,slots
    ans=combined(parts,n)
    assert ans['stats']['family']==18 and ans['stats']['critical']>1
    assert ans['test']['distinct']==37530
    assert ans['test']['trials']==102400 and ans['confirm']['trials']==40960
    # Independent path via per-slot counts, all 18 tests in one joint calibration.
    scores=[]
    for k,(data,slots) in parts.items():
        a=ans[k]
        for name in data:
            assert a['groups'][name]['counts']==[int((data[name]==j).sum()) for j in range(3)]
        for x,y in PAIRS:
            for t,label in enumerate(LABELS):
                d=(data[x]==t)*1-(data[y]==t)
                if t==0:
                    c=a['paired'][x+'_'+y]
                    assert [c['net'],c['saved'],c['lost']]==[d.sum(),(d>0).sum(),(d<0).sum()]
                rng=np.random.default_rng(a['seed'])
                runs=np.zeros(n)
                for b in range(len(slots)):
                    for r in range(5):
                        s=slots[b,r]
                        ids=np.unique(s)
                        hit=np.bincount(s,weights=d[b,r])
                        num=np.bincount(s)
                        p=rng.choice(ids,(n,len(ids)))
                        runs+=hit[p].sum(1)/num[p].sum(1)
                runs*=20./len(slots)
                row=ans['stats']['items']['_'.join((k,x,y,label))]
                np.testing.assert_allclose(row['pp'],100*d.mean(),atol=1.e-10)
                np.testing.assert_allclose(row['se'],runs.std(ddof=1),rtol=1.e-10)
                scores.append(abs(runs-row['pp'])/row['se'])
    q=np.quantile(np.max(scores,axis=0),.95)
    np.testing.assert_allclose(q,ans['stats']['critical'],rtol=1.e-11)
    for data,s in parts.values():
        data['high']=data['old'].copy()
        z=data['old']
        r=reach(z,z,z==1,z==2)
        assert r['old_fail_flagged']==(z==1).sum() and r['route_lost_no_switch']==0
    assert combined(parts,n)['stats']['items']['test_high_old_success']['joint'] is None
    print('JOINT_18_OK',q)


if __name__=='__main__':
    test()
