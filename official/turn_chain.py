"""Exact attribution conditional on the recorded clip factors and Adam denominators."""
from pathlib import Path
import json,hashlib,sys
import numpy as np
from turn_scale import schedule,PARTS

TAGS=('momentum','entropy','initial','drift','clip_high','clip_low','offset_clip','actual','roundoff')


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def path(a,b,n=20):
    aa={k:np.asarray(v,dtype=np.float64) for k,v in a['steps'].items()}
    bb={k:np.asarray(v,dtype=np.float64) for k,v in b['steps'].items()}
    assert set(aa)==set(bb)==set('parts s0 m0 v0 raw post s m v'.split())
    length=n*len(a['order'])
    assert len(a['rates'])==length
    for k,u in aa.items():
        assert u.shape==bb[k].shape==((length,len(PARTS),8) if k=='parts' else (length,8))
        assert np.isfinite(u).all() and np.isfinite(bb[k]).all()
        if k not in ('raw','parts'):
            np.testing.assert_array_equal(u,bb[k])
    for key in ('eps','rates','betas','parity'):
        assert a[key]==b[key]
    assert len(set(a['order']))==len(set(b['order']))==2
    assert len(a['order'])==len(b['order'])==2+a['parity']
    beta,rho=a['betas']
    assert .8<=beta<1 and .99<=rho<1 and beta**1680020==rho**1680020==0
    parts=(aa['parts']+bb['parts'])/2
    raw=(aa['raw']+bb['raw'])/2
    assert np.allclose(parts[:,:5].sum(1),parts[:,-1],rtol=2e-5,atol=3.e-7)
    assert abs(raw+parts[:,-1]).max()<3.e-6
    assert np.all(np.sum(raw*raw,axis=1)>1.e-16)
    post=aa['post']
    clip=np.sum(raw*post,1)/np.sum(raw*raw,1)
    assert np.all((clip>0)&(clip<=1.000003))
    assert abs(post-clip[:,None]*raw).max()<3.e-7
    m0,v0=aa['m0'],aa['v0']
    m,v=aa['m'],aa['v']
    np.testing.assert_allclose(m,beta*m0+(1-beta)*post,rtol=1.e-5,atol=1.e-8)
    np.testing.assert_allclose(v,rho*v0+(1-rho)*post**2,rtol=1.e-5,atol=1.e-10)
    assert np.all(v>0)
    step=np.asarray(a['rates'])[:,None]/(np.sqrt(v)+a['eps'])
    ds=aa['s']-aa['s0']
    assert np.max(abs(ds+step*m))<2.e-7
    scale=np.empty((length,7,8))
    peak=0.
    for r in range(0,length,n):
        for k in ('s','m','v'):
            np.testing.assert_array_equal(aa[k][r:r+n-1],aa[k+'0'][r+1:r+n])
            np.testing.assert_array_equal(aa[k+'0'][0],aa[k+'0'][r])
        state=np.zeros((7,8))
        state[0]=-m0[r]
        for j in range(r,r+n):
            state*=beta
            state[1:]+=(1-beta)*parts[j,:6]*clip[j]
            scale[j]=step[j]*state
            peak=max(peak,np.max(abs(state[:6].sum(0)+m[j])))
    assert peak<3e-6
    extra=ds-scale[:,:6].sum(1)
    assert abs(extra).max()<3.e-7
    y=np.concatenate((scale,ds[:,None],extra[:,None]),1)
    return y[:2*n].reshape(2,n,len(TAGS),8),dict(clip=float(np.mean(clip[:2*n])),
               residual=float(np.max(abs(extra))),raw=float(abs(raw+parts[:,-1]).max()),
               moment=float(peak),shift=(a['shift']+b['shift'])/2)


def load(root,part,tag):
    assert tag[:-1]=='Turn118'+part.title() and tag[-1].isalpha()
    folder=root/'target20/search'/tag
    assert len(list(folder.glob('turn-*.json')))==2*len(schedule(part))
    out=Path(tag+'.out').read_text().splitlines()
    assert out[-1]=='DONE' and out.count('DONE')==1
    log=Path(tag+'.log')
    assert len([l for l in log.read_text().splitlines() if l.startswith('TURN_SAMPLE ')])==2*len(schedule(part))
    rows=[]
    keys=set()
    for i in schedule(part):
        group=[folder/f'turn-{i}-{r}.json' for r in range(2)]
        cards=[json.loads(p.read_bytes()) for p in group]
        for rank,card in enumerate(cards):
            x=card['pool']
            assert card['actor']=='717eed02bbddefb080e384a385ffe933de99440543e45f0d3f15dca675290cfa'
            assert card['network']=='5906283a449a8fc50caaf5ca09cc375e2c3592829543d05c9301b6f9e82c562a'
            assert card['part']==part and x['index']==i and x['rank']==rank
            assert x['seed']==97000000+20*i+rank and not x['count'][0]
            assert x['nsteps']==480 and x['rows']==4*4096*32 and x['initial'] not in keys
            keys.add(x['initial'])
            r,w=card['arms']['R'],card['arms']['W']
            assert r['selection']!=w['selection'] and r['order']==w['order']
            assert r['parity']==w['parity']==(part=='pilot')
        items={}
        for code in 'RW':
            y,diag=path(*(a['arms'][code] for a in cards))
            # Exact matched paths, averaged only inside each independent pool.
            v=y.mean(axis=0)
            items[code]=dict(diag=diag,net=v.sum(axis=0).tolist(),joint4=v[:,:,3].tolist())
        rows.append(dict(index=i,refs=[digest(p) for p in group],arms=items))
    return dict(part=part,tag=tag,columns=TAGS,rows=rows,log=digest(log),program=digest(Path(__file__)),
                trace=digest(Path(__file__).with_name('turn_scale.py')))


if __name__=='__main__':
    assert len(sys.argv)==4 and __debug__
    print(json.dumps(load(Path(sys.argv[1]),*sys.argv[2:]),separators=(',',':'),allow_nan=False))
