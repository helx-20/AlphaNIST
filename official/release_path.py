"""Check for an unimpeded vertical drop after a near-grasp reset using existing tapes."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
import torch
from case_motion_check import verify,ARMS,MODES
from case_edge import dims,table,SEEDS,batches,geometry,collect,original,value,digest
from case_pads import matrix,FILES
from ease_check import unpack,BASE
from fall_check import CONFIG
from force_start_pose import TAGS,TASKS

PINS={'caseMotion119.json':'917b56a1521b5856bdb2c5703ee8fdad083ad458b3846e203e71bfd57b78fd19',
      'caseCount119.json':'fe5153ee76abb24d9102a4d85d96bc18a26aac6f9d26b86f34ee5f03fc090f4f',
      'persistent120x104.json':'2e10d8b4cc0527476f8793b9e1e7326c66d7ce6a8852db28d76c7dce0bad5a79',
      'case_motion_check.py':'9a035c5bb47c93ae66f67211f8d92d7ee9bfe79d7c6c9b90476e665a981ad66a',
      'case_pads.py':'2ac80093261f50126433eab9f9207144220dcddab2f4b06e3078decfa59a0d2a',
      'case_edge.py':'9f80dfe65dbac2814f7288dfc466f551adf740ebe9b755263c778dea8c28ccc5',
      'caseReview119.json':'11d54a39a154490c8935f2a7bc600e5dd020b87854906dd63b2d2029ce283d26',
      'fall_check.py':'5238266ce07b1626a7cd39a2901cf83095ff89ce05b2f4e45913800d3bb97702'}
NAMES=('replay','new','new_again','smaller','open_saved','open_raised','close_saved','close_raised')
KEYS=(55,123,301)


def drop(j):
    k=np.asarray(j)*32.
    return (9810*.00125**2/2)*k*(k+1)


def audit(p,x,h):
    assert x.ndim==2 and x.shape[1]==21 and x.shape[0]>0
    y=p[10:13].astype(float)*1000.
    root=x[:,12:15].astype(float)*1000.
    field=x[:,7].astype(float)
    assert np.isfinite(x).all() and (field>=0).all() and (field[:-1]<=50.).all()
    a=np.linalg.norm(x[:,8:11].astype(float),axis=1)*1000
    k=int(np.flatnonzero(drop(np.arange(40))>=h)[0])
    assert 2<=k<24 and len(x)>=k
    err=y-root
    err[:,2]-=drop(np.arange(1,len(root)+1))
    dz=np.abs(err[:,2])
    dr=np.linalg.norm(err[:,:2],axis=1)
    peak=np.flatnonzero(field>50.)
    w=min(len(x),24)
    return dict(n=len(x),until=k-1,dz=dz[:k-1].max(),xy=dr[:k-1].max(),
        by_table=dz[k-1],hit_step=(int(peak[0])+1 if len(peak) else 0),peak=field.max(),
        start_mm=float(np.linalg.norm(p[6:9].astype(float))*1000),
        min_dist=a.min(),pre_mm=a[k-2],near_mm=a[k-1],at_end=a[-1],bottom_mm=root[:,2].min(),
        end_mm=root[-1,2],peak_mm=root[k-1:,2].max(),last_mean_mm=root[-25:,2].mean(),
        z=root[:w,2].round(5),gap=a[:w].round(5),force=field[:w].round(5),
        last_x=x[-1,:3].astype(float)*1000)


def extract(row,j,kind):
    if kind=='ease':
        n=row['length'].numpy()
        b=n[:j].sum()
        return row['start'].numpy()[j],row['path'].numpy()[b:b+n[j]]
    assert kind in ('policy','test')
    return row['start' if kind=='policy' else 'p'][j],row['x'][row['b'][j]:row['e'][j]+1]


def setup(root,lab,src):
    for f,h in PINS.items():
        assert digest(BASE/f)==h
    for f,h in CONFIG.items():
        assert digest(src/f)==h
    data,proof=verify(root,lab,'formal','a')
    a=json.loads((BASE/'caseMotion119.json').read_text())
    assert value(proof)==a['proof']
    z,r=collect(root)
    assert r==a['evaluation']['proof']
    return data,z,geometry(lab),table(lab)


def rod(root,lab,src):
    data,z,g,board=setup(root,lab,src)
    triples,proof=unpack(root,lab,'formal','a','0')
    raw=json.loads((BASE/'persistent120x104.json').read_text())
    assert raw['proof']==proof['source']
    tape=torch.load(root/'case120ease/formala.pt',map_location='cpu',mmap=True,weights_only=True)
    cols={(v['block'],v['seed']-v['block'],v['m']):v for v in tape['rows']}
    parts={(k-1,row,m):q for k,_,row,m,sl,uv,q in data if k>0}
    assert len(cols)==120 and len(parts)==80 and ARMS==('saved','raised') and MODES==('open','close')
    seen=original(z)
    clusters={x['initial']:x for x in raw['clusters'] if x['t']==3 and not(any(x['newer']) or any(x['passed']))}
    assert tuple(sorted(clusters))==KEYS
    rows=[]
    proof0=[]
    for k,seed in enumerate(SEEDS):
        bank=torch.load(root/'fiveBanks'/str(seed)/'bank.pt',map_location='cpu',weights_only=True)
        s=bank['state'].numpy()
        for i,(old,v,receipt) in enumerate(batches(root,seed,'policy')):
            proof0.append(receipt)
            np.testing.assert_array_equal(z['slot'][k,i],old['slots'])
            np.testing.assert_array_equal(z['n'][k,i,:,6],old['length'])
            np.testing.assert_array_equal(z['y'][k,i,:,6],old['outcome'])
            for j in np.flatnonzero(z['a'][k,i,:,6]):
                base=seen[k,i,j]
                key=base['anon']
                if key not in KEYS:
                    continue
                assert base['number'] in clusters[key]['ids'] and base['task']==3 and base['tag']==6
                init=s[z['slot'][k,i,j]]
                assert not init[66:72].any()
                geo=dims(init,3,g)
                height=geo['lo'][2]-board['high'][2]
                streams=[extract(v,j,'policy')]+[extract(cols[seed,i,b],j,'ease') for b in (0,4,2)]
                streams.extend(extract(q,j,'test') for m in MODES for q in parts[k,i,m])
                r={}
                for a,(p,x) in zip(NAMES,streams,strict=True):
                    np.testing.assert_allclose(p[10:13],init[59:62],atol=2.e-5,rtol=0.)
                    r[a]=audit(p,x,height)
                off=np.ravel_multi_index((k,i,j),(5,8,2560))
                for col,b in enumerate(('new','smaller','new_again')):
                    assert r[b]['n']==triples['step'][off,col]
                    assert bool(r[b]['hit_step'])==bool(triples['out'][off,col] in (1,5))
                rows.append(dict(case=base['number'],initial=key,pose=geo,height=height,old=base['code'],
                    old_step=base['length'],obj=init[59:62].astype(float)*1000,results=r))
    assert len(rows)==12 and tuple(sorted(set(z['initial'] for z in rows)))==KEYS
    assert {r['case'] for r in rows}=={v for q in clusters.values() for v in q['ids']}
    assert proof0==[r for r in json.loads((BASE/'caseReview119.json').read_text())['proof'] if r['mode']=='policy']
    return value(dict(records=rows,paths=NAMES,pins=PINS,source=proof['source'],config=CONFIG,board=board))


if __name__=='__main__':
    torch.set_num_threads(2)
    out=rod(*map(Path,sys.argv[1:4]))
    print(json.dumps(out,allow_nan=False,separators=(',',':'),sort_keys=True))
