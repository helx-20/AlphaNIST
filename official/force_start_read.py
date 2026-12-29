"""Reconstruct calibration and at-risk denominators from training starts and same-lane resets."""
from pathlib import Path
import json,sys
import torch
import numpy as np
from force_start_pose import TAGS,TASKS,FEATURES,SUMS,RATES,xyz,clock_counts,signal,panels
from force_forward import PINS,FIELDS
from force_pick import collect,BANK,CELL_SHA,signature,HISTORY,labels
from fresh_read import checked,receipts,TICKS,WIDTH
from return_predict import ends


def future(root,k,cells):
    d,h=receipts(k,'P')
    assert h[d['stem']+'.json']==PINS[k]
    z=0
    first=0
    for r in d['ranks']:
        log=checked(root/d['stem']/('control-%d.pt'%r['seed']),r['record'])
        assert log['bank']==BANK and log['seed']==r['seed'] and log['ticks']==TICKS
        s=log['slots']
        np.testing.assert_array_equal(s['cells'].numpy(),cells)
        assert list(s['fields'])==FIELDS and signature(cells)==CELL_SHA
        a=s['counts'].numpy()
        assert a.shape==(3,len(cells),8) and a.min()>=0 and not a[[0,2]].any()
        counts=a[1].astype(np.int64)
        labels(counts)
        assert counts[:,1].sum()==r['completed'] and counts[:,2].sum()==r['raw_failures']
        book=log['draw_summary']
        assert book['tick']==TICKS and 'recovery' not in r
        key,slot=book['resets'].numpy().astype(np.int64).T
        assert len(key)==WIDTH+r['completed'] and key.max()//WIDTH<=TICKS
        b=clock_counts(key,slot,counts[:,1],WIDTH,ends)
        assert np.all(b>=counts[:,5]) and np.all(counts[:,6]-counts[:,5]<=counts[:,1]-b)
        z=z+counts
        first=first+b
    return signal(z,first)


def run(root):
    catalog=checked(root/'target20/pool62/shared.pt',BANK)
    assert tuple(catalog['info']['tasks'])==TASKS and tuple(catalog['info']['tags'])==TAGS
    assert catalog['info']['assets']==['fixed_asset','held_asset','nistboard','robot']
    folder=root/'target20/search'
    a,c,x=collect(folder,80)
    b,c2,y=collect(folder,84)
    assert a['actor']==b['previous'] and np.array_equal(c,c2) and signature(c)==CELL_SHA
    np.testing.assert_array_equal(c,catalog['cells'].numpy())
    old=x+y
    assert labels(old).sum(0).tolist()==[38519,75351,406415,413762,45568]
    r,h,u=xyz(catalog['state'].numpy(),c)
    data=np.stack([r*1000,np.rad2deg(u),h*1000],axis=1)
    stats=np.stack([np.quantile(data[c//5==j],[.1,.5,.9],axis=0) for j in range(len(TAGS))])
    assert stats[1,2,0]<.01 and stats[1,2,1]<.01
    targets={k:future(folder,k,c) for k in PINS}
    return dict(bank=BANK,history=HISTORY,future=PINS,cells=CELL_SHA,tasks=TASKS,tags=TAGS,
                features=FEATURES,quantiles=stats.tolist(),sums=SUMS,rates=RATES,
                counts={k:v[0].sum(0).tolist() for k,v in targets.items()},
                sizes=np.bincount(c).tolist(),groups=panels(c,data,old,targets))


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])),allow_nan=False,separators=(',',':')))
