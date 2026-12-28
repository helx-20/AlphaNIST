"""All-start and from-start-only burden of historical failures. Use no evaluation data."""
from pathlib import Path
import json
import sys
import numpy as np
import torch
from dense_exposure import digest, checked, SLOTS, WIDTH, FIELDS, BANK, failed_rows, earlier, ARMS
from early_visit import RECEIPTS, read, TICKS
from return_predict import ends

PINS=dict(plain=RECEIPTS[80],
          mildbag="8c790e637f67c831316ae807bb51c4307f180586344a7dba954a24254a335a8a",
          deepbag="b9f75a7ea11376fe6b8d7adc999f34c6f0e2e02df5db5485b1c08f8bf05dab15",
          backplain="958e93d75f6a13990444bbec9e9944e76b7f5ce52dbdd3d5f0f4a52e761faa4a",
          backmild="268e5fcdce40afd5030a311a16b3e015a102da61478730410087e9d4171a0931",
          backdeep="2adfdd64125700f712713fe628e1a0eceb86cfa4b7dacfc5e4298e167dd93551")
MEASURES=('steps','complete','failed','safety','early','local32','early8',
          'raw_failure','loss_failure','raw_early','loss_early')
REPORT='8de0de6ac32c11b8b65a6f4adf67b8621068d0f8fed305d7d9159e9c46fe2217'

def segment(resets,prior,rows,ticks=TICKS,width=WIDTH,n=SLOTS):
    """One rank. Include unfinished steps, no fictitious end event at the cut."""
    t=resets[:,0]//width
    slot=resets[:,1]
    assert ticks>=350 and (t[:width]==0).all() and t[-1]<=ticks
    assert np.array_equal(resets[:width,0],np.arange(width))
    assert ((slot>=0)&(slot<n)).all() and (prior[:width]==0).all()
    assert (prior>=0).all() and (prior<=342).all()
    assert resets.dtype in (np.int32,np.int64)
    end=ends(resets[:,0].astype(np.int64,copy=False),width)
    duration=np.where(end<0,ticks,end)-t
    assert duration.sum()==width*ticks and duration.min()>=0 and (duration+prior<=350).all()
    assert (end>=0).sum()==len(resets)-width
    flat=slot+n*(prior>0)
    def counts(k,w):
        return np.bincount(k,weights=w,minlength=2*n).reshape(2,n)
    columns=[counts(flat,duration),counts(flat,end>=0)]
    d=failed_rows(rows,resets,prior,nslot=n,width=width)
    r=rows[:,1].astype(np.int64)
    i=np.searchsorted(resets[:,0],r)
    assert (end[i]==1+d['end']//width).all() and (duration[i]==d['length']).all()
    safe=d['safety']==1
    early=safe&(d['length']+d['prior']<=32)
    local=safe&(d['length']<=32)
    quick=safe&(d['length']+d['prior']<=8)
    assert (quick<=early).all() and (early<=local).all()
    for v in (np.ones(len(r)),safe,early,local,quick,d['raw'],d['loss'],
              d['raw']*early,d['loss']*early):
        columns.append(counts(flat[i],v))
    return np.stack(columns,-1)

def cases(root,tag,cells):
    stem=ARMS[tag]+'GrowplainS80U4000'
    file=Path(stem+'.json')
    assert digest(file)==PINS[tag]
    a=json.loads(file.read_bytes())
    assert a['bank']==BANK and a['solver_faults']==0 and a['age']==88000 and a['ticks']==TICKS
    assert [x['seed'] for x in a['ranks']]==[80,81]
    src=root/stem
    accum=np.zeros((2,SLOTS,len(MEASURES)),np.float64)
    for row in a['ranks']:
        seed=row['seed']
        c=checked(src/f'control-{seed}.pt',row['record'])
        p=checked(src/f'pool-{seed}.pt',row['tape'])
        y=checked(src/f'coverage-control-{seed}.pt',row['coverage'])
        assert c['bank']==p['bank']==BANK and c['seed']==p['seed']==seed
        assert c['ticks']==y['ticks']==TICKS and y['n']==WIDTH and y['loss'] and list(y['fields'])==FIELDS
        assert np.array_equal(cells,c['slots']['cells'].numpy())
        z=c['draw_summary']['resets'].numpy()
        starts=np.zeros(len(z),np.int64)
        assert ('recovery' in p)==tag.startswith('back')
        if 'recovery' in p:
            lab=p['recovery']['rows'].numpy()
            assert np.array_equal(lab[:,0]>=0,lab[:,1]>0)
            starts[WIDTH:]=lab[:,1]
        g=segment(z,starts,y['rows'].numpy())
        assert np.array_equal(g.sum(0)[:,:4],c['slots']['counts'][1,:,:4].numpy())
        assert g[:,:,2].sum()==row['raw_failures']
        assert np.isclose(g[:,:,8].sum(),row['normalized_failure_weight'],rtol=1e-8,atol=1e-8)
        assert np.array_equal(g[0,:,4],g[0,:,5])
        accum+=g
        del c,p,y,z,starts,g
    return accum

def reduce_group(g,cells,seen):
    assert g.shape==(2,len(cells),len(MEASURES))
    assert (g>=0).all() and np.isfinite(g).all()
    out=np.zeros((2,5,3,len(MEASURES)),np.float64)
    for task in range(5):
        for level in range(3):
            out[:,task,level]=g[:,(cells%5==task)&(seen==level)].sum(1)
    np.testing.assert_allclose(out.sum((1,2)),g.sum(1),rtol=1e-10,atol=1e-9)
    return out

def main(folder,output):
    torch.set_num_threads(2)
    hist=Path('earlyVisit97.json')
    assert digest(hist)==REPORT
    a=json.loads(hist.read_bytes())
    root=Path(folder)/'target20/search'
    cells,seen=earlier(root)
    buf=dict(fields=MEASURES,pins=PINS,source=REPORT,last={},arms={},
             starts=['full','restart'],history=['zero','mixed','all'])
    for k in (80,82):
        idx,_,(rows,key,f)=read(root,k)
        assert np.array_equal(cells,idx)
        assert rows.sum(0).tolist()==a['windows'][str(k)]['groups'][-1][-1]['all']
        tail=int(key.max()//(WIDTH*2))
        assert tail<=TICKS-350
        buf['last'][k]=tail
    for tag in PINS:
        total=reduce_group(cases(root,tag,cells),cells,seen)
        assert total[:,:,:,0].sum()==2*WIDTH*TICKS
        if not tag.startswith('back'):
            assert not total[1].any()
        buf['arms'][tag]=total.tolist()
        z=total.sum((0,1))
        print(tag,z[2,[0,2,4,10]]/z.sum(0)[[0,2,4,10]],flush=True)
    with open(output,'x') as f:
        json.dump(buf,f,indent=2,sort_keys=True,allow_nan=False)
        f.write('\n')

if __name__=='__main__':
    main(*sys.argv[1:])
