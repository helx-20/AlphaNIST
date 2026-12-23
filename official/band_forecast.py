"""One-window-ahead forecasts on the same past data as each risk-band proposal."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from memory_replay import group, estimates, metrics
from online_starts import CAP, SPAN, HALF
from risk_bands import FIRST_BANDS as BANDS, groups, checksum
from search_trial import Trial, SAFETY
from state_risk import digest, load


# A complete diagnostic grid separates prior strength from the grouping.
# Only the four names in BANDS are training candidates.
GRID={name:(key,k) for key,names in (
    ('task',('task8','history','task128')),
    ('type',('type8','cell','type128')),
    ('safety',('bandweak','band','bandfirm')),
    ('any',('total8','bandtotal','total128')))
      for name,k in zip(names,(8,32,128),strict=True)}
METHODS=tuple(GRID)
FIELDS=('count','failed','log_loss','brier','starts','raw','mass','square')


def forecast(cells,h,bands,name):
    """Use unweighted past counts, as in training. The outcome is any failure."""
    assert name in METHODS
    task=cells%5
    ticks,n,f=h.T
    assert ((ticks>=n)&(n>=f)&(f>=0)).all()
    def pool(index):
        return [np.bincount(index,x)[index] for x in (ticks,n,f)]
    a,b,c=pool(task)
    rate=(c+1)/(b+100)
    duration=(a+640)/(b+10)
    key,k=GRID[name]
    if key!='task':
        idx=cells if key=='type' else 5*bands[key]+task
        a,b,c=pool(idx)
        rate=(c+32*rate)/(b+32)
        duration=(a+32*duration)/(b+32)
    rate=(f+k*rate)/(n+k)
    length=(ticks+k*duration)/(n+k)
    assert np.all((0<rate)&(rate<1)&(0<length))
    score=np.sqrt(rate/length)
    q=.1/np.bincount(task)[task]+.1*score/np.bincount(task,score)[task]
    np.testing.assert_allclose(np.bincount(task,q),.2,rtol=0,atol=1e-12)
    return rate,q


def loss(p,actual,obs,rate):
    _,n,f=obs.T
    ok=n-f
    w=p/actual
    log=-f*np.log(rate)-ok*np.log1p(-rate)
    square=f*(1-rate)**2+ok*rate**2
    return np.r_[w@n,w@f,w@log,w@square]


def evaluate(p,actual,obs,rate,q):
    """Target-weighted predictive losses and a separate fixed-exposure calculation."""
    return np.r_[loss(p,actual,obs,rate),metrics(p,actual,q,obs)]


def summary(totals):
    assert totals.shape in ((len(METHODS),4),(len(METHODS),len(FIELDS)))
    assert np.all(totals[:,0]>0)
    np.testing.assert_allclose(totals[:,:2],np.repeat(totals[:1,:2],len(totals),axis=0))
    return {m:dict(log_loss=float(row[2]/row[0]),brier=float(row[3]/row[0]),
                   failure_rate=float(row[1]/row[0]),weighted_starts=float(row[0]),
                   projected=estimates(row[4:]) if len(row)>4 else None) for m,row in zip(METHODS,totals,strict=True)}


def worker(name,ref,raw,end_tick):
    assert raw['seed']==ref['seed'] and raw['ticks']==end_tick and raw['bank']==ref['bank']
    d=raw['draw_summary']
    assert d['proposal']==name and (d['mix'],d['half'])==(.5,HALF)
    info=d['band_info']
    assert info['model']==ref['band']['model']==SAFETY
    assert info['bank']==raw['bank'] and info['seed']==raw['seed']
    probs=info['probabilities']
    assert info['probability_sha']==ref['band']['probability_sha']==checksum(probs)
    cells=raw['slots']['cells']
    bands={k:groups(cells,probs,m).numpy() for k,m in [('safety','band'),('any','bandtotal')]}
    assert checksum(info['groups'])==ref['band']['group_sha']
    assert checksum(info['features'])==ref['band']['feature_sha']
    np.testing.assert_array_equal(bands[BANDS[name][1]],info['groups'].numpy())
    cells=cells.numpy().astype(np.int64)
    assert len(cells)==8192 and cells.min()>=0 and cells.max()<35
    boundaries=[0,*range(SPAN+CAP,end_tick+2,SPAN)]
    assert boundaries==d['boundaries']==[z['first'] for z in ref['history']]
    actual=d['laws'].numpy()
    end,_,slot,length,result,bits,_=d['rows'].numpy().T
    start=end-length
    assert len(slot)==d['total'] and length.sum()==end_tick*4096
    assert np.count_nonzero(result==0)==4096 and start.min()==0 and end.max()==end_tick
    version=np.searchsorted(boundaries,start,side='right')-1
    np.testing.assert_array_equal(np.bincount(version),[z['starts'] for z in ref['history']])
    p=.2/np.bincount(cells%5)[cells%5]
    np.testing.assert_allclose(actual[0],p,rtol=0,atol=1e-15)
    np.testing.assert_array_equal((p[slot]/actual[version,slot]).astype(np.float32),
                                  bits.view(np.float32))
    h=np.zeros((len(p),3))
    windows=[]
    for j,first in enumerate(boundaries[1:],1):
        # Data from starts in [(j-1)*1600,j*1600) only enter at j*1600+350.
        earlier=(start>=(j-1)*SPAN)&(start<j*SPAN)
        assert np.max(end[earlier])<first
        h*=2**(-SPAN/HALF)
        h+=group(slot[earlier],length[earlier],result[earlier],len(p))
        select=(version==j)&(start<=end_tick-CAP)
        assert start[select].min()>=first and (end[select]<=end_tick).all()
        obs=group(slot[select],length[select],result[select],len(p))
        scores=[]
        # Split by fully admitted past cohorts only. Recent starts are still on hold.
        never=h[:,2]==0
        no_bad=[]
        prior_bad=[]
        for m in METHODS:
            rate,q=forecast(cells,h,bands,m)
            if m==name:
                np.testing.assert_allclose(q,actual[j],rtol=1e-12,atol=1e-15)
            scores.append(evaluate(p,actual[j],obs,rate,q))
            for rows,mask in ((no_bad,never),(prior_bad,~never)):
                rows.append(loss(p[mask],actual[j,mask],obs[mask],rate[mask]))
        point=np.array(scores)
        np.testing.assert_allclose(point[METHODS.index(name),[4,5]],obs.sum(0)[1:],rtol=1e-12)
        np.testing.assert_allclose(np.add(no_bad,prior_bad),point[:,:4],rtol=1e-12)
        windows.append(dict(first=first,starts=int(obs[:,1].sum()),steps=int(obs[:,0].sum()),
                            no_failure_slots=int(never.sum()),unseen_slots=int((h[:,1]==0).sum()),
                            no_bad=np.array(no_bad).tolist(),prior_bad=np.array(prior_bad).tolist(),
                            failures=int(obs[:,2].sum()),totals=point.tolist()))
    take=(start>=boundaries[1])&(start<=end_tick-CAP)
    assert take.sum()==sum(row['starts'] for row in windows)
    assert length[take].sum()==sum(row['steps'] for row in windows)
    assert (result[take]>=2).sum()==sum(row['failures'] for row in windows)
    return dict(seed=raw['seed'],record=ref['record'],bank=ref['bank'],windows=windows)


def run(folder,records,study=None):
    pilot=study is None
    table={} if pilot else json.loads(study.read_bytes())
    arms={}
    for name in BANDS:
        trial=Trial(name,966 if pilot else 66,128 if pilot else 1000)
        src=folder/(trial.stem+'.json')
        doc=json.loads(src.read_bytes())
        if not pilot:
            assert table['selection_only'] and table['order']==list(BANDS)
            assert digest(src)==table['reports'][name]
        assert doc['name']==name and doc['stem']==trial.stem and doc['updates']==trial.updates
        workers=[]
        for seed,r in zip(trial.seeds,doc['ranks'],strict=True):
            f=trial.folder(records/'target20')/f'control-{seed}.pt'
            assert r['seed']==seed and digest(f)==r['record']
            workers.append(worker(name,r,load(f),32*trial.updates))
        all_rows=[z for w in workers for z in w['windows']]
        def combine(rows):
            return {k:summary(np.sum([z[k] for z in rows],axis=0))
                    for k in ('totals','no_bad','prior_bad')}
        entry=dict(source=digest(src),all=combine(all_rows),
                   starts=sum(z['starts'] for z in all_rows),steps=sum(z['steps'] for z in all_rows))
        if not pilot:
            # Refreshes 1..4 and 5..19. The last window is shortened on purpose.
            entry.update(early=combine([z for z in all_rows if z['first']<=4*SPAN+CAP]),
                         later=combine([z for z in all_rows if z['first']>4*SPAN+CAP]))
        for worker_data in workers:
            rows=worker_data['windows']
            worker_data['overall']=combine(rows)
            worker_data['windows']=[{k:v for k,v in row.items()
                                     if k not in ('totals','no_bad','prior_bad')} for row in rows]
        entry['workers']=workers
        arms[name]=entry
    assert len({tuple(w['bank'] for w in d['workers']) for d in arms.values()})==1
    return dict(diagnostic_only=True,pilot=pilot,study=None if pilot else digest(study),
                grid=GRID,arms=arms)


if __name__=='__main__':
    torch.set_num_threads(1)
    root=Path(sys.argv[1])
    if sys.argv[2:]==['--pilot']:
        out=run(Path('.'),root)
    else:
        assert len(sys.argv)==2
        folder=root/'transport50/review'
        out=run(folder,folder/'bandSlots53',Path('bandStudy.json'))
    print(json.dumps(out,indent=2,allow_nan=False))
