"""Check the public ledgers and all three families of intervals before reporting."""
import json
from pathlib import Path
import numpy as np
import cut_draw as spec
from cut_report import CODE,PROBE,TRIAL
from cut_stats import compare
from proposal_note import records,inspect as baseline
from proposal_draw import NEW,OLD,evidence
from slot_score import inference,ORDER
from stream_note import match,digest

CAPS=(16,32)
OFFSETS=(8,16,24,32)
AXES=('raw','adam')


def close(a,b):
    np.testing.assert_allclose(a,b,rtol=1.e-8,atol=1.e-9)


def terms(t):
    return np.array([t['cost'],t['raw']['total'],t['adam']['total']])


def record(r,n):
    assert 0<=r['negative']<=n
    s,a=r['total'],r['absolute']
    assert np.isfinite([s,a]).all() and 0.<=abs(s)<=a+1.e-8*max(1.,a)
    if not n:
        assert r['maximum'] is r['effective'] is r['max_share'] is None and a==0
    elif not a:
        assert r['maximum']==0 and r['effective'] is r['max_share'] is None
    else:
        assert 0<r['maximum']<=a and 0.<=r['effective']<=n+1.e-6
        close(r['maximum']/a,r['max_share'])


def grouping(overall,parts):
    assert sum(p['n'] for p in parts)==overall['n']
    close(sum(map(terms,parts)),terms(overall))
    for k in AXES:
        record(overall[k],overall['n'])
        for p in parts:
            record(p[k],p['n'])
        for key in ('negative','absolute'):
            close(sum(p[k][key] for p in parts),overall[k][key])
        close(max(p[k]['maximum'] for p in parts if p['n']),overall[k]['maximum'])


def verify_offsets(old,full,edges,release):
    n=len(full)
    assert full.shape==(n,17) and edges.shape==(n,18)
    assert np.isfinite(edges).all() and (edges[:,::3]>=0).all()
    a=old.sum(0)
    b=full.sum(0)
    den=a[1]*a[2:4]/a[0]**2
    c=b[1]/b[0]
    v=b[2:4]/b[0]
    count=b[4]
    assert min(den)>0 and c>0 and count>0
    y=edges.sum(0).reshape(2,3,3)
    for i,k in enumerate(CAPS):
        q=release[str(k)]
        f=q['full']
        total=b[11+3*i:14+3*i]
        close(terms(f),total)
        df=total[0]/count
        vf=v-total[1:]/count
        jf=(c+df)*vf
        last=np.zeros(4)
        for j in range(3):
            item=q['edge'][str(j+1)]
            g=item['cut']
            assert g['n']==f['n'] and g['cost']<=f['cost']
            close(terms(g),y[i,j])
            close(np.r_[item['D'],item['G']],y[i,j]/count)
            jc=(c+item['D'])*(v-np.array(item['G']))
            rel=(jc-jf)/den
            close(item['J'],jc)
            close(item['relative'],rel)
            rows=[item['offsets'][str(t)] for t in OFFSETS]
            grouping(f,[z['full'] for z in rows])
            grouping(g,[z['cut'] for z in rows])
            close(sum(np.asarray(z['contribution']) for z in rows),rel)
            for pos,(z,time) in enumerate(zip(rows,OFFSETS,strict=True)):
                cut=z['cut']
                full_group=z['full']
                assert 0<=z['zero']<=cut['n']==full_group['n']
                cap=time+32*j
                assert last[pos]<=cut['cost']<=min(cut['n']*cap,full_group['cost'])
                last[pos]=cut['cost']
                vals=terms(full_group)-terms(cut)
                close(np.r_[z['saved'],z['returned']],vals)
                assert z['saved']>=0.
                contribution=((c+item['D'])*vals[1:]-vf*vals[0])/(count*den)
                close(z['contribution'],contribution)
                for p,h in zip(z['impact'],contribution,strict=True):
                    record(p,cut['n'])
                    close(p['total'],h)


def counters(transport,data,column):
    assert tuple(transport['columns'])==ORDER
    assert (transport['fit'],transport['review'],transport['table'])==(spec.FIT,spec.REVIEW,spec.SLOT)
    assert transport['actual']==data['actual']==(spec.SLOT if column==1 else NEW)
    rows=np.asarray(transport['totals'])
    assert rows.shape==(288,13) and np.isfinite(rows).all()
    assert transport['reference']==data['detail']['reference']==rows[:,0].sum()
    m=np.asarray(data['measure'])
    close(rows[:,0],m[:,0])
    close(rows[:,column:column+3],m[:,1:4])
    n=transport['reference']
    sums=rows[:,1:].sum(0).reshape(4,3)
    for i,name in enumerate(ORDER):
        r=transport['diagnostic'][name]
        close(r['means'],sums[i]/n)
        close(r['cost'],sums[i,0]*sums[i,1:]/n**2)
        assert 0.<r['effective']<=n+1.e-5 and min(r['mass'],r['max_ratio'],r['max_inverse'])>0.
        if (column==1 and i==0) or (column==4 and i==1):
            close([r['mass'],r['max_ratio'],r['max_inverse'],r['effective']],[1.,1.,1.,n])
        for part,total in zip(r['terms'],sums[i],strict=True):
            record(part,n)
            close(part['total'],total)
    return rows


def verify_stats(a,b,x,ten,slot,e,stats):
    paired=inference(dict(ten=ten,slot=slot),seed=8025124)
    fresh=compare(a,b,x,slot[:,7:10],e)
    match(dict(paired=paired,**fresh),stats)
    for name,size in [('paired',12),('direct',32),('short',24)]:
        r=stats[name]
        if r['valid']:
            assert r['reps']==10000 and r['family']==size
    if stats['short']['valid'] and stats['direct']['valid']:
        for k in CAPS:
            for j in (1,2,3):
                for metric in AXES:
                    r=stats['short']['rows']
                    saved=r[f'{k}_{j}_none'][metric]['value']-r[f'{k}_{j}_full'][metric]['value']
                    close(saved,stats['direct']['rows'][f'within_{k}'][metric]['value'])


def inspect(folder):
    a,b=baseline(folder)
    x=json.loads((folder/'cut80formal.json').read_bytes())
    short=evidence(folder/'cut80pilot.json',x['trial'])
    ten=evidence(folder/'cutTen80.json',x['ten_transport'])
    assert digest(folder/'proposal76formal.json')==x['ten_report']==ten['source']
    assert b['trial']==PROBE==digest(folder/'proposal76pilot.json')
    assert digest(folder/'trial76formal.json')==TRIAL and digest(folder/'moment76both.json')==spec.GATE
    spec.accept(evidence(folder/'slotFit80.json',spec.FIT),evidence(folder/'slotReview80.json',spec.REVIEW))
    seen={k:set() for k in ('file','initial','rng')}
    for record_file in ['trial76formal','stream76formal','capacity76formal','proposal76pilot','proposal76formal']:
        for r in json.loads((folder/(record_file+'.json')).read_bytes())['records']:
            for k,values in seen.items():
                assert r[k] not in values
                values.add(r[k])
    old=np.asarray(a['measure'])
    for entry in (short,x):
        assert entry['gate']==spec.GATE and entry['decision']==TRIAL and entry['old_report']==b['old_report']
        assert (entry['deciles'],entry['slot_fit'],entry['slot_review'])==(NEW,spec.FIT,spec.REVIEW)
        m=records(entry,a,seen,entry is short,alternative=(spec.PILOT,spec.FORMAL,CODE,spec.SLOT))
        edges=np.asarray(entry['edge_rows'])
        verify_offsets(old,m,edges,entry['release'])
        assert 0.<=entry['max_copy']<1.e-5 and entry['max_forecast']<.1
        for n in CAPS:
            assert entry['release'][str(n)]['full']['n']==entry['detail']['schedules'][f'cap{n}']['n']
    t=counters(ten,b,4)
    s=counters(x['transport'],x,1)
    verify_stats(old,np.asarray(b['measure']),m,t,s,edges,x['stats'])
    return x,ten
