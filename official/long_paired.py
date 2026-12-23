"""Reconstruct long-run outcomes on the review host and estimate registered contrasts."""
import json
from pathlib import Path
import sys
import numpy as np
import torch

from development_pairs import estimate
from five_banks import BANKS,BASE,OLD,EIGHT
from five_development import summary
from five_replay import reconstruct
from fixed_five import SEEDS,TASKS,STAMP,verify
from long_panel import indicators
from long_suite import ARMS,TAIL,ROLL_KEYS,PLAIN_KEYS,BONUS_KEYS,ROLL,WEAKLONG,original,run as suite
from refresh_endpoint import support
from search_scoring import batch,expected
from slowdown import outcomes,transition
from state_risk import digest,load


def age(key):
    if key in ('ordinary','weaklong'):
        return 54
    if key in TAIL:
        return 59
    assert key in ROLL_KEYS+PLAIN_KEYS+BONUS_KEYS
    return int(key[-2:])


def paths(root,experiment,key,seed):
    if experiment=='rolling':
        assert key in ARMS[experiment][1]
        if key=='ordinary' and seed==8741:
            return root/'transport50/review/revisit53','SearchOrdinaryS66U1000'
        where={'ordinary':'develop9','weaklong':'develop17'}.get(key,'rolling61')
        return root/'transport50/review'/where/'fiveBanks'/str(seed),key
    return original(root,seed,key)


def validate_rolling(root,results):
    home=root/'transport50/review'
    review=home/'rolling61'
    dev=json.loads((home/'develop17/develop17.json').read_bytes())
    verify(dev)
    assert results['totals']['weaklong']['sha']==WEAKLONG and results['totals']['ordinary']['sha']==EIGHT
    for name in ('weaklong','ordinary'):
        assert results['totals'][name]==dev['totals'][name]
        for x,y in zip(results['records'],dev['records'],strict=True):
            assert x['models'][name]==y['models'][name]
            assert x['logs'].get(name)==y['logs'].get(name)
            assert {k:x[k] for k in ('bank','initial','seed','slots')}=={k:y[k] for k in ('bank','initial','seed','slots')}
    p=review/(ROLL+'.json')
    r=json.loads(p.read_bytes())
    check=json.loads((review/'rollingAudit6000.json').read_bytes())
    assert check['proof']==digest(p) and check['total']==r['total']
    assert check['advantage']==digest(review/'advantageRolling66U6000.json')
    assert r['stem']==ROLL and r['log']==digest(review/(ROLL+'.log'))
    assert r['start']==BASE and r['updates']==6000 and r['total']['steps']==1572864000
    assert r['entropy']==.006 and not r['solver_faults'] and r['name']=='rolling'
    assert (r['slot_prior'],r['half_life_updates'],r['rank_by'],r['proposal_mix'])==(8,900,'any',.5)
    weak=json.loads((home/'SearchWeaklongS66U1000.json').read_bytes())
    assert weak['model']['sha']==WEAKLONG and r['initial_lr']==weak['initial_lr']
    for a,b in zip(r['ranks'],weak['ranks'],strict=True):
        assert all(a[k]==b[k] for k in ('seed','bank','material','initial'))
    assert [m['updates'] for m in r['trace']]==list(range(200,6001,200))
    for key,m in zip(ROLL_KEYS,r['trace'][4::5],strict=True):
        assert (age(key)-53)*1000==m['updates']
        assert results['training'][key]==dict(sha=m['sha'],log=r['log'])
        assert m['sha']==results['totals'][key]['sha']
    assert check['model']==r['model']['sha']==results['totals']['rolling59']['sha']
    return digest(review/'rollingAudit6000.json')


def recover(root,results,experiment):
    verify(results)
    machine,order=ARMS[experiment]
    assert (results['experiment'],results['machine'],results['order'])==(experiment,machine,order)
    assert results['totals']==summary(results['records'],order)
    values={m:[] for m in order}
    indices=[]
    for b,seed in enumerate(SEEDS):
        bank_path=root/'fiveBanks'/str(seed)/'bank.pt'
        assert digest(bank_path)==BANKS[seed]
        bank=load(bank_path)
        cells=bank['cells'].long()
        ids=[expected(cells,seed+i) for i in range(8)]
        tags=(cells[torch.tensor(ids)]//5).tolist()
        indices.append(batch(ids))
        signature=None
        entry=results['records'][b]
        for key in order:
            folder,label=paths(root,experiment,key,seed)
            row=entry['models'][key]
            raw=folder/(label+'.json')
            item,binary,sign=reconstruct(folder,label,bank,seed,row['record'],row['sha'],ids,tags,
                                         iteration=1000*age(key))
            assert item==row and row['sha']==results['training'][key]['sha']
            if key in entry['logs']:
                meta=entry['logs'][key]
                assert digest(folder/(label+'-summary.json'))==meta['summary']
                log=Path(f'five-{key}-{seed}.log')
                if experiment=='rolling' and key in ROLL_KEYS:
                    log=root/'transport50/review/rolling61'/log
                if experiment!='rolling' or key in ROLL_KEYS:
                    assert digest(log)==meta['log']
            if signature is None:
                signature=sign
            assert sign==signature and [r[0] for r in sign]==entry['initial']
            for _,task,names in sign:
                assert task==[names.index(t) for t in TASKS for _ in range(512)]
            trials=json.loads(raw.read_bytes())['trials']
            length=np.asarray([t['length'] for t in trials])
            label,_=outcomes(np.asarray([t['outcome'] for t in trials]),length)
            y,t=batch(label),batch(length)
            assert np.array_equal(y==0,binary)
            for cut in (100,200,350,375):
                assert ((y==0)&(t<=cut)).sum(1).tolist()==row['completed_by'][str(cut)]
            values[key].append(np.stack((y,t)))
    sl=np.stack(indices)
    assert sl.shape==(5,5,4096) and sum(len(np.unique(v)) for b in sl for v in b)==37530
    return {m:np.stack(rows,axis=1) for m,rows in values.items()},sl


def plan(experiment):
    if experiment=='rolling':
        return [('rolling59','rolling54'),('rolling54','weaklong'),('rolling59','weaklong'),
                ('rolling54','ordinary'),('rolling59','ordinary'),
                *[(k,'rolling54') for k in ROLL_KEYS[1:-1]],
                *list(zip(ROLL_KEYS[2:],ROLL_KEYS[1:-1],strict=True))]
    if experiment=='entropy':
        return [('bonus59','plain59'),('bonus59','ordinary'),('plain59','ordinary'),
                *list(zip(BONUS_KEYS[:-1],PLAIN_KEYS[:-1],strict=True)),
                *[(k,'ordinary') for k in BONUS_KEYS[:-1]]]
    assert experiment=='tail'
    return [('endzero','endbonus'),*[(k,b) for k in TAIL for b in ('ordinary','bonus58','bonus59')]]


def conclusions(experiment,pairs):
    if experiment=='entropy':
        d=pairs['bonus59_minus_plain59']['outcomes']
        faster=d['by100']['macro']['interval'][0]>0
        fewer=d['timeout']['macro']['interval'][1]<0
        return dict(by100_positive=faster,timeout_negative=fewer,slowing_mitigated=faster and fewer,
                    clean_over_start=pairs['bonus59_minus_ordinary']['outcomes']['clean']['net']>0)
    if experiment=='rolling':
        prefix=[(k,p) for k,p in zip(ROLL_KEYS[1:],ROLL_KEYS[:-1],strict=True)]
        seq=[pairs[m+'_minus_'+b]['outcomes']['clean']['net'] for m,b in prefix]
        return dict(steps=seq,strictly_increasing=min(seq)>0,final_over_self54=sum(seq)>0,
                    final_over_weaklong=pairs['rolling59_minus_weaklong']['outcomes']['clean']['net']>0)
    assert experiment=='tail'
    return dict(endzero_over_bonus=pairs['endzero_minus_endbonus']['outcomes']['clean']['net']>0)


def paired(panel,sl,experiment,reps=5000):
    assert set(panel)==set(ARMS[experiment][1])
    metrics=('clean','safety','timeout','by100')
    counts={}
    data={}
    for m,(y,t) in panel.items():
        assert y.shape==t.shape==sl.shape
        idx=indicators(y,t)
        counts[m]={k:int(v.sum()) for k,v in idx.items()}
        for k in metrics:
            data[m+'_'+k]=idx[k]
    requests=plan(experiment)
    assert len(requests)==len(set(requests))
    def key(m,b):
        return m+'_minus_'+b
    formulas={key(m,b)+'_'+k:{m+'_'+k:1,b+'_'+k:-1} for m,b in requests for k in metrics}
    est=estimate(data,sl,formulas,reps=reps)
    output={}
    for m,b in requests:
        out={k:est[key(m,b)+'_'+k] for k in metrics}
        assert all(out[k]['net']==counts[m][k]-counts[b][k] for k in metrics)
        assert sum(out[k]['net'] for k in metrics[:3])==0
        left,right=panel[b][0],panel[m][0]
        mat=transition(left,right)
        s=support(left,right,sl)
        assert out['clean']['net']==s['net']
        assert out['clean']['won']==mat[1][0]+mat[2][0] and out['clean']['lost']==sum(mat[0][1:])
        output[key(m,b)]=dict(reference=b,candidate=m,outcomes=out,transition=mat,slots=s)
    dec=conclusions(experiment,output)
    primary=key(*requests[0])
    if experiment=='rolling':
        assert sum(dec['steps'])==output[primary]['outcomes']['clean']['net']
    return dict(counts=counts,primary=primary,classes=['clean','safety','timeout'],pairs=output,checks=dec)


def run(root,experiment):
    if experiment=='rolling':
        path=root/'transport50/review/rolling61/rollingSuite61.json'
    else:
        path=Path(experiment+'Suite60.json')
    report=json.loads(path.read_bytes())
    if experiment=='rolling':
        proof=validate_rolling(root,report)
    else:
        assert report==suite(root,experiment) and report['totals']['ordinary']['sha']==OLD
        p=Path('entropyPair5000.json' if experiment=='entropy' else 'tailPair1000.json')
        meta=json.loads(p.read_bytes())
        assert meta['final_models']==[report['totals'][k]['sha'] for k in (
            ('plain59','bonus59') if experiment=='entropy' else ('endzero','endbonus'))]
        proof=digest(p)
    values,sl=recover(root,report,experiment)
    data=paired(values,sl,experiment)
    assert all(d['clean']==report['totals'][k]['success'] for k,d in data['counts'].items())
    return dict(experiment=experiment,manifest=STAMP,tasks=list(TASKS),banks=list(SEEDS),
                trials=sl.size,training=proof,evaluation=digest(path),**data)


if __name__=='__main__':
    torch.set_num_threads(2)
    assert len(sys.argv)==3
    print(json.dumps(run(Path(sys.argv[1]),sys.argv[2]),indent=2,allow_nan=False))
