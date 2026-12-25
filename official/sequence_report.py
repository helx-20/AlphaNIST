"""Bind independent sequence pilots and collection groups. Hashes include all four candidate lists."""
from pathlib import Path
import json,sys
import numpy as np
import torch
from cycle_fit import read,PREFIX
from early_report import CODE as EARLY,FITTED,FIT_LOG,FIRST,PIN,load_frozen,POLICY,LAW,NETS,RISK,sha
from sequence_schedule import PLANS,POP,phases,early_choice
from sequence_evidence import inspect,vector
from sequence_stats import aggregate,summarize

CODE='4ccffb47c45c54819c67ade5cfc0e0ff8bb73e4cadaa6d12f78edce6bb1191cc'
FORMAL=(('First',10000),('Second',10128),('Third',10256))


def gate(d):
    assert d['mode']=='formal' and d['count']==512 and d['version']==EARLY
    assert (d['policy'],d['table'],d['risk'],d['head'],d['center'])==(POLICY,LAW,RISK,FITTED,PIN)
    assert len(d['records'])==len({x['rng'] for x in d['records']})==1024
    return early_choice(d['stats'])


def locate(jobs,label,n):
    tag='FzJudge'+label+'fz19'
    job=jobs/tag
    log=jobs.parent/'NIST-official'
    assert sha(job/'freeze.sha')==CODE and (log/(tag+'.out')).read_text().endswith('DONE\n')
    text=(log/(tag+'.log')).read_text()
    assert text.count('FROZEN_END ')==2 and text.count('FROZEN_BLOCK ')==2*n and 'SOLVER_FAULT' not in text
    cards=[(g,g+1) for g in range(0,8,2) if f'HOST_RUN {tag} {g} {g+1} 2b21af59b17d7dd645db68b61eb457d396cfbf9f ' in text]
    assert len(cards)==1
    root=job/PREFIX
    for pattern in ['fit-*.pt','block-*.json']:
        assert len(list(root.glob(pattern)))==2*n
    return root,cards[0]


def run(jobs,centers,head,receipt,prior,mode):
    assert mode in ('pilot','formal') and sha(centers)==PIN and sha(prior)==FIRST and sha(receipt)==FIT_LOG
    center=torch.load(centers,map_location='cpu',weights_only=True)
    ptr=json.loads(receipt.read_bytes())
    parent=json.loads(prior.read_bytes())
    assert parent['head']==ptr['fit']==FITTED and parent['receipt']==FIT_LOG
    fixed=load_frozen(head,FITTED,'cpu')
    assert (fixed['actor'],fixed['law'],fixed['risk'],fixed['nets'],fixed['pin'])==(POLICY,LAW,RISK,NETS,PIN)
    seen={r['random'] for r in center['raw']}|{r['random'] for r in parent['raw']}|{r['rng'] for r in ptr['rows']}
    assert len(seen)==288
    pilot=mode=='pilot'
    count=4 if pilot else 128
    parts=[('Pilot',10900)] if pilot else FORMAL
    if pilot:
        decision='0'*64
        early=8
    else:
        source=prior.parent/'early76formal.json'
        decision=sha(source)
        d=json.loads(source.read_bytes())
        early=gate(d)
        seen.update(x['rng'] for x in d['records'])
        assert len(seen)==1312
        pilot_path=prior.parent/'sequence76pilot.json'
        trial=json.loads(pilot_path.read_bytes())
        assert trial['mode']=='pilot' and trial['version']==CODE and trial['count']==4
        seen.update(x['rng'] for x in trial['records'])
        assert len(seen)==1320
    units=[]
    proof=[]
    records=[]
    blocks=[]
    for part,start in parts:
        root,cards=locate(jobs,part,count)
        for i in range(start,start+count):
            pair=[]
            for rank in (0,1):
                r,h=read(root,i,rank,'judge')
                assert r['calibration']==PIN and r['material']==center['material'][rank]
                assert r['head']==FITTED and r['random'] not in seen
                assert r['decision']==decision
                seen.add(r['random'])
                p=root/f'fit-{i}-{rank}.pt'
                assert sha(p)==r['file']
                f=torch.load(p,map_location='cpu',weights_only=True)
                unit=inspect(r,f,early,pilot)
                pair.append(vector(unit))
                units.append(unit)
                proof.extend(e['full_relative'] for e in r['proof'])
                records.append(dict(index=i,rank=rank,gpu=cards[rank],sha=h,file=r['file'],rng=r['random'],
                                    counts=r['counts'],union=r['union'],candidates=POP))
            blocks.append(np.mean(pair,0))
    x=np.stack(blocks)
    assert len(units)==len(records)==2*len(blocks)==(8 if pilot else 768)
    assert bool(proof)==pilot
    detail=aggregate(units,early)
    assert detail['openings']==len(records)*POP
    assert detail['union']==sum(r['union'] for r in records)
    np.testing.assert_allclose(x.mean(0),detail['mean'],rtol=1.e-9,atol=1.e-10)
    stat=None if pilot else summarize(x.reshape(3,128,-1))
    return dict(mode=mode,count=len(x),arms=list(PLANS[:3 if early else 2]),early=early,times=list(phases(early)),
                decision=decision,version=CODE,policy=POLICY,center=PIN,head=FITTED,risk=RISK,table=LAW,
                fit=FIT_LOG,nets=NETS,prior=FIRST,max_gap=max(proof,default=None),detail=detail,
                stats=stat,measure=x.tolist(),records=records)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(*map(Path,sys.argv[1:-1]),sys.argv[-1]),indent=1,allow_nan=False))
