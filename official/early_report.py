"""Bind all early blocks and independently reconstruct the analysis population."""
from pathlib import Path
import json,sys
import numpy as np
import torch
from cycle_fit import read,PREFIX
from cycle_rule import FULL,REF,POP
from early_choice import AGES,RULES,PRICE
from early_evidence import TASKS,CREDIT,inspect
from early_stats import analyze,cohort,vector,WIDTH
from factor_report import FIRST
from fork_fit import PIN
from fork_head import load_frozen
from freeze_report import POLICY,LAW,NETS,RISK,sha

CODE='4a5cf58752037ef11c53552286c2cd4918a3302b3e3b0276095fce95a67c3bf6'
FITTED='5406e5f6c51e495ad84f4f2f44bd293fb864b4ebdfaddc02a57ede61c95bf605'
FIT_LOG='54c4c339c75a06f5df4412478c61e025d7377406480b848444f830a98dc5b782'
FORMAL=(('First',9000),('Second',9128),('Third',9256),('Fourth',9384))


def locate(jobs,label,n):
    tag='FzJudge'+label+'fz18'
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
    parts=[('Pilot',9900)] if pilot else FORMAL
    proof=[]
    records=[]
    groups={age:[] for age in AGES}
    blocks=[]
    for part,start in parts:
        root,cards=locate(jobs,part,count)
        assert start%4==0
        for i in range(start,start+count):
            pair=[]
            for rank in (0,1):
                r,h=read(root,i,rank,'judge')
                assert r['calibration']==PIN and r['material']==center['material'][rank]
                assert r['head']==FITTED and r['random'] not in seen
                seen.add(r['random'])
                p=root/f'fit-{i}-{rank}.pt'
                assert sha(p)==r['file']
                f=torch.load(p,map_location='cpu',weights_only=True)
                unit=inspect(r,f,pilot)
                pair.append(vector(unit))
                groups[r['at']].append(unit)
                proof.extend(e['full_relative'] for e in r['proof'])
                records.append(dict(index=i,age=r['at'],rank=rank,gpu=cards[rank],sha=h,file=r['file'],rng=r['random'],
                                    eligible=r['eligible'],union=len(r['forks']),gae=f['gae_gap'],prefix=f.get('prefix_gap')))
            blocks.append(np.mean(pair,0))
    assert len(seen)==288+2*len(blocks) and len(records)==2*len(blocks)
    assert len(blocks)==(4 if pilot else 512)
    assert bool(proof)==pilot
    x=np.stack(blocks)
    measures={}
    for j,t in enumerate(AGES):
        v=measures[str(t)]=cohort(groups[t])
        a=x[j::4].mean(0)
        assert v['openings']==len(groups[t])*POP and v['union']==sum(r['union'] for r in records if r['age']==t)
        np.testing.assert_allclose(a[:4],v['base'])
        for k,m in enumerate(RULES):
            g=v['rules'][m]
            np.testing.assert_allclose(a[4+12*k:16+12*k],np.r_[g['d'],g['raw'],g['adam'],g['binary']]/v['openings'],
                                       atol=1.e-9,rtol=1.e-9)
    prefix=[r['prefix'] for r in records if r['prefix'] is not None]
    errors=dict(prefix=max(prefix,default=None),probe=max(proof,default=None),gae=max(v['gae'] for v in records))
    if not pilot:
        stat=analyze(x.reshape(4,32,4,WIDTH).transpose(0,2,1,3))
        np.testing.assert_allclose(stat['means'],x.reshape(128,4,WIDTH).mean(0),atol=1.e-10,rtol=1.e-9)
    else:
        stat=None
    return dict(mode=mode,count=len(x),rules=list(RULES),tasks=list(TASKS),age=list(AGES),columns=list(CREDIT),
                price=PRICE,version=CODE,policy=POLICY,center=PIN,head=FITTED,fit=FIT_LOG,prior=FIRST,
                table=LAW,risk=RISK,nets=NETS,errors=errors,by_age=measures,stats=stat,measure=x.tolist(),records=records)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(*map(Path,sys.argv[1:-1]),sys.argv[-1]),indent=1,allow_nan=False))
