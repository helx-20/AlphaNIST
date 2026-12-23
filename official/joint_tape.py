"""Replay diagnostics, retaining every lane until its own first terminal action."""
from pathlib import Path
import json
import sys

import torch
from guard import limits
from wrist_replay import apply,first,MODELS,CASES,SOURCE,BANK,digest
from five_banks import locate,source
from five_report import summarize
from search_scoring import expected


def unpack(row,h=375,n=2560):
    assert row['excluded']==0 and row['lane']==list(range(n))
    assert row['flags']==['abnormal','assembly_contact_force','oob','success','time_out']
    assert len(row['length'])==len(row['outcome'])==n
    flags=torch.tensor(row['outcome'])
    assert flags.shape==(n,5) and ((flags==0)|(flags==1)).all() and flags.any(1).all()
    fail=flags[:,:3].bool().any(1)
    ok=flags[:,3].bool()&~fail
    delay=flags[:,4].bool()&~fail&~ok
    t=torch.tensor(row['length'])
    assert t.dtype==torch.int64 and t.min()>=1 and t.max()<=h and (t[delay]==h).all()
    assert (fail.long()+ok.long()+delay.long()==1).all()
    return dict(length=t,category=fail.long()+2*delay.long(),flags=flags)


def read_case(root,key,case):
    folder=root/'jointReplay56'/key/case
    p=folder/'observations.json'
    doc=json.loads(p.read_bytes())
    assert doc['diagnostic']==case and doc['source']==SOURCE and doc['model_key']==key
    model,sha,log=locate('original',key)
    stem,it=source(key)
    bank_file=root/'fiveBanks'/'8741'/'bank.pt'
    assert digest(bank_file)==BANK
    bank=torch.load(bank_file,map_location='cpu',weights_only=True)
    original_path=root/'validation8741'/(stem+'-'+str(it)+'.json')
    original=json.loads(original_path.read_bytes())
    z=doc['observations']
    assert original['bank']==z['bank']==BANK and z['info']==bank['info']==original['info']
    assert len(z['trials'])==len(original['trials'])==8
    assert z['horizon_steps']==375 and z['quick_per_task']==4096
    summarize(z)
    cells=bank['cells'].long()
    for i,(r,q) in enumerate(zip(z['trials'],original['trials'],strict=True)):
        assert r['sha']==sha==q['sha'] and r['model']==model.name and r['factor']==.9
        assert r['seed']==8741+i and r['slots']==expected(cells,8741+i)
        assert r['tag']==(cells[torch.tensor(r['slots'])]//5).tolist()
        for field in ('seed','slots','lane','names','tag','task','initial','start_xy_z_tilt'):
            assert r[field]==q[field],(key,case,field,i)
        unpack(r)
        assert r['intervention']['case']==case
    return dict(record=digest(p),log=log,model=sha,original=digest(original_path)),z['trials']


def tape(root,key,case,r):
    p=root/'jointReplay56'/key/case/f"actions-{r['seed']}.pt"
    assert digest(p)==r['intervention']['actions']
    d=torch.load(p,map_location='cpu',weights_only=True)
    b=d['bound']
    torch.testing.assert_close(b,limits('cpu',.9),atol=1.e-6,rtol=1.e-6)
    for k in ('raw','noise'):
        assert d[k].shape==(375,2560,8) and d[k].dtype==torch.float32 and torch.isfinite(d[k]).all()
    length=torch.tensor(r['length'])
    f=first(d['raw'],length,b)
    assert f.tolist()==r['intervention']['first']
    live=torch.arange(375)[:,None]<length
    over=(d['raw'][...,:7].abs()>b).any(-1)
    assert int((live&over).sum())==r['raw_over_09_10'][0]
    d.update(unpack(r),first=f)
    return d


def prefix(a,b,case,full_repeat=False):
    """Compare executed actions strictly before either path could have changed."""
    assert torch.equal(a['bound'],b['bound'])
    torch.testing.assert_close(a['noise'],b['noise'],atol=2.e-5,rtol=1.e-5)
    left=apply(a['raw'],a['bound'],'full')
    right=apply(b['raw'],b['bound'],case)
    end=torch.minimum(a['length'],b['length'])
    if full_repeat:
        assert case=='repeat'
    for r in (() if full_repeat else (a,b)):
        end=torch.where(r['first']>0,torch.minimum(end,r['first']-1),end)
    pre=torch.arange(len(left))[:,None]<end
    diff=(left-right).abs().amax(-1).masked_fill_(~pre,0.).amax(0)
    return dict(error=diff,commands=end,noise=float((a['noise']-b['noise']).abs().max()))


def merge(parts):
    v={k:torch.cat([part[k] for part in parts]) for k in ('error','commands')}
    return dict(max_noise=max(r['noise'] for r in parts),eligible=int((v['commands']>0).sum()),
                commands=int(v['commands'].sum()),max_error=float(v['error'].max()),
                different=int((v['error']>0).sum()),over_1e5=int((v['error']>1.e-5).sum()),
                over_1e3=int((v['error']>1.e-3).sum()),over_point1=int((v['error']>.1).sum()))


def check(root,key,case):
    assert key in MODELS and case in CASES
    proof,rows=read_case(root,key,case)
    for r in rows:
        tape(root,key,case,r)
    print('J7_CHECK',key,case,proof['record'],sum(sum(v>0 for v in r['intervention']['first']) for r in rows))


if __name__=='__main__':
    check(Path(sys.argv[1]),*sys.argv[2:])
