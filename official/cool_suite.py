"""Measure an immediate cooldown with unchanged validation and test assignments."""
import json
from pathlib import Path
import sys
import torch

from cool_state import BASE,spec
from cool_release import location,inspect
from five_banks import BANKS
from global_suite import source as original
from grow_suite import matched,reconcile,source as extended
from grow_transfer import lookup
from long_panel import indicators
from refresh_endpoint import compare
from state_risk import digest

NAMES={'direct':'direct55','reclose':'reclose59'}


def source(root,kind):
    path,v=inspect(location(root,kind),kind)
    tag,_,_,base,e=spec(kind,1000)
    assert v['stem']==tag and v['age']==base+1000 and v['start']==e['actor'] and v['table']==e['table']
    assert path.name==f"model_{v['age']}.pt"
    return path,v


def job(root,host,name,seed):
    assert host=='original' and seed in BANKS and name in NAMES.values()
    kind,=[k for k,x in NAMES.items() if x==name]
    folder=root/'fiveBanks'/str(seed)
    assert digest(folder/'bank.pt')==BANKS[seed]
    assert not any((folder/(name+t)).exists() for t in ('.json','-summary.json'))
    path,v=source(root,kind)
    return folder,path,v['sha'],v['log'],BANKS[seed]


def streams(opened,closed):
    """Equal resets and sampled actions are reported separately from RNG equality."""
    assert opened['parent']==closed['start'] and opened['initial']==closed['initial']
    assert opened['first']==closed['first'] and opened['entropy_on']==1000 and opened['entropy_off']==0
    assert closed['entropy']==0. and closed['updates']==1000
    results=[]
    for j,(a,b) in enumerate(zip(opened['actions'],closed['actions'],strict=True)):
        assert a['seed']==b['seed']==68+j
        row=dict(seed=68+j,update=a['update']==b['update'])
        for k in ('before','after','actions'):
            assert len(a[k])==len(b[k])==32
            row[k]=[i for i in range(32) if a[k][i]!=b[k][i]]
        results.append(row)
    assert len(results)==2
    return results


def run(root,kind):
    name=NAMES[kind]
    if kind=='direct':
        order=('poolplain59','poolplain55','flowplain59')
        sources={k:original(root,k) for k in order}
    else:
        order=('growplain59','flowplain59','flowplain58')
        sources={k:original(root,k) for k in order[1:]}
        sources[order[0]]=extended(root,order[0])
    sources[name]=source(root,kind)
    age=BASE[kind]+1000
    report,panel,slots=matched(root,sources,age)
    checks={}
    for k in sorted({int(a[-2:]) for a in order if not a.startswith('grow')}):
        names=[a for a in order if a.endswith(str(k)) and not a.startswith('grow')]
        checks[str(k)]=reconcile(report,k,names)
    if kind=='reclose':
        _,v=lookup(root,'growplain',59000)
        d=json.loads((location(root,kind)/'training.json').read_bytes())
        checks['first_rollout']=streams(v,d)
        assert v['model']['sha']==report['totals']['growplain59']['sha']
    counts={m:{k:int(x.sum()) for k,x in indicators(*row).items()} for m,row in panel.items()}
    pairs={}
    for ref in order:
        comp=compare(panel,slots,ref,name)
        for k,v in comp['outcomes'].items():
            assert counts[name][k]-counts[ref][k]==v['net']
        pairs[ref]=comp
    return dict(**report,kind=kind,counts=counts,reference=order[0],candidate=name,pairs=pairs,
                bootstrap=5000,checks=checks)


if __name__=='__main__':
    torch.set_num_threads(2)
    root=Path(sys.argv[1])
    if len(sys.argv)==5:
        print(*job(root,sys.argv[2],sys.argv[3],int(sys.argv[4])))
    else:
        assert len(sys.argv)==3
        print(json.dumps(run(root,sys.argv[2]),indent=2,allow_nan=False))
