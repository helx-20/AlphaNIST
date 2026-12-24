"""Check which new top lists have observed suffixes under a previous selection rule."""
import sys
from pathlib import Path
import torch
import json

from cycle_factor import columns,select,RULES
from cycle_fit import PREFIX,read
from freeze_report import sha
from fork_head_report import CODE,check_panel
from fork_fit import PIN


def run(root,proof,centers):
    assert sha(proof)=='92106e930595e37be272a44ba4641b034da984e1934691cb51c0a77019846d45'
    prev=json.loads(proof.read_bytes())
    assert prev['source']==CODE and sha(centers)==prev['fit']==PIN and prev['batches']==64
    prior=torch.load(centers,weights_only=True,map_location='cpu')
    rows=[]
    for r in prev['raw']:
        i,j=r['index'],r['rank']
        assert 4000<=i<4064 and j in (0,1)
        job=root/('FzJudge'+('First' if i<4032 else 'Second')+'fz10')
        folder=job/PREFIX
        assert sha(job/'freeze.sha')==CODE
        row,h=read(folder,i,j,'judge')
        file=folder/f'fit-{i}-{j}.pt'
        assert h==r['sha'] and sha(file)==r['file']==row['file']
        info=torch.load(file,weights_only=True,map_location='cpu')
        _,x=check_panel(row,info,prior['tables'],False)
        p=info['panel']
        score=columns(p['origin'],p['y'])
        selected=select(p['order'],p['active'],score,p['estimate'])
        old=info['src']
        assert torch.equal(selected.source[selected.use[:,4]],old[torch.tensor(x[:,9],dtype=torch.bool)])
        assert torch.equal(selected.source[selected.use[:,0]],old[torch.tensor(x[:,8],dtype=torch.bool)])
        observed=torch.isin(selected.source,old)
        missing=(selected.use&~observed[:,None]).sum(0)
        rows.append((row['at'],int(selected.use[:,0].sum()),missing))
    result={}
    for age in (32,64,96,128,None):
        z=[r for r in rows if not age or age==r[0]]
        assert len(z)==(32 if age else 128)
        total=sum(y[1] for y in z)
        lost=sum(y[2] for y in z).tolist()
        result[str(age or 'all')]=dict(wanted=total,missing=dict(zip(RULES,lost,strict=True)))
        assert lost[0]==lost[4]==0
    return dict(original=sha(proof),counts=result)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2))
