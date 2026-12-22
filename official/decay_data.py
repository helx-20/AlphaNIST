"""Inputs for the original-host half-life comparison. Keep earlier records intact."""
import json
from pathlib import Path
import shutil
import sys

from decay_design import TABLES, OLD, grid, design, check
from search_training import pair
from state_risk import digest

STAMP='a5f66cb88df1d270e1be1813abe2e620007d7f6e6b927b2d0a9502f73db88a41'


def manifest():
    p=Path(__file__).with_name('decayDesign53.json')
    assert digest(p)==STAMP
    return json.loads(p.read_text())


def folder(root,seed):
    assert seed in TABLES
    return root/'decay53'/str(seed)


def install(source,dest,sha):
    assert digest(source)==sha
    if not dest.exists():
        with source.open('rb') as src,dest.open('xb') as dst:
            shutil.copyfileobj(src,dst)
    assert digest(dest)==sha


def prepare(root):
    data=manifest()
    assert data==json.loads(json.dumps(design(root)))
    for b in data['banks']:
        seed=b['seed']
        p=folder(root,seed)
        p.mkdir(parents=True,exist_ok=True)
        src=root/'revisit53' if seed==8741 else root/'search45'/'wave4'/str(seed)
        install(src/'bank.pt',p/'bank.pt',b['bank'])
    for key,r in data['reuse'].items():
        for ext in ('.json','-summary.json'):
            src=root/r['directory']/(r['stem']+ext)
            sha=digest(src) if ext.startswith('-') else r['record']
            install(src,folder(root,8741)/(key+ext),sha)
    return data


def new_job(root,key,seed):
    data=manifest()
    t=grid()[key]
    dest=folder(root,seed)
    b,=[k for k in data['banks'] if k['seed']==seed]
    assert seed!=8741 or key not in OLD
    assert digest(dest/'bank.pt')==b['bank']
    assert all(not (dest/(key+ext)).exists() for ext in ('.json','-summary.json'))
    report,path=check(root,key)
    if t.name!='ordinary':
        ctrl=t.control.stem
        f=Path(ctrl+'.json')
        assert digest(f)==OLD['ordinary'+str(t.first)]
        pair(json.loads(f.read_text()),report)
    assert report['model']['sha']==digest(path)
    assert all(not any(c.isspace() for c in str(x)) for x in (dest,path))
    return ' '.join(map(str,(dest,path,digest(path),b['bank'],report['log'])))


if __name__=='__main__':
    root=Path(sys.argv[1])
    if sys.argv[2:] == ['prepare']:
        d=prepare(root)
        print('DECAY_READY',STAMP,d['slots'],len(d['stems'])*len(TABLES)-len(OLD))
    else:
        assert len(sys.argv)==4
        print(new_job(root,sys.argv[2],int(sys.argv[3])))
