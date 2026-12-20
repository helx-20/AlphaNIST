"""Audit the frozen 53k comparison. Run from the experiment log directory."""
from pathlib import Path
import json
import sys
from matched import audit, compare, sha
from window_report import report


def verified(log, start):
    checkpoints=[]
    origins=[]
    for line in log.read_text().splitlines():
        fields=line.split()
        if line.startswith('CONTINUE '):
            origins.append(Path(fields[1]))
        if line.startswith('VERIFIED ') and fields[2]=='64000':
            checkpoints.append(Path(fields[1]))
    assert origins==[start] and len(checkpoints)==1
    assert checkpoints[0].name=='model_55000.pt'
    return checkpoints[0]


def stable(root, arms):
    assert arms in (['guided','split'],['guided','split','control'])
    start=Path(Path('stable.path').read_text().strip())
    baseline=json.loads(Path(__file__).with_name('baseline_progress.json').read_text())
    key='valid-53000'
    assert sha(start)==baseline['stats'][key]['sha']
    logs=[Path(arm+'StableA.log') for arm in arms]
    models=[start]+[verified(log,start) for log in logs]
    keys=[key]+[arm+'StableA-55000' for arm in arms]
    bank,stats,results,slots=audit(root,models,keys)
    assert bank==baseline['bank']
    training={arm:report(log,arm,True) for arm,log in zip(arms,logs,strict=True)}
    assert len({r['probes'][66]['sha'] for r in training.values()})==1
    names=['start']+arms
    pairs={}
    for i,name in enumerate(names):
        for j in range(i):
            a,b=(j,i) if name!='control' or j==0 else (i,j)
            pairs[names[b]+'_minus_'+names[a]]=compare(results[a],results[b],slots)
    return dict(bank=bank,stats=stats,pairs=pairs,training=training)


if __name__=='__main__':
    print(json.dumps(stable(Path(sys.argv[1]),sys.argv[2:]),indent=2,allow_nan=False))
