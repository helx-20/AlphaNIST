"""Check changes under equal-step single and dual GPU ordinary continuation."""
import json
import sys
from pathlib import Path
from ast import literal_eval
from matched import audit, compare, sha
from window_report import report


def training(log, start, ranks, mode='control', details=False):
    ticks=64000//ranks
    lines=log.read_text().splitlines()
    resolved=[x.split() for x in lines if x.startswith('CONTINUE ')]
    assert len(resolved)==ranks
    assert all(Path(x[1])==start and x[2:4]==['next','53001'] for x in resolved)
    assert len({x[5] for x in resolved})==1
    end,=[x for x in lines if x.startswith('TRAIN_END ')]
    assert int(end.split()[1])==ticks
    counts=literal_eval(end.split(' ',2)[2])
    assert counts[0]==0
    model,=[Path(x.split()[1]) for x in lines if x.startswith('VERIFIED ') and int(x.split()[2])==ticks]
    assert model.name==f'model_{53000+ticks//32}.pt'
    result=report(log,mode,stable=ranks==1,details=details)
    assert result['all']['steps']==262144000 and result['all']['done']==counts[1]
    result.update(updates=ticks//32,ranks=ranks,initial_lr=float(resolved[0][5]),solver_faults=counts[0])
    return model,result


def run(root):
    start=Path(Path('stable.path').read_text().strip())
    ref=json.loads(Path(__file__).with_name('validationStableA.json').read_text())
    assert sha(start)==ref['stats']['valid-53000']['sha']
    single,s=training(Path('controlStableA.log'),start,1)
    dual,d=training(Path('dualStableA.log'),start,2)
    assert s['initial_lr']==d['initial_lr']
    assert len({v['sha'] for obj in (s,d) for v in obj['probes'].values()})==1
    keys=['valid-53000','controlStableA-55000','dualStableA-54000']
    bank,stats,results,slots=audit(root,[start,single,dual],keys)
    assert bank==ref['bank'] and all(stats[k]==ref['stats'][k] for k in keys[:2])
    pairs={k:compare(results[i],results[j],slots) for k,i,j in
           [('single_minus_start',0,1),('dual_minus_start',0,2),('dual_minus_single',1,2)]}
    assert pairs['single_minus_start']==ref['pairs']['control_minus_start']
    return dict(bank=bank,stats=stats,pairs=pairs,single=s,dual=d)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
