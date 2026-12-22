"""Bind each frozen-policy diagnostic to the original catalog, fold and training log."""
from pathlib import Path
import json

from drift_plan import CLOCK,COPIES,COUNT,FIELDS,HORIZON,LANES,ROUNDS,RULES,SEED,SELECT,WARM
from five import TASKS
from fork_panel import FLAGS
from joint_compare import verified
from light_report import checkpoint
from search_trial import START,SAFETY,Trial
from state_risk import digest,load


LOCK='3ca25cb167822a512ee925a7e86708a31da82e101787ab26549780c2e63bb047'
ENV_SEED=512500
COLUMNS=('ticket','slot','age','done','failed','safety')
NETWORKS=('StableCause20','StableEqual20')


def bindings(root,it):
    here=Path(__file__).parent
    old=json.loads((here/'branchGate53.json').read_text())['config']
    assert it in (53000,54000,59000) and old['sha']==START
    assert old['seed']==ENV_SEED and old['run_seed']==SEED and old['score_sha']['equal']==SAFETY
    assert (old['n'],old['period'],old['warmup'],old['count'],old['rounds'],old['copies'],
            old['horizon'])==(LANES,CLOCK,WARM,COUNT,ROUNDS,COPIES,HORIZON)
    panel=root/'balanced20/forkMain/panel.pt'
    assert digest(panel)==old['reference_panel']
    prefix=root/'rollouts'
    networks=[prefix/(v+'.pt') for v in NETWORKS]
    parent=prefix/'StableScale20.pt'
    assert [digest(p) for p in networks]==[old['score_sha'][k] for k in ('safety','equal')]
    assert digest(parent)==old['classifier'] and load(parent)['summary']['sha']==START
    lock=root/'search45/wave1/choice.json'
    assert digest(lock)==digest(here/'choice45.json')==LOCK
    plan=json.loads(lock.read_text())
    assert plan['method']=='mean' and plan['entropy']==0. and plan['updates']==1000
    assert digest(here/'searchScreen.json')==plan['screen']
    screen=json.loads((here/'searchScreen.json').read_text())['training']['mean']
    if it==53000:
        model=Path(Path('stable.path').read_text().strip())
        assert digest(model)==START
    else:
        trial=Trial('mean',66,1000) if it==54000 else Trial('mean',68,5000,1000)
        log=Path(trial.stem+'.log')
        model=verified(log,it,offset=trial.offset)
        proof=checkpoint(model,it-53000,0.)
        if it==54000:
            assert proof==screen['model'] and digest(log)==screen['log']
        else:
            record=json.loads(Path('extensionTraining.json').read_text())
            assert record['method']=='mean' and record['lock']==LOCK and record['smoke']['passed']
            stage=record['training']['mean']['stage']
            assert stage['start']==screen['model']['sha'] and stage['model']==proof
            assert stage['log']==digest(log) and stage['solver_faults']==0
    assert model.name==f'model_{it}.pt'
    cfg=dict(it=it,sha=digest(model),score_sha=old['score_sha'],panel=old['reference_panel'],
             n=LANES,period=CLOCK,warmup=WARM,rounds=ROUNDS,count=COUNT,copies=COPIES,
             horizon=HORIZON,cap=0.,tasks=list(TASKS),flags=list(FLAGS),lock=LOCK,
             env_seed=ENV_SEED,seed=SEED,selection_seed=SELECT,draw_seed=SEED+27000,
             actor_seed=SEED+24000,replay_seed=SEED+46000,columns=list(COLUMNS),
             networks=list(NETWORKS),rules=list(RULES),fields=list(FIELDS))
    return cfg,model,panel,parent,networks
