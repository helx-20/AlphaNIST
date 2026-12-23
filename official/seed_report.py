"""Score a locked phase and replay it on the mirror, including the raw outcomes.

The training host has the checkpoints, catalogs and training traces. The review
host reads the transferred logs and per-lane outcomes, with its own five banks.
The second phase is a new comparison and does not pool with the first.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from five_banks import BANKS
from five_development import five_log,summary
from five_replay import reconstruct
from fixed_five import STAMP,SEEDS,TASKS,verify
from parallel_report import check_stage,compact
from search_scoring import audit,batch,expected
from search_training import run as train
from search_trial import ONLINE,SCORED
from seed_jobs import select,key,origin,GPUS
from seed_score import effects,check_result
from seed_selection import locked
from state_risk import digest,load


def training(root,jobs,sha,phase,mirror):
    reports,paths,provenance={},{},{}
    for arm,t in jobs.items():
        gpu=GPUS[phase][arm]
        model,r=origin(t,sha,gpu)
        if not mirror:
            assert (model.parents[4]/'code.commit').read_text().strip()==sha
            assert digest(model)==r['model']['sha']
            assert r==json.loads(json.dumps(train(root/'target20',t),allow_nan=False))
        reports[arm]=r
        paths[arm]=(key(t),model)
        pre=Path('pre-'+t.stem+'.log')
        proof=Path(t.stem+'.json')
        row=compact(r)
        row.update(name=t.name,gpu=[gpu,gpu+1],training=digest(proof),launch=digest(pre))
        if t.name in (*ONLINE,*SCORED):
            side=Path(f'advantage{t.name.capitalize()}{t.first}U1000.json')
            a=json.loads(side.read_bytes())
            assert a['proof']==digest(proof) and a['model']==digest_from(row)
            assert a['name']==t.stem and [s['seed'] for s in a['sources']]==list(t.seeds)
            assert sum(s['terminals'] for s in a['sources'])==r['total']['failed']
            assert a['summary']['worker_updates']==2000
            row.update(advantages=digest(side))
        provenance[arm]=row
    for i in (1,2):
        stage=Path('stage-'+jobs[f'm{i}'].stem+'.json')
        check_stage(json.loads(stage.read_bytes()),reports[f'c{i}'],reports[f'm{i}'])
        provenance[f'm{i}']['stage']=digest(stage)
    assert len({digest_from(r) for r in provenance.values()})==4
    for field in ('seed','bank','initial'):
        assert len({v[field] for arm in ('c1','c2') for v in reports[arm]['ranks']})==4
    # The material tensors are fixed across seeds. Only catalogs and initial
    # observations are seed-specific. check_stage compares all four per worker.
    assert {v['material'] for r in reports.values() for v in r['ranks']}=={
        'aa8548a75551c1f07271e92321e2cb23d7df32fbbff0955ee920ea97cc5ef679'}
    return provenance,paths


def digest_from(row):
    return row['model']['sha']


def replay_bank(root,seed,paths,sources):
    # No host path, checkpoint file or counts from the primary score are needed.
    path=root/'fiveBanks'/str(seed)/'bank.pt'
    assert digest(path)==BANKS[seed]
    bank=load(path)
    cells=bank['cells'].long()
    indexes=[expected(cells,seed+i) for i in range(8)]
    tags=(cells[torch.tensor(indexes)]//5).tolist()
    slots=batch(indexes)
    folder=Path('fiveBanks')/str(seed)
    rows,ys,signature={},{},None
    for arm,(name,model) in paths.items():
        assert model.name=='model_54000.pt'
        stamp=digest(folder/(name+'.json'))
        rows[arm],ys[arm],sign=reconstruct(folder,name,bank,seed,stamp,digest_from(sources[arm]),indexes,tags)
        if signature is None:
            signature=sign
        assert sign==signature
    entry=dict(seed=seed,bank=BANKS[seed],initial=[r[0] for r in signature],
               slots=[len(np.unique(x)) for x in slots],models=rows)
    return entry,ys,slots


def assemble(seed,folder,paths,training,entry):
    assert entry['seed']==seed and entry['bank']==BANKS[seed]
    logs={}
    for arm,(name,path) in paths.items():
        source=training[arm]
        row=entry['models'][arm]
        assert row['sha']==digest_from(source)
        meta=five_log('eight',name,seed,row,path,source['log'],folder)
        gpu=source['gpu'][SEEDS.index(seed)%2]
        assert meta['gpu']==gpu
        begin,=[v for v in Path(f'five-{name}-{seed}.log').read_text().splitlines()
                if v.startswith('EVAL_START ')]
        assert begin.startswith(f'EVAL_START {gpu} NVIDIA GeForce RTX 4090 D,')
        logs[arm]=meta
    return dict(**entry,logs=logs)


def score(root,ledger,stamp,phase,*,previous=None,mirror=False):
    assert (previous is None)==(phase==1)
    recipe,sha,jobs=select(ledger,phase)
    trained,paths=training(root,jobs,sha,phase,mirror)
    assert set(paths)==set(trained)==set(GPUS[phase])
    entries,all_y,all_slots=[],[],[]
    for seed in SEEDS:
        folder=(Path('.') if mirror else root)/'fiveBanks'/str(seed)
        if mirror:
            r,y,sl=replay_bank(root,seed,paths,trained)
        else:
            r,y,sl=audit(folder,seed,paths)
        entries.append(assemble(seed,folder,paths,trained,r))
        all_y.append(y)
        all_slots.append(sl)
    ys={a:np.stack([y[a] for y in all_y]) for a in jobs}
    slots=np.stack(all_slots)
    result=summary(entries,list(jobs))
    report=dict(phase=phase,machine='eight',selection=stamp,winner=ledger['winner'],
                previous=previous,recipe=recipe,commit=sha,order=list(jobs),tasks=list(TASKS),
                manifest=STAMP,slots=37530,trials=102400,training=trained,totals=result,records=entries)
    verify(report)
    dev={r['sha'] for r in [*ledger['controls'].values(),*ledger['ordered']]}
    assert not dev.intersection(v['sha'] for v in result.values())
    report['effects']=effects(ys,slots)
    check_result(report['effects'],result,ys,slots)
    return report


def disjoint(first,next_phase):
    assert first['phase']==1 and next_phase['phase']==2
    assert first['effects']['passed'] is True
    for k in ('selection','winner','recipe','commit','order','tasks','manifest','machine'):
        assert first[k]==next_phase[k]
    for kind in ('seed','bank','initial'):
        assert len({r[kind] for d in (first,next_phase) for k in ('c1','c2')
                    for r in d['training'][k]['ranks']})==8
    for key in ('log','training','stem'):
        assert len({r[key] for d in (first,next_phase) for r in d['training'].values()})==8
    assert len({r['sha'] for d in (first,next_phase) for r in d['totals'].values()})==8
    assert len({r['record'] for d in (first,next_phase) for v in d['records']
                for r in v['models'].values()})==40


def previous_phase(root,ledger,stamp,previous,mirror):
    p=Path('seedReview1.json')
    assert digest(p)==previous
    r=json.loads(p.read_bytes())
    assert r==score(root,ledger,stamp,1,mirror=mirror)
    assert r['effects']['passed'] is True
    return r


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('selection',type=Path)
    parser.add_argument('stamp')
    parser.add_argument('phase',type=int,choices=(1,2))
    parser.add_argument('--previous')
    parser.add_argument('--mode',choices=('write','audit','mirror','release'),required=True)
    args=parser.parse_args()
    torch.set_num_threads(2)
    ledger=locked(args.selection,args.stamp)
    mirror=args.mode=='mirror'
    if args.phase==2:
        first=previous_phase(args.root,ledger,args.stamp,args.previous,mirror)
        if args.mode=='release':
            print('SEED_REPEAT_READY',args.stamp,args.previous,ledger['winner'])
            return
    else:
        assert args.previous is None and args.mode!='release'
    r=score(args.root,ledger,args.stamp,args.phase,previous=args.previous,mirror=mirror)
    if args.phase==2:
        disjoint(first,r)
    p=Path(f'seedReview{args.phase}.json')
    if args.mode=='write':
        with p.open('x') as f:
            json.dump(r,f,indent=2,allow_nan=False)
            f.write('\n')
    assert json.loads(p.read_bytes())==r
    e=r['effects']
    print('SEED_PHASE_OK',args.phase,digest(p),r['winner'],[v['net'] for v in e['pairs']],
          e['contrasts']['pooled']['macro'],e['passed'])


if __name__=='__main__':
    main()
