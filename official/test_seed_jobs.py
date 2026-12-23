"""Check every recipe, device placement and the independent-repeat boundaries."""
from copy import deepcopy
import re
import torch
from pathlib import Path
from tempfile import TemporaryDirectory
from test_parallel_start import exercise
from test_seed_selection import reject
from seed_selection import STARTS,WAVES
from five_development import ORDERS
from search_trial import Trial,ONLINE,SCORED,TUNED
from seed_jobs import select,key,PINS,GPUS
from seed_report import disjoint


def fixture(phase):
    r=dict(phase=phase,effects=dict(passed=True),training={},totals={},records=[],
           selection='selection',winner='band',recipe='Band',commit=PINS[9][1],
           order=list(GPUS[phase]),tasks=['example'],manifest='fixed',machine='eight')
    for arm in r['order']:
        p=str(phase)+arm
        ranks=[dict(seed=x,bank=f'b{x}',initial=f'i{x}') for x in
               range(STARTS[phase-1][int(arm[1])-1],STARTS[phase-1][int(arm[1])-1]+2)]
        r['training'][arm]=dict(stem=p,log=p,training=p,ranks=ranks)
        r['totals'][arm]=dict(sha=p)
    r['records']=[dict(models={arm:dict(record=str(phase)+str(s)+arm) for arm in r['order']}) for s in range(5)]
    return r


def check_all():
    assert list(PINS)==list(WAVES)
    seen=set()
    for wave in WAVES:
        for m in ORDERS[wave]:
            assert m in (*ONLINE,*SCORED,*TUNED) and m not in seen
            seen.add(m)
            ledger=dict(winner=m,ordered=[dict(method=m,net=1,wave=wave)])
            for phase in (1,2):
                recipe,sha,jobs=select(ledger,phase)
                assert (recipe,sha)==PINS[wave] and re.fullmatch('[a-f0-9]{40}',sha)
                assert list(jobs)==list(GPUS[phase])
                assert len({key(t) for t in jobs.values()})==4
                assert set(GPUS[phase].values())=={0,2,4,6}
                for i,f in enumerate(STARTS[phase-1],1):
                    a,b=jobs[f'c{i}'],jobs[f'm{i}']
                    assert a==b.control and b==Trial(m,f,1000) and a.first!=66
                    assert a.reference(Path('r'))==b.reference(Path('r'))==a.folder(Path('r'))
                assert GPUS[phase]['c1']+GPUS[phase]['c2']==GPUS[phase]['m1']+GPUS[phase]['m2']==6
            reject(lambda:select(ledger,3))
            reject(lambda:select(dict(ledger,winner=None),1))
    assert len(seen)==48
    reject(lambda:key(Trial('ordinary',66,1000)))


def check_repeat():
    first,second=fixture(1),fixture(2)
    disjoint(first,second)
    for edit in (lambda a,b:a['effects'].update(passed=False),
                 lambda a,b:b.update(winner='bandtotal'),
                 lambda a,b:b.update(commit=PINS[10][1]),
                 lambda a,b:b['totals'].update(c1=a['totals']['m1']),
                 lambda a,b:b['training']['c2']['ranks'][1].update(bank=a['training']['c1']['ranks'][0]['bank']),
                 lambda a,b:b['records'][0]['models']['m2'].update(record=a['records'][1]['models']['c1']['record'])):
        x,y=deepcopy(first),deepcopy(second)
        edit(x,y)
        reject(lambda:disjoint(x,y))


if __name__=='__main__':
    torch.set_num_threads(1)
    check_all()
    check_repeat()
    with TemporaryDirectory() as root:
        for name in ('latehazard','lowplug','protectret','bandstrata','latetask'):
            exercise(Path(root)/name,Trial(name,142,1000))
    print('SEED_JOBS_OK')
