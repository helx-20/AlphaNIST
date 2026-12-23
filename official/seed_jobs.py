"""Pin the original recipe for both arms, with one new reset catalog per worker."""
import json
from pathlib import Path
import sys

from five_banks import BANKS, BASE
from fixed_five import SEEDS
from joint_compare import verified
from parallel_report import provenance
from search_trial import Trial
from seed_selection import STARTS,locked
from state_risk import digest

PINS={
    9:('Band','55d009d8667f1bb11af717b49e2d1e871a511257'),
    10:('Joint','bcf0f28417759b2c7ff25cf47bbc906c73d8eb80'),
    11:('Cap','27ad9080a90c965b448ec0b3804697f6197c849e'),
    12:('Tilt','bd0828b2b0e9b311d5621b33e8a8b1c44bd677ad'),
    13:('Timed','4791c1fbb2a33081a36a3a56c005e1316102f22b'),
    14:('Retain','25a996134f8137aba07efabd169d416196b00bf1'),
    15:('Protect','d54c0b8e42dcb58697281ed61bba7f6a0690f8c2'),
    16:('Strata','861a517c689aabfcbb70098de85326090c7b0250'),
    17:('Strength','8f603144cbf82972cb2b45577990ec05d71e0260'),
    18:('Longband','8c944ebf1d7d181f71634f4e84a3b0c301ab9895'),
    19:('Bounded','a066e39e787667177d0c3c5e93599744e910ea68'),
    20:('Schedule','a5d43afae9376bd4ae8c00034b79a15004686826'),
    21:('Intensity','47414c3655446f35b426e9089ea2817ddb763a08'),
    22:('Nested','e30ec92647170cc495e33747b39a5e1fa997e141'),
    23:('Taskmix','2d2677a09bf016b5cb0a5b713abdce59575d98ad'),
    24:('Batchwise','5ac4d01ed16dddf8068b44dec2a0230b94079c85'),
    25:('Latemix','d4681ec824eb653bc62d61ee3e62340cf1458c12'),
    26:('Latecut','d4681ec824eb653bc62d61ee3e62340cf1458c12'),
    27:('Latedecay','d4681ec824eb653bc62d61ee3e62340cf1458c12'),
    28:('Latejoint','0a0026d95a53f7a025d16fc33ef93c0a892e64ad'),
}
# Matched within host. Reverse device order between pairs and between stages.
GPUS={1:dict(c1=0,m1=2,c2=6,m2=4),2:dict(c1=2,m1=0,c2=4,m2=6)}


def select(ledger,phase):
    assert phase in (1,2)
    assert ledger['winner'] is not None
    row,=[v for v in ledger['ordered'] if v['method']==ledger['winner']]
    assert row['net']>0
    recipe,sha=PINS[row['wave']]
    jobs={}
    for i,first in enumerate(STARTS[phase-1],1):
        for arm,m in [('c','ordinary'),('m',row['method'])]:
            t=Trial(m,first,1000)
            assert t.entropy==0 and not t.offset and t.catalogs==t.seeds
            jobs[f'{arm}{i}']=t
    return recipe,sha,jobs


def key(t):
    assert t.first in STARTS[0]+STARTS[1] and t.updates==1000 and not t.offset
    return f'seed{t.first}{t.name}'


def origin(t,sha,gpu):
    log=Path(t.stem+'.log')
    saved=Path(t.stem+'.json')
    pre=Path('pre-'+t.stem+'.log')
    record=json.loads(saved.read_bytes())
    assert record['name']==t.name and record['stem']==t.stem and record['arm']==t.arm
    assert record['start']==BASE and record['solver_faults']==record['entropy']==0
    assert record['updates']==t.updates==1000 and record['total']['steps']==262144000
    assert record['log']==digest(log) and [v['seed'] for v in record['ranks']]==list(t.seeds)
    assert record['initial_lr']==5.0625003495952114e-05
    provenance(log.read_text().splitlines(),t,gpu=gpu,base=sha)
    rows=pre.read_text().splitlines()
    assert rows[0].split()[:2]==['CODE_OK',sha] and int(rows[0].split()[2])>0
    assert all(rows[i+1].startswith(f'{gpu+i} NVIDIA GeForce RTX 4090 D,') for i in range(2))
    assert rows[3].split()[:2]==[t.stem,t.arm] and rows[3].endswith(f' {gpu} {gpu+1}')
    model=verified(log,54000)
    assert record['trace'][-1]['sha']==record['model']['sha']
    return model,record


def table(root,ledger,phase,name,seed,gpu):
    assert seed in SEEDS
    _,sha,jobs=select(ledger,phase)
    arm,t=next((k,v) for k,v in jobs.items() if key(v)==name)
    train_gpu=GPUS[phase][arm]
    assert gpu==train_gpu+SEEDS.index(seed)%2
    model,record=origin(t,sha,train_gpu)
    assert digest(model)==record['model']['sha']
    folder=root/'fiveBanks'/str(seed)
    assert digest(folder/'bank.pt')==BANKS[seed]
    for suffix in ('.json','-summary.json'):
        assert not (folder/(name+suffix)).exists()
    return folder,model,record['model']['sha'],record['log'],BANKS[seed]


if __name__=='__main__':
    _,root,path,sign,phase,*argv=sys.argv
    ledger=locked(Path(path),sign)
    phase=int(phase)
    if argv:
        name,seed,gpu=argv
        print(*table(Path(root),ledger,phase,name,int(seed),int(gpu)))
    else:
        recipe,sha,jobs=select(ledger,phase)
        for arm,t in jobs.items():
            print(arm,t.name,t.first,GPUS[phase][arm],t.stem,key(t),recipe,sha)
