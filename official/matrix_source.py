"""Resolve the checked 72,000-step base without changing its previously reported evaluations."""
from pathlib import Path
import json,sys
from reach_source import source,digest
from five_banks import BANKS
from matrix_policy import AMPS,BASE

ORIGINAL='r73plain72'


def job(root,host,label,seed):
    assert digest(Path('matrixResult92.json'))=='b58fb29b4a26f3b68cffd98b4fd37dd80c0a904d01bb290b02c5c5189b60cc1a'
    assert json.loads(Path('matrixResult92.json').read_bytes())['decision']['test_b3']
    assert label in AMPS and seed in BANKS and host=='original'
    folder=root/'fiveBanks'/str(seed)
    assert digest(folder/'bank.pt')==BANKS[seed]
    assert not any((folder/(label+t)).exists() for t in ('.json','-summary.json'))
    model,rec=source(root,ORIGINAL)
    assert rec['sha']==BASE and model.name=='model_72000.pt' and rec['entropy_off']==0
    v=json.loads((folder/(ORIGINAL+'.json')).read_bytes())
    assert v['bank']==BANKS[seed] and len(v['trials'])==8 and all(t['sha']==BASE for t in v['trials'])
    return folder,model,BASE,rec['log'],BANKS[seed]


if __name__=='__main__':
    assert len(sys.argv)==5
    print(*job(Path(sys.argv[1]),sys.argv[2],sys.argv[3],int(sys.argv[4])))
