"""Resolve the checked 84,000-step base without changing its previously reported evaluations."""
from pathlib import Path
import json,sys
from steady_source import source,digest
from five_banks import BANKS
from transfer_policy import AMPS,BASE

ORIGINAL='s84plain84'


def job(root,host,label,seed):
    assert label in AMPS and seed in BANKS and host=='original'
    folder=root/'fiveBanks'/str(seed)
    assert digest(folder/'bank.pt')==BANKS[seed]
    assert not any((folder/(label+t)).exists() for t in ('.json','-summary.json'))
    model,rec=source(root,ORIGINAL)
    assert rec['sha']==BASE and model.name=='model_84000.pt' and rec['entropy_off']==0
    v=json.loads((folder/(ORIGINAL+'.json')).read_bytes())
    assert v['bank']==BANKS[seed] and len(v['trials'])==8 and all(t['sha']==BASE for t in v['trials'])
    return folder,model,BASE,rec['log'],BANKS[seed]


if __name__=='__main__':
    assert len(sys.argv)==5
    print(*job(Path(sys.argv[1]),sys.argv[2],sys.argv[3],int(sys.argv[4])))
