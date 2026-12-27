"""Resolve the checked 72,000-step base without changing its previously reported evaluations."""
from pathlib import Path
import json,sys
from reach_source import source,digest
from five_banks import BANKS
from target_policy import AMPS,BASE

ORIGINAL='r73plain72'


def job(root,host,label,seed):
    assert digest(Path(__file__).with_name('AIM_TARGET_CN.md'))=='17789d152cb97d31b0a5bfe011f4bf12b8e5ed1a04bc98c2f3d89a96f4486da1'
    assert digest(Path('steerFive90.json'))=='643165f1b09f91bd23dad810ea4ab292a608faa8bb87a914a099d7843d6fb2f3'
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
