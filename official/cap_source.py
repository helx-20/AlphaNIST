"""Read the sealed 73k release and verify the matching standard test before a cap diagnostic."""
from pathlib import Path
import sys,json
import focus_source as base
from five_banks import BANKS

CODE='fa9493f6020d29614a59ed80744aa8a9aa40db6e30c978093227c59456bda866'
PANEL='ad82eff042a34a315f34e74c6cb0b76373c94ee24e8012ee3d7fef0b4cc6ecf2'
SEEDS=(2454100,2454300)
ARMS=('focusbase','focusmean','riskmean')
HERE=Path(__file__).resolve().parent
digest=base.digest


def confirm(root,key,seed):
    assert digest(HERE/'focus_source.py')==CODE
    assert seed in SEEDS and key in ['u'+base.key(72,m,73) for m in ARMS]
    label=key[1:]
    assert base.device(label,seed)==1
    path=HERE/'focusPoint73.json'
    assert digest(path)==PANEL
    panel=json.loads(path.read_bytes())
    entry,=[x for x in panel['records'] if x['seed']==seed]
    folder=root/'fiveBanks'/str(seed)
    model,item=base.source(root,label)
    assert item==panel['training'][label]
    assert digest(folder/'bank.pt')==BANKS[seed]==entry['bank']
    assert entry['logs'][label]['gpu']==1
    assert digest(folder/(label+'.json'))==entry['models'][label]['record']
    assert digest(Path(f'five-{label}-{seed}.log'))==entry['logs'][label]['log']
    return folder,model,item['sha'],item['log'],BANKS[seed]


if __name__=='__main__':
    assert len(sys.argv)==5 and sys.argv[2]=='original'
    p,model,h,log,b=confirm(Path(sys.argv[1]),sys.argv[3],int(sys.argv[4]))
    assert not any((p/(sys.argv[3]+t)).exists() for t in ('.json','-summary.json'))
    print(p,model,h,log,b)
