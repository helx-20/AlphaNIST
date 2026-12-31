"""Separate training namespace for the four CUDA 12 replications. Evaluate on the original banks."""
from importlib import import_module
import json
from pathlib import Path
import re
import subprocess
import sys

from contact_late_source import digest,HERE,AGES

REVS={'ordinary':'3dd248cf551af4a0fd5696ca8248dac33619cdca','force':'5c91e34e76aab8ebb0bd30bef1531bd7fbfff46f'}
ARMS=('boostflex','boostback','stepwise','backdeep')


def origin(m):
    assert m in ARMS
    return import_module('contact_late_source' if m in ('boostback','boostflex') else 'seven_source')


def key(k,m,a):
    assert m in ARMS and type(a) is int and type(k) is int and k==88 and a in AGES and k<a<=k+4
    return f'j{k+4}{m}{a}'


def parse(label):
    match=re.fullmatch(r'j(92)(boostflex|boostback|stepwise|backdeep)(89|9[0-2])',label)
    assert match
    end,m,age=match.groups()
    k,a=int(end)-4,int(age)
    assert key(k,m,a)==label
    return k,m,a


def device(label,bank):
    from five_banks import BANKS
    parse(label)
    return (0,0,1,0,1)[list(BANKS).index(bank)]


def read(root,label,probe=False):
    """One subprocess per target so that the training modules are those of that target."""
    k,m,a=parse(label)
    lib=origin(m)
    folder,pin,parent,h,rev=lib.resolve(k,m)
    assert rev==REVS['force' if m.startswith('boost') else 'ordinary']
    # Each read runs in its own child process. Bind the pinned parent before loading the checkpoint.
    sys.modules.pop('seven_parent',None)
    sys.path[:0]=[str(folder),str(pin)]
    transfer=import_module('more_transfer')
    plan=import_module('more_plan')
    assert Path(transfer.__file__).resolve().parent==folder and Path(plan.__file__).resolve().parent==pin
    assert Path(sys.modules['seven_parent'].__file__).resolve().parent==pin
    assert plan.RECEIPT==parent and a*1000 in plan.AGES
    if probe:
        return plan.NAME,plan.AGES,h,rev
    path,info=transfer.lookup(root/"node128",'growplain',a*1000)
    assert path.name==f'model_{a}000.pt' and path.parents[2].name==f'seven{k+4}{m}'
    item=lib.release(k,m,a,parent,info,rev)
    assert digest(path)==item['sha']
    assert info['pilot']==digest(HERE/('node128'+info['stem'][:-4]+'36.json'))
    return str(path),dict(**item,receipt=h,release=digest(path.parent/'record.json'))


def source(root,label):
    k,m,a=parse(label)
    cmd=[sys.executable,str(Path(__file__).resolve()),'read',str(root),label]
    name,out=json.loads(subprocess.check_output(cmd))
    path=Path(name)
    assert path.name==f'model_{a}000.pt' and digest(path)==out['sha']
    assert out['age']==a*1000 and out['receipt']==digest(HERE/origin(m).bags.names(m,k)[0])
    return path,out


def job(root,host,label,seed):
    from five_banks import BANKS
    assert host=='original' and seed in BANKS
    folder=root/'fiveBanks'/str(seed)
    assert digest(folder/'bank.pt')==BANKS[seed]
    assert not any((folder/(label+t)).exists() for t in ('.json','-summary.json'))
    model,item=source(root,label)
    return folder,model,item['sha'],item['log'],BANKS[seed]


if __name__=='__main__':
    if len(sys.argv)==4:
        assert sys.argv[1] in ('read','probe')
        print(json.dumps(read(Path(sys.argv[2]),sys.argv[3],sys.argv[1]=='probe'),allow_nan=False))
    else:
        assert len(sys.argv)==5
        print(*job(Path(sys.argv[1]),sys.argv[2],sys.argv[3],int(sys.argv[4])))
