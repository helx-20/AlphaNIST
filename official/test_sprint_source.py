"""Run in the official simulator directory, after staging the corresponding replay."""
from pathlib import Path
import sys
import types
import sprint_source as src


def run(root, age):
    k,_,_=src.parse(f'n{76 if age<=76 else 80}sprint{age}')
    key=src.key(k,'sprint',age)
    folder,pin,record,_=src.resolve(k,'sprint')
    before=list(sys.path)
    # Simulate application imports that have already populated sys.modules.
    stale=types.ModuleType("more_plan")
    stale.RECEIPT={'source':'bad'}
    sys.modules['more_plan']=stale
    sys.modules['more_transfer']=types.ModuleType("more_transfer")
    name,ages,h=src.read(root,key,probe=True)
    assert sys.path==before and sys.modules['more_plan'] is stale
    assert name=='growtree' and tuple(ages)==tuple(range((k+1)*1000,(k+5)*1000,1000))
    assert h==src.digest(src.parent(k))
    path,item=src.read(root,key)
    assert item['receipt']==h and item['parent']==record['actor']
    assert src.digest(Path(path))==item['sha']
    assert sys.path==before and sys.modules['more_plan'] is stale
    import json
    info=json.loads((Path(path).parent/'record.json').read_bytes())
    assert info['stem']==('RenewSprintS74U4000' if age<=76 else 'RenewSprintS76U4000')
    bad=dict(info,stem='RenewSprintS78U4000')
    try:
        src.release(k,'sprint',age,record,info['code'],bad,json.loads((src.REPO/src.GATE).read_bytes()))
    except AssertionError:
        pass
    else:
        raise AssertionError('accepted wrong seed')
    try:
        src.milestone(root,folder,pin,k*1000,True)
    except src.subprocess.CalledProcessError:
        pass
    else:
        raise AssertionError('accepted age before the release window')
    print('isolated replay and wrong-age rejection',age,item['sha'])


if __name__=='__main__':
    run(Path(sys.argv[1]),int(sys.argv[2]))
