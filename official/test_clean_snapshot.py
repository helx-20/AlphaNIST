"""Check partial-run, complete-run, and malformed logs using the eight-update pilot."""
from pathlib import Path
import sys
import torch
from clean_snapshot import prefix, snapshot
from clean_review import checkpoint, events


def reject(f,*args):
    try:
        f(*args)
    except (AssertionError,ValueError):
        return
    raise AssertionError("malformed checkpoint accepted")


def test(h,shared,v):
    torch.set_num_threads(1)
    tag='CleanRowsaGrowplainS80U8'
    args=(tag,'rows',8,v,'-')
    log=(h/'work/NIST-official'/(tag+'.log')).read_text()
    data=events(log,*args)
    assert data==prefix(log,*args,8)
    r=snapshot(h,shared,tag,v,8)
    assert data==r['streams']
    assert r['checkpoint']['iteration']==84008 and r['checkpoint']['adam']==1680180
    short='\n'.join(line for line in log.splitlines() if not line.startswith(('TARGET_END ','CLEAN_FROZEN ')))
    assert prefix(short,*args,6)['81']['last_lr']>0
    reject(prefix,short,*args,8)
    reject(events,short,*args)
    for line in ['CLEAN_FROZEN ','TARGET_END ']:
        reject(prefix,log.replace(line,'INVALID '),*args,8)
        reject(events,log.replace(line,'INVALID '),*args)
    for n in [0,-1,9]:
        reject(prefix,log,*args,n)
    for key in ('HOST_RUN','CLEAN_FIRST','POOL_START','POOL_UPDATE 81 4 ',
                'POOL_UPDATE 80 5 ','CLEAN_TARGET','POOL_PARENT','GROW_ACTION','GROW_BEFORE_UPDATE'):
        line=next(x for x in log.splitlines() if x.startswith(key))
        reject(prefix,log.replace(line+'\n','',1),*args,6)
        reject(prefix,log+'\n'+line,*args,6)
    for msg in ['SOLVER_FAULT','RuntimeError','capacity overflow:','overflow - please increase']:
        reject(prefix,short+msg,*args,6)
    job=h/'work/jobs'/tag
    lr=data['80']['last_lr']
    valid=next(x for x in log.splitlines() if x.startswith('VERIFIED '))
    for label in ['STAGED ','VERIFIED ']:
        reject(checkpoint,job,log.replace(label,'OTHER '),8,lr)
    reject(checkpoint,job,log.replace(valid,valid.rsplit(' ',1)[0]+' 607'),8,lr)
    reject(checkpoint,job,log.replace(valid,valid.rsplit(' ',1)[0]+' 255'),8,lr)
    reject(checkpoint,job,log,8,lr*2)
    print("pilot snapshot complete and partial; corruption tests passed")


if __name__=='__main__':
    test(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
