"""Release watermark and schedule checks using simulated, very short logs."""
from pool_publish import (OFFICIAL,ARMS,LR,CLASSIFIER,INITIAL,BANK,MATERIAL,REFERENCE,TABLE,
                          identity,cut,trace)


def sample(name):
    age=54036
    stem,_,arm=identity(name,age)
    path=f'/jobs/{stem}/logs/rsl_rl/nist/sample_five_4096_0/model_{age}.pt'
    lines=[]
    for j,s in enumerate((66,67)):
        lines.extend(['CAP 0.0','FIVE_OFFICIAL reward',f'CONTINUE start next 54001 lr {LR}',
                      f'POOL_PARENT {s} {OFFICIAL} 54000 1080020 8650883072 {LR}',
                      f'POOL_TABLE {s} {BANK} 262144',
                      f'PPO_REDUCTION {s} loss rollout',
                      f'LIGHT_START {arm} {s} 54001 0.995 0.9 0.006 0.01',
                      f'SEARCH_START {stem} {s} 0.006 36',
                      f'TARGET_START {arm} {s} {BANK} {INITIAL[j]} 0.0 0 age_zero',
                      f'POOL_START {s} {REFERENCE} {MATERIAL} {TABLE}'])
        if name.startswith('flow'):
            lines.append(f'FLOW_START {j} {CLASSIFIER} 512 1024')
    for j in range(1,37):
        lines.append(f'AUDIT {32*j} [0, {j}, 1, 0, 0] lr {LR}')
        lines.extend(f'POOL_UPDATE {s} {j} {.006 if j<=24 else 0.} {LR}' for s in (66,67))
        if name.startswith('flow') and j in (16,32):
            lines.extend(f'FLOW_READY {rank} {32*j} {BANK} {TABLE} {5000*j+rank} 0.05' for rank in range(2))
    lines.extend([f'STAGED {path} 1152','TRAIN_END 1152 [0, 36, 1, 0, 0]',f'VERIFIED {path} 1152 1500'])
    return ('\n'.join(lines)+'\n').encode()


def run():
    for name in ARMS:
        prefix=sample(name)
        assert cut(prefix+b'incomplete after release',54036)==prefix
        valid=trace(prefix,name,54036)
        assert valid['entropy_on']==24 and valid['entropy_off']==12
        assert len(valid['refresh'])==(2 if name.startswith('flow') else 0)
        for before,after in [(b'CAP 0.0',b'CAP 0.9'),(b'POOL_PARENT',b'OMITTED'),(b'1152 1500',b'1152 1600'),
                             (b'VERIFIED',b'STAGED'),(b'age_zero',b'age_other'),(b'AUDIT 32 [0',b'AUDIT 32 [1'),
                             (b'67 25 0.0 ',b'67 25 0.006 '),(b'STAGED',b'SOLVER_FAULT'),
                             (b'POOL_START 67',b'POOL_START 66'),(b'SEARCH_START',b'BAD_START')]:
            assert before in prefix
            try:
                trace(prefix.replace(before,after,1),name,54036)
            except (AssertionError,ValueError):
                continue
            raise AssertionError(before)
    print('POOL_PUBLISH_OK')


if __name__=='__main__':
    run()
