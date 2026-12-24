"""Exercise the complete pilot and the production switching boundary, including invalid histories."""
import json
from span_state import trace,steps,TRAIN,PARENT,SIM,START_LR,SEEDS,stem,cut
from span_transfer import members
from span_audit import audit


def reject(call,*args):
    try:
        call(*args)
    except (ValueError,AssertionError):
        return
    raise AssertionError('unexpectedly accepted')


def series(n,seen):
    rows=[]
    for i in range(1,seen+1):
        rows.append(f'AUDIT {32*i} [0, {i}, 0, 0, 0] lr {START_LR}')
        coef=.006 if i<={36:24,10000:9000}[n] else 0.
        rows.extend(f'LONG_STEP {s} {i} {coef} {START_LR} {START_LR}' for s in SEEDS)
    return rows


def pilot():
    name=stem(36)
    p=f'/jobs/{name}/logs/rsl_rl/nist/path_five_4096_0/model_59036.pt'
    lines=[f'HOST_RUN {name} 4 5 {SIM} {TRAIN}']
    for i,s in enumerate(SEEDS):
        a=dict(bank=str(i)*64,slots=str(i+2)*64,age=str(i+4)*64,first=[800]*4+[896],catalog=[1600]*4+[1792],
               seed=s,lr=START_LR,model=PARENT,observations=9961603072,adam=1180020,completed=0,missing=0,
               rates=[0.,0.],min_age=0,max_age=349,nonzero=4083,distinct=3105)
        lines.extend(['CAP 0.0','FIVE_OFFICIAL success_reward weight=25.0',
                      f'CONTINUE /private/adaptiveParent_five_4096_0/model_59000.pt next 59001 lr {START_LR} fresh reset statistics',
                      f'LONG_PARENT {s} {PARENT} 59000 1180020 9961603072 {START_LR}',
                      f'SAMPLER {s} BalancedVariantScore 5 7','ADAPTIVE_FIRST '+json.dumps(a)])
    lines.extend(series(36,36))
    lines.extend([f'STAGED {p} 1152','TRAIN_END 1152 [0, 36, 0, 0, 0]',f'VERIFIED {p} 1152 1499'])
    return '\n'.join(lines)+'\n'


def test():
    raw=pilot()
    assert callable(audit)
    r=trace(raw.encode(),59036)
    assert r['entropy_on']==24 and r['entropy_off']==12
    assert cut((raw+'LONG_DONE 70 36\n').encode(),59036)==raw.encode()
    for a,b in [('CAP 0.0','CAP 0.9'),('BalancedVariantScore','Fake'),('59001','54001'),('9961603072','9961603073'),
                ('LONG_STEP 70 25 0.0 ','LONG_STEP 70 25 0.006 '),('LONG_STEP 71 24','LONG_STEP 70 24'),
                ('1180020','1180000'),('1499','1550'),(' 36, 0, 0, 0]',' 36, 1, 0, 0]'),
                ('"completed": 0','"completed": 1'),('ADAPTIVE_FIRST','POOL_START bad\nADAPTIVE_FIRST'),
                ('HOST_RUN','SOLVER_FAULT\nHOST_RUN')]:
        assert a in raw
        reject(trace,raw.replace(a,b,1).encode(),59036)
    rows=series(10000,10000)
    a,lr=steps(rows,10000,10000)
    assert a.shape==(10000,5) and len(lr)==10000
    i=9000*3+1
    assert rows[i].startswith('LONG_STEP 70 9001 0.0 ')
    rows[i]=rows[i].replace(' 0.0 ',' 0.006 ')
    reject(steps,rows,10000,10000)
    reject(cut,raw.encode(),69000)
    assert 'model_69000.pt' in members(69000)


if __name__=='__main__':
    test()
    print('official restart prefix and both entropy schedules passed')
