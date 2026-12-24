"""Replay a pilot-shaped log, including the verifier finishing between two rollout ticks."""
from wider_state import TRAIN,SIM,BANK,MATERIAL,REFERENCE,SEEDS,START,SOURCE,TABLE,RATIO,LR,ident,trace


def stream():
    tag,n=ident(64036)
    s0='a'*64
    here=f'/jobs/{tag}/logs/rsl_rl/nist/example_five_4096_0/model_64036.pt'
    path=f'/jobs/{SOURCE}/logs/rsl_rl/nist/example_five_4096_0/model_64000.pt'
    lines=[f'HOST_RUN {tag} 0 1 {SIM} {TRAIN}']
    for rank,s in enumerate(SEEDS):
        lines.extend(['CAP 0.0','FIVE_OFFICIAL success_reward weight=25.0',
            f'CONTINUE {path} next 64001 lr {LR} fresh reset statistics',
            f'POOL_START {s} {REFERENCE} {MATERIAL} {TABLE}',
            f'POOL_PARENT {s} {START} 64000 1280020 11272323072 {LR}',
            f'FLAT_TABLE {s} {TABLE} {RATIO}',f'POOL_TABLE {s} {BANK} 262144',
            f'PPO_REDUCTION {s} loss rollout',f'LIGHT_START control {s} 64001 0.995 0.9 0.006 0.01',
            f'SEARCH_START {tag} {s} 0.006 {n}',f'HISTORY_START {s} flatplain 28800 0',
            f'TARGET_START control {s} {BANK} {str(rank)*64} 0.0 0 age_zero',
            f'GROW_FIRST {s} {str(rank)*64} {s0} {s0}'])
        lines.extend(f"GROW_ACTION {s} {i} {s0} {'b'*64} {s0}" for i in range(32))
        lines.append(f'GROW_BEFORE_UPDATE {s} {s0}')
    for i in range(1,n+1):
        lines.append(f'AUDIT {i*32} [0, {i}, 0, 0, 0] lr {LR}')
        for s in SEEDS:
            lines.append(f'POOL_UPDATE {s} {i} {.006 if i<=24 else 0.0} {LR}')
    lines.extend([f'HISTORY_END {s} {str(s-70)*64}' for s in SEEDS])
    lines.extend([f'STAGED {here} 1152','TRAIN_END 1152 [0, 36, 0, 0, 0]',f'VERIFIED {here} 1152 1500'])
    return '\n'.join(lines)+'\n'


def test():
    doc=stream()
    a=trace(doc.encode(),64036,None)
    assert a['verified_at']==1500 and (a['entropy_on'],a['entropy_off'])==(24,12)
    for old,new in [(TABLE,START),(RATIO,TABLE),(SOURCE,'SearchHistplainS66U5000'),(START,RATIO),
                    ('POOL_UPDATE 70 25 0.0','POOL_UPDATE 70 25 0.006'),('GROW_FIRST 71','GROW_FIRST 70'),
                    ('GROW_ACTION 70 8 ','GROW_ACTION 70 7 '),('age_zero','random_age'),
                    ('GROW_BEFORE_UPDATE 71','LATE 71'),(' 1152 1500',' 1152 1600'),
                    ('flatplain 28800 0','flatplain 28800 50'),('STAGED','HISTORY_READY 70 512\nSTAGED')]:
        assert old in doc
        try:
            trace(doc.replace(old,new,1).encode(),64036,None)
        except (AssertionError,ValueError):
            continue
        raise AssertionError(old)


if __name__=='__main__':
    test()
    print('WIDER_STATE_OK')
