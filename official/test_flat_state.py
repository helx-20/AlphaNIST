"""Replay a pilot-shaped log, including the verifier finishing between two rollout ticks."""
from flat_state import TRAIN,SIM,BANK,MATERIAL,REFERENCE,SEEDS,START,SOURCE,TABLE,RATIO,LR,ident,trace


def stream():
    tag,n=ident(58060)
    s0='a'*64
    here=f'/jobs/{tag}/logs/rsl_rl/nist/example_five_4096_0/model_58060.pt'
    path=f'/jobs/{SOURCE}/logs/rsl_rl/nist/example_five_4096_0/model_58000.pt'
    lines=[f'HOST_RUN {tag} 0 1 {SIM} {TRAIN}']
    for rank,s in enumerate(SEEDS):
        lines.extend(['CAP 0.0','FIVE_OFFICIAL success_reward weight=25.0',
            f'CONTINUE {path} next 58001 lr {LR} fresh reset statistics',
            f'POOL_START {s} {REFERENCE} {MATERIAL} {TABLE}',
            f'POOL_PARENT {s} {START} 58000 1160020 9699459072 {LR}',
            f'FLAT_TABLE {s} {TABLE} {RATIO}',f'POOL_TABLE {s} {BANK} 262144',
            f'PPO_REDUCTION {s} loss rollout',f'LIGHT_START control {s} 58001 0.995 0.9 0.006 0.01',
            f'SEARCH_START {tag} {s} 0.006 {n}',f'HISTORY_START {s} flatplain 28800 0',
            f'TARGET_START control {s} {BANK} {str(rank)*64} 0.0 0 age_zero',
            f'GROW_FIRST {s} {str(rank)*64} {s0} {s0}'])
        lines.extend(f"GROW_ACTION {s} {i} {s0} {'b'*64} {s0}" for i in range(32))
        lines.append(f'GROW_BEFORE_UPDATE {s} {s0}')
    for i in range(1,n+1):
        lines.append(f'AUDIT {i*32} [0, {i}, 0, 0, 0] lr {LR}')
        for s in SEEDS:
            lines.append(f'POOL_UPDATE {s} {i} {.006 if i<=48 else 0.0} {LR}')
    lines.extend([f'HISTORY_END {s} {str(s-68)*64}' for s in SEEDS])
    lines.extend([f'STAGED {here} 1920','TRAIN_END 1920 [0, 60, 0, 0, 0]',f'VERIFIED {here} 1920 2268'])
    return '\n'.join(lines)+'\n'


def test():
    doc=stream()
    a=trace(doc.encode(),58060,None)
    assert a['verified_at']==2268 and (a['entropy_on'],a['entropy_off'])==(48,12)
    for old,new in [(TABLE,START),(RATIO,TABLE),(SOURCE,'SearchHistplainS66U5000'),(START,RATIO),
                    ('POOL_UPDATE 68 49 0.0','POOL_UPDATE 68 49 0.006'),('GROW_FIRST 69','GROW_FIRST 68'),
                    ('GROW_ACTION 68 8 ','GROW_ACTION 68 7 '),('age_zero','random_age'),
                    ('GROW_BEFORE_UPDATE 69','LATE 69'),(' 1920 2268',' 1920 2400'),
                    ('flatplain 28800 0','flatplain 28800 50'),('STAGED','HISTORY_READY 68 512\nSTAGED')]:
        assert old in doc
        try:
            trace(doc.replace(old,new,1).encode(),58060,None)
        except (AssertionError,ValueError):
            continue
        raise AssertionError(old)


if __name__=='__main__':
    test()
    print('FLAT_STATE_OK')
