"""Check that no active entropy, wrong source, refit, fork or misplaced RNG event is accepted."""
from cool_state import BASE,BANK,INITIAL,MATERIAL,SIM,TRAIN,REFERENCE,trace,spec


def stream(kind):
    tag,_,seeds,base,entry=spec(kind,40)
    job=entry.get('job','seed')
    parent=f'/jobs/{job}/logs/rsl_rl/nist/parent_five_4096_0/model_{base}.pt'
    output=f'/jobs/{tag}/logs/rsl_rl/nist/run_five_4096_0/model_{base+40}.pt'
    lr=entry['lr']
    rows=[f'HOST_RUN {tag} 2 3 {SIM} {TRAIN}']
    for rank,s in enumerate(seeds):
        rows.extend(['CAP 0.0','FIVE_OFFICIAL success_reward weight=25.0',
                     f'CONTINUE {parent} next {base+1} lr {lr} fresh reset statistics',
                     f"POOL_START {s} {REFERENCE} {MATERIAL} {entry['table']}",
                     f"POOL_PARENT {s} {entry['actor']} {base} {20*(base+1)} {8650883072 if base==54000 else 9699459072} {lr}",
                     f'POOL_TABLE {s} {BANK} 262144',f'PPO_REDUCTION {s} loss rollout',
                     f'LIGHT_START control {s} {base+1} 0.995 0.9 0.0 0.01',f'SEARCH_START {tag} {s} 0.0 40',
                     f'TARGET_START control {s} {BANK} {INITIAL[rank]} 0.0 0 age_zero'])
        if kind=='reclose':
            rows.extend([f"GROW_TABLE {s} {entry['risk']} {entry['table']} {entry['ratio']}",
                         f"GROW_FIRST {s} {INITIAL[rank]} {BANK} {REFERENCE}",
                         f"FLOW_START {rank} {entry['model']}",f"FLOW_END {rank} {entry['model']}"])
        rows.extend(f'GROW_ACTION {s} {i} {REFERENCE} {BANK} {MATERIAL}' for i in range(32))
        rows.append(f'GROW_BEFORE_UPDATE {s} {BANK}')
    for i in range(1,41):
        rows.append(f'AUDIT {32*i} [0, {i}, 0, 0, 0] lr {lr}')
        rows.extend(f'POOL_UPDATE {s} {i} 0.0 {lr}' for s in seeds)
    rows.extend([f'STAGED {output} 1280','TRAIN_END 1280 [0, 40, 0, 0, 0]',f'VERIFIED {output} 1280 1625'])
    return '\n'.join(rows)+'\n'


def test():
    for k in BASE:
        raw=stream(k)
        info=trace(raw.encode(),k,40)
        assert info['age']==BASE[k]+40 and not info['entropy']
        seed=info['seeds'][1]
        bad=[(info['start'],'e'*64),(info['table'],'a'*64),('age_zero','random_age'),
             ('CAP 0.0','CAP 0.9'),('STAGED ','FLOW_READY 1\nSTAGED '),('CAP ','LIGHT_TREE bad\nCAP '),
             (f'POOL_UPDATE {seed} 1 0.0',f'POOL_UPDATE {seed} 1 0.006'),
             (f'GROW_BEFORE_UPDATE {seed}','EXTRA'),(' 1280 1625',' 1280 1633')]
        for a,b in bad:
            assert a in raw
            try:
                trace(raw.replace(a,b,1).encode(),k,40)
            except (AssertionError,ValueError):
                continue
            raise AssertionError(a)


if __name__=='__main__':
    test()
    print('cooldown trace checks passed')
