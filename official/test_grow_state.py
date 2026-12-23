"""Exercise both actual log layouts, the entropy boundary and failures of provenance."""
from grow_state import PARENTS,SEEDS,TRAIN,SIM,BANK,MATERIAL,REFERENCE,ident,trace,refits,banner,metadata


def require_failure(call):
    try:
        call()
    except (AssertionError,ValueError):
        return
    raise AssertionError('unexpectedly accepted')


def stream(method):
    e=PARENTS[method]
    tag,n,arm=ident(method,58060)
    s0='a'*64
    here=f'/jobs/{tag}/logs/rsl_rl/nist/example_five_4096_0/model_58060.pt'
    path=f"/jobs/{e['job']}/logs/rsl_rl/nist/example_five_4096_0/model_58000.pt"
    lr=e['lr']
    lines=[f'HOST_RUN {tag} 0 1 {SIM} {TRAIN}']
    for rank,s in enumerate(SEEDS):
        lines.extend(['CAP 0.0','FIVE_OFFICIAL success_reward weight=25.0',
            f'CONTINUE {path} next 58001 lr {lr} fresh reset statistics',
            f"POOL_START {s} {REFERENCE} {MATERIAL} {e['table']}",
            f"POOL_PARENT {s} {e['actor']} 58000 1160020 9699459072 {lr}",
            f"GROW_TABLE {s} {e['risk']} {e['table']} {e['ratio']}",
            f'POOL_TABLE {s} {BANK} 262144',f'PPO_REDUCTION {s} loss rollout',
            f'LIGHT_START {arm} {s} 58001 0.995 0.9 0.006 0.01',f'SEARCH_START {tag} {s} 0.006 {n}',
            f'TARGET_START {arm} {s} {BANK} {s0} 0.0 0 age_zero',
            f'GROW_FIRST {s} {str(rank)*64} {s0} {s0}',f"FLOW_START {rank} {e['model']} 512 1024 1536"])
        lines.extend(f"GROW_ACTION {s} {i} {s0} {'b'*64} {s0}" for i in range(32))
        lines.append(f'GROW_BEFORE_UPDATE {s} {s0}')
        if arm=='tree':
            t=metadata('softtime')
            lines.extend([f"CAUSE_START {s} {e['risk']} safety",f"LIGHT_TREE {s} {banner(8,50)} {820000+s}",
                          f"TEMPORAL {s} softtime {t['model']} {t['calibration']}",
                          f"GROW_SCORE {rank} 8 {e['model']} {s0}"])
    for i in range(1,n+1):
        lines.append(f'AUDIT {i*32} [0, {i}, 0, 0, 0] lr {lr}')
        for rank,s in enumerate(SEEDS):
            lines.append(f'POOL_UPDATE {s} {i} {.006 if i<=48 else 0.0} {lr}')
        if i%16==0:
            net=str(i//16)*64
            for rank in range(2):
                lines.append(f'FLOW_READY {rank} {i*32} {net} {s0} {1000*i} 0.001')
                if arm=='tree':
                    lines.append(f'GROW_SCORE {rank} {i*32} {net} {s0}')
    lines.extend([f'FLOW_END {rank} {net} 16000 32000 48000' for rank in range(2)])
    lines.extend([f'STAGED {here} 1920','TRAIN_END 1920 [0, 60, 0, 0, 0]',f'VERIFIED {here} 1920 2268'])
    return '\n'.join(lines)+'\n'


def test():
    for k,entry in PARENTS.items():
        other=PARENTS['growtree' if k=='growplain' else 'growplain']
        raw=stream(k)
        r=trace(raw.encode(),k,58060)
        assert r['entropy_on']==48 and r['entropy_off']==12 and len(r['changes'])==3
        errors=[(entry[z],other[z]) for z in ('job','actor','table','ratio','risk','model')]
        errors.extend([('POOL_UPDATE 68 49 0.0','POOL_UPDATE 68 49 0.006'),
                       ('POOL_UPDATE 69 1 0.006','POOL_UPDATE 69 1 0.0'),
                       ('FLOW_READY 0 1536','FLOW_READY 0 1544'),('GROW_FIRST 69','GROW_FIRST 68'),
                       ('GROW_ACTION 69 5 ','GROW_ACTION 69 4 '),('GROW_BEFORE_UPDATE 68','BAD 68'),
                       ('age_zero','random_age'),('58001','59001'),(' 1920 2268',' 1920 2400')])
        if k=='growtree':
            errors.extend([('GROW_SCORE 0 8 ','GROW_SCORE 0 16 '),('GROW_SCORE 1 1024','WRONG 1 1024')])
        for a,b in errors:
            assert a in raw
            require_failure(lambda:trace(raw.replace(a,b,1).encode(),k,58060))
        event,=[v for v in raw.splitlines(True) if v.startswith('GROW_BEFORE_UPDATE 68 ')]
        tail=raw.replace(event,'')
        require_failure(lambda:trace((event+tail).encode(),k,58060))
        late=tail.replace('AUDIT 64 ',event+'AUDIT 64 ')
        require_failure(lambda:trace(late.encode(),k,58060))
        # Moving only the other rank's event across this rank's records remains valid.
        normal=tail.replace('AUDIT 32 ',event+'AUDIT 32 ')
        assert trace(normal.encode(),k,58060)['actions']==r['actions']
        require_failure(lambda:trace(raw.encode(),k,59000))
        require_failure(lambda:ident(k,58000))
        temp=[f"FLOW_START {i} {entry['model']} 64000 128000 192000" for i in range(2)]
        for i,t in enumerate([64000,128000,192000],1):
            assert len(refits(temp,entry,7000,t//32-1,False))==i-1
            require_failure(lambda:refits(temp,entry,7000,t//32,False))
            temp.extend([f"FLOW_READY {j} {t} {str(i)*64} {str(i+3)*64} {t} 0.12" for j in range(2)])
            assert len(refits(temp,entry,7000,t//32,False))==i
    require_failure(lambda:ident('flowtree',59000))


if __name__=='__main__':
    test()
    print('extension summaries, negative checks and three updates passed')
