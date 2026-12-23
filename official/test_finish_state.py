"""Synthetic log checks for the isolating 64k restarts and negative cases."""
from finish_lock import TRIALS,SEEDS,spec,expand
from finish_state import TRAIN,SIM,BANK,REFERENCE,MATERIAL,trace,agree,banner,metadata
from test_finish_build import synthetic,rejects


def fixture(name,n,entries):
    e=entries[name]
    tag,mode=spec(name,n)
    root='/tmp/fixture/'
    parent=root+e['job']+'/logs/rsl_rl/nist/run_five_4096_0/model_64000.pt'
    result=root+tag+f'/logs/rsl_rl/nist/run_five_4096_0/model_{64000+n}.pt'
    lr=e['lr']
    lines=[f'HOST_RUN {tag} 2 3 {SIM} {TRAIN}']
    for rank,s in enumerate(SEEDS):
        lines+=['CAP 0.0','FIVE_OFFICIAL success_reward weight=25.0',
                f'CONTINUE {parent} next 64001 lr {lr} fresh reset statistics',
                f"POOL_START {s} {REFERENCE} {MATERIAL} {e['table']}",
                f"POOL_PARENT {s} {e['actor']} 64000 1280020 11272323072 {lr}",
                f"POOL_TABLE {s} {BANK} 262144",f'PPO_REDUCTION {s} loss rollout',
                f'LIGHT_START {mode} {s} 64001 0.995 0.9 0.0 0.01',f'SEARCH_START {tag} {s} 0.0 {n}',
                f"GROW_TABLE {s} {e['risk']} {e['table']} {e['ratio']}",
                f"GROW_FIRST {s} {str(rank)*64} {BANK} {REFERENCE}",
                f"FLOW_START {rank} {e['model']}",f"TARGET_START {mode} {s} {BANK} {BANK} 0.0 0 age_zero"]
        if mode=='tree':
            tm=metadata('softtime')
            lines+=[f"CAUSE_START {s} {e['risk']} safety",f"LIGHT_TREE {s} {banner(8,50)} {820000+s}",
                    f"TEMPORAL {s} softtime {tm['model']} {tm['calibration']}"]
        for tick in range(32):
            if mode=='tree' and tick==8:
                lines.append(f"GROW_SCORE {rank} 8 {e['model']} {BANK}")
            lines.append(f'GROW_ACTION {s} {tick} {REFERENCE} {BANK} {BANK}')
        lines.append(f'GROW_BEFORE_UPDATE {s} {BANK}')
    for j in range(1,n+1):
        lines.append(f'AUDIT {32*j} [0, {j*5}, 0, 0, 0] lr {lr}')
        if j%100==0:
            sets={'FIVE_WINDOW':[[5242880,100,100,0,100]]*5,
                  'RISK_WINDOW':[dict(steps=5242880,done=100,failed=0)]*5,
                  'RISK_DRAWS':[[26214400,0]]*5,'RISK_TRACE':[[0,0,0,0]]*100}
            for k,x in sets.items():
                lines.append(f'{k} {j*32} {x}')
        lines.extend([f'POOL_UPDATE {s} {j} 0.0 {lr}' for s in SEEDS])
    ticks=n*32
    lines.extend([f"FLOW_END {rank} {e['model']}" for rank in (0,1)])
    if mode=='tree':
        lines.extend([f'JOINT_COUNTS {ticks} [1, 1] [1, 1]',f'SPLIT_FINAL {ticks} 2 [1, 1]'])
    lines.extend([f'STAGED {result} {ticks}',f'TRAIN_END {ticks} [0, {n*5}, 0, 0, 0]',
                  f'VERIFIED {result} {ticks} {ticks}'])
    return ('\n'.join(lines)+'\n').encode()


def test():
    entries=expand(synthetic())
    for m in TRIALS:
        x=fixture(m,40,entries)
        y=fixture(m,1000,entries)
        a=trace(x,m,40,entries)
        b=trace(y,m,1000,entries)
        agree(a,b)
        assert b['age']==65000 and b['start']==entries[m]['actor']
        assert (len(b['first_score'])==2)==m.endswith('c')
        rejects(agree,a,dict(b,table='a'*64))
        bad=[(b'64001 lr',b'64002 lr'),(b'1280020',b'1160020'),(b'POOL_UPDATE 152 1 0.0 ',b'POOL_UPDATE 152 1 0.006 '),
             (b'FLOW_END ',b'FLOW_READY '),(b' 0 age_zero',b' 1 age_zero'),(b'GROW_FIRST 153',b'GROW_FIRST 152')]
        if m.endswith('c'):
            bad.extend([(b'GROW_SCORE 0 8 ',b'GROW_SCORE 0 16 '),
                        (b'GROW_SCORE 1 8 '+entries[m]['model'].encode(),b'GROW_SCORE 1 8 '+BANK.encode())])
        for old,new in bad:
            assert old in x
            rejects(trace,x.replace(old,new,1),m,40,entries)
    print('64k provenance, split classifier, rank timing, entropy and smoke-to-full identity checked')


if __name__=='__main__':
    test()
