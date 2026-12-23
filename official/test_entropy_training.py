"""Check that the isolated trial changes only its entropy, label and control alias."""
from pathlib import Path
from tempfile import TemporaryDirectory

from entropy_code import CONFIG,snapshot,stamp,treatment
from entropy_training import LOCK,START,check_prefix,names
from test_extension_source import rejected


def trial_class(data):
    # Use the real dependencies; keep the two class definitions separate.
    namespace={'__name__':'entropy_trial_test'}
    exec(compile(data,'search_trial.py','exec'),namespace)
    return namespace['Trial']


def config():
    raw=snapshot(Path(__file__).resolve().parents[1])['search_trial.py']
    assert stamp(raw)==CONFIG
    new=treatment(raw)
    rejected(lambda:treatment(new))
    old,restored=map(trial_class,(raw,new))
    for seed,n in [(68,5000),(974,36)]:
        zero,on=[t('ordinary',seed,n,1000) for t in (old,restored)]
        assert zero.entropy==0. and on.entropy==.006
        assert [q.stem for q in (zero,on)]==list(names(n))
        assert zero.arm==on.arm=='control' and zero.catalogs==on.catalogs==(66,67)
        assert zero.seeds==on.seeds==(seed,seed+1)
        assert zero.control==zero and on.control==on
        assert zero.reference(Path('.'))==on.reference(Path('.'))
        assert zero.folder(Path('.'))!=on.folder(Path('.'))
        for t in (old,restored):
            prior=t('ordinary',66,1000)
            assert prior.entropy==0. and prior.stem=='SearchOrdinaryS66U1000'
    rejected(lambda:restored('ordinary',66,5000,1000))
    rejected(lambda:restored('ordinary',974,5000,1000))


def log_test():
    import entropy_training as e
    previous=e.START
    try:
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/'model_54000.pt'
            p.write_bytes(b'dummy')
            e.START=stamp(b'dummy')
            ranks=[dict(seed=s,initial=f'init{s}',bank=f'cat{s}') for s in (68,69)]
            meta=dict(ranks=ranks,initial_lr=.00001)
            lines=[]
            for i,s in enumerate((68,69)):
                lines+=['CAP 0.0','FIVE_OFFICIAL success',
                        f'CONTINUE {p} next 54001 lr 1e-05 fresh reset statistics',
                        f'SAMPLER {s} BalancedVariantScore 5 7',
                        f'SEARCH_START EntropyOrdinaryS68U5000 {s} 0.006 5000',
                        f'LIGHT_START control {s} 54001 0.995 0.9 0.006 0.01',
                        f'PPO_REDUCTION {s} loss rollout',
                        f'EXTEND_START EntropyOrdinaryS68U5000 {s} {66+i} {LOCK}',
                        f'TARGET_START control {s} cat{s} init{s} 0.0 0 age_zero']
            lines.append('AUDIT 32 [0, 2944, 12, 2898, 0] lr 1e-05')
            q=check_prefix(lines,meta,5000,True)
            assert q['audit'][1]==2944
            for src,dst in [('init69','init68'),('age_zero','random'),('0.006','0.0'),('54001','53001'),
                            ('66 '+LOCK,'68 '+LOCK),('1e-05','1e-04'),('loss rollout','draw rollout'),
                            ('[0, 2944','[1, 2944')]:
                bad=[s.replace(src,dst) for s in lines]
                assert bad!=lines
                rejected(lambda:check_prefix(bad,meta,5000,True))
    finally:
        e.START=previous
    assert e.START==START


if __name__=='__main__':
    config()
    log_test()
    print('ENTROPY_CONTROL_OK')
