"""Validate every group/leg mapping and keep all published first-stage summaries reproducible."""
from pathlib import Path
from focus_train_end import job_stem, ARMS
from focus_time import name, collect
from focus_ledger_note import ledger
from fork_mix import job_stem as mix, ARMS as groups
from fork_mix_note import load


def test():
    root=Path(__file__).resolve().parent
    for group in groups:
        for method in groups[group]:
            for seed in (74,76):
                for n in (36,4000):
                    label=mix(group,method,seed,n)
                    old=f'Renew{method.capitalize()}S{seed}U{n}'
                    if method=='riskmean' and seed==76:
                        assert label!=old and label==f'RenewRiskretryS76U{n}'
                    else:
                        assert label==old
                    if method in ARMS:
                        assert job_stem(method,seed,n)==label
                        if n==4000:
                            assert name(method,seed)==label
    assert name('plain',76)=='SearchGrowplainS76U4000'
    assert name('warnbase',74)=='RenewWarnbaseS74U4000'
    for n in (36,4000):
        ledger(root,74,n)
    collect(root,74)
    load(root,89,74)
    print('Preserved all S74 receipts, changed H S76 only, 32 mix stems checked')


if __name__=='__main__':
    test()
