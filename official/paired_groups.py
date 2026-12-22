"""Development arms ordered before training. Omit waves without a registered design."""
from paired_development import BASELINE, reference, validate
from paired_jobs import resolve, score, validate_host
from search_trial import ONLINE, SAFETY, START, Trial
from risk_bands import BANDS
from state_risk import digest

GROUPS = {
    13:(('softtime','producttime'),'4791c1fbb2a33081a36a3a56c005e1316102f22b'),
    14:(('retainbroad','retainmean'),'25a996134f8137aba07efabd169d416196b00bf1'),
    15:(('protect','protectret'),'d54c0b8e42dcb58697281ed61bba7f6a0690f8c2'),
    16:(('strata','stratarisk'),'861a517c689aabfcbb70098de85326090c7b0250'),
    17:(('weaklong','celllong'),'8f603144cbf82972cb2b45577990ec05d71e0260'),
}


def candidate(source,base,wave):
    cfg=resolve(wave)
    assert source['wave']==wave and source['baseline']==BASELINE
    validate_host(source,cfg)
    winner=validate(source,base,cfg['order'])
    if winner is None:
        return None
    from slate_confirm import seed_pair, tables
    assert source['net'][winner]>0
    t=Trial(winner,seed_pair(wave)[0],1000)
    assert t.entropy==0 and t.control.name=='ordinary'
    return dict(wave=wave,method=winner,control='ordinary',updates=1000,entropy=0.,
                start=START,classifier=None if winner in ONLINE and winner not in BANDS else SAFETY,
                first_seeds=seed_pair(wave),evaluation_seeds=tables(wave),
                order=cfg['order'],net=source['net'][winner],all_gains=source['net'],
                baseline=BASELINE,development=cfg)


def repeat_study(root,wave):
    path=root/'development'/f'wave{wave}'/'plan.json'
    return score(root,wave,digest(path))
