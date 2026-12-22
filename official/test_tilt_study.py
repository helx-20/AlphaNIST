"""Check fixed counting rules and tie order."""
from tilt_study import SLATE,CONFIG,SEEDS,BANKS,nominate
from cause_tilt import TILTS
from search_trial import Trial


if __name__=='__main__':
    assert CONFIG==TILTS and SEEDS==[114,116] and BANKS==list(range(2462000,2462400,100))
    for m in SLATE:
        for s in [66,966,*SEEDS]:
            t=Trial(m,s,128 if s==966 else 1000)
            assert t.arm=='control' and t.entropy==0
    counts=dict.fromkeys(SLATE,90)
    assert nominate(dict(counts,ordinary=90))[1] is None
    assert nominate(dict(counts,ordinary=89))[1]=='hazards'
    assert nominate(dict(counts,ordinary=89,latehazard=91))[1]=='latehazard'
    print('TILT_STUDY_OK')
