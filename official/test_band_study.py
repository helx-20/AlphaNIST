"""Audit fixed smoothing strengths, bank identities and tie order."""
from band_study import SLATE,CONFIG,SEEDS,BANKS,agreement,nominate
from risk_bands import FIRST_BANDS as BANDS
from search_trial import Trial


if __name__=='__main__':
    assert CONFIG==BANDS and SEEDS==[102,104] and BANKS==list(range(2459000,2459400,100))
    rows={}
    for k,m in enumerate(SLATE):
        for s in [66,966,*SEEDS]:
            t=Trial(m,s,128 if s==966 else 1000)
            assert t.arm=='control' and t.entropy==0
            if s!=966:
                assert t.control.first==s
        rows[m]=[dict(feature_sha=i,probability_sha=i,group_sha=(i,k==3)) for i in range(2)]
    assert all(all(v) for v in agreement(rows).values())
    rows['band'][0]['group_sha']=None
    rows['bandtotal'][1]['feature_sha']=None
    assert agreement(rows)==dict(feature_sha=[True,False],probability_sha=[True,True],
                                 group_sha=[False,True])
    c=dict.fromkeys(SLATE,90)
    assert nominate(dict(c,ordinary=90))[1] is None
    assert nominate(dict(c,ordinary=89))[1]=='bandweak'
    assert nominate(dict(c,ordinary=89,bandtotal=91))[1]=='bandtotal'
    print('BAND_STUDY_OK')
