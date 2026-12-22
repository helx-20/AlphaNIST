import numpy as np
from search_outcomes import outcomes,pair,moves


def test_transitions():
    # Safety overrides simultaneous assembly or timeout. Only pure timeouts need 375.
    flags=np.array([[0,0,0,1,1],[1,0,0,1,0],[0,1,0,0,0],
                    [0,0,1,1,1],[0,0,0,0,1]])
    t=np.array([375,5,6,375,375])
    np.testing.assert_array_equal(outcomes(flags,t),[0,1,2,2,3])
    u=np.array([1,2,3,3,0,0,0,2])
    v=np.array([0,0,2,0,0,1,3,3])
    z=moves(u,v)
    assert z['won']==3 and z['lost']==2 and z['net']==1
    assert z['safety_to_clean']==2 and z['clean_to_safety']==1
    assert z['safety_to_timeout']==z['timeout_to_safety']==1
    assert z['matrix'][1][0]==z['matrix'][2][0]==1
    def format_row(x):
        return np.tile(x,(5,1)),np.tile(np.choose(x,[100,3,60,375]),(5,1)),np.tile(np.arange(len(x)),(5,1))
    a,b=format_row(u),format_row(v)
    answer=pair(a,b)
    assert answer['all']['net']==5 and answer['all']['both']==5
    assert answer['all']['mean_actions']==0 and answer['tasks']['rj45']['net']==1
    for f,args in [(outcomes,(flags,t-1)),(moves,(u,v+1)),(pair,(a,(*b[:2],b[2]+1)))]:
        try:
            f(*args)
        except AssertionError:
            continue
        raise ValueError('accepted invalid pair')


def test_original_order():
    from search_outcomes import original_order
    from test_prior_study import rejected
    import prior_study as a
    import cap_study as b
    for spec,other in ((a,b),(b,a)):
        row=dict(host='original',code=spec.CODE,order=list(spec.SLATE),
                 net=dict.fromkeys(spec.SLATE,1),baseline=spec.BASELINE)
        assert original_order(row)==spec.SLATE
        for key,v in [('code',other.CODE),('order',list(other.SLATE)),('host','parallel'),
                      ('baseline','0'*64),('net',dict.fromkeys(reversed(spec.SLATE),1))]:
            rejected(lambda:original_order(dict(row,**{key:v})))


if __name__=='__main__':
    test_original_order()
    test_transitions()
    print('SEARCH_OUTCOMES_OK')
