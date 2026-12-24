from reach_report import prior,record,key,route,check_names,refs,ARMS
from test_reach_source import fail


def test():
    for k in (68,72,96):
        for mode in (*ARMS,'pair','pool'):
            for a in (range(k+1,k+6) if mode in ARMS else [k+5]):
                arms,names,terms=route(k,mode,a)
                x=refs(k,mode,a,names)
                new=[] if mode in ('pair','pool') else [key(k,mode,a)]
                assert set(x)==set(names)-set(new)
                assert all(sum(rule.values())==0 for rule in terms.values())
                if mode in ARMS:
                    assert record(k,mode,a) not in x.values()
                r={}
                for m in arms:
                    p=prior(k,m,k)
                    q=prior(k,m,k+1)
                    r[p]=dict(sha=p,parent='old',age=k*1000,entropy_on=4000,entropy_off=0)
                    r[q]=dict(sha=q,parent='old',age=k*1000+1000,entropy_on=4000,entropy_off=1000)
                    for b in range(k+1,a+1):
                        u=key(k,m,b)
                        r[u]=dict(sha=u,parent=p,age=b*1000,entropy_on=min(b-k,4)*1000,
                                  entropy_off=1000*int(b==k+5),first=[['a'],['b']])
                    if a==k+5:
                        for n in names:
                            value=lambda term:terms[m+'_'+term].get(n,0)
                            assert value('endpoint')==value('open')+value('change')
                if len(arms)>1:
                    for name in names:
                        def v(label):
                            return terms[label].get(name,0)
                        assert v('tree_plain_change')==v('tree_endpoint')-v('plain_endpoint')
                        assert v('tree_plain_change')==v('tree_plain')-v('tree_plain_previous')
                        assert v('tree_plain_open_change')==v('tree_open')-v('plain_open')
                t={n:r[n] for n in names}
                check_names(k,mode,a,t)
                u=key(k,arms[0],a)
                for patch in (dict(parent=prior(k,arms[0],k+1)),dict(sha=prior(k,arms[0],k)),
                              dict(entropy_on=1),dict(first=[['x'],['x']])):
                    fail(check_names,k,mode,a,t|{u:t[u]|patch})
    fail(route,68,'pool',72)
    print('Segment rules, input linkage, matched cooldown and shared streams passed')


if __name__=='__main__':
    test()
