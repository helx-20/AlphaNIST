from gap_replay import parameters,ahead,route


def test():
    records=[]
    def collect(*args,**kw):
        records.append((args,kw))
        return kw['dt']
    for key,every,a,b in [('a',0,.01,.01),('b',0,.01,.0025),('c',2,.0025,.01),('d',2,.0025,.0025)]:
        assert parameters(key)==(8,every)
        assert ahead(key)==b
        f=route(collect,a,b)
        assert f('state','contacts',dt=a,other=36)==b
        assert records[-1]==(('state','contacts'),dict(dt=b,other=36))
        for wrong in [{},{'dt':.00125}]:
            try: f('state',**wrong)
            except (AssertionError,KeyError): pass
            else: raise AssertionError('clock')
    assert len(records)==4
    print('Four routed clock checks and eight rejected inputs passed')


if __name__=='__main__':
    test()
