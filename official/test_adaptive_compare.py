from adaptive_compare import model_id, verify_report, plan, BANKS, BANK_MANIFEST


def test():
    for k in (55,57,59):
        check=k*1000
        assert model_id(check)=='adaptive'+str(k)
        host,methods=plan(check)
        assert methods==[prefix+str(k) for prefix in ('plain','fixed','fresh')]
        a=dict(wave=check,order=methods,machine=host,trials=102400,manifest=BANK_MANIFEST,
               slots=37530,reference=methods[0])
        def one(m):
            return dict(success=20000,sha='test-'+m,by_task=[4000]*5,safety=[60]*5,timeout=[36]*5)
        a['records']=[dict(seed=seed,models={m:one(m) for m in methods}) for seed in BANKS]
        a['totals']={m:dict(sha='test-'+m,success=100000,macro=100000/102400,by_task=[20000]*5,
                           safety=[300]*5,timeout=[180]*5) for m in methods}
        assert verify_report(a,check)==methods
        for key,value in [('machine','eight'),('order',methods[::-1]),('wave',54000),('reference',methods[1]),
                          ('slots',37529),('records',a['records'][::-1])]:
            try:
                verify_report({**a,key:value},check)
            except AssertionError:
                pass
            else:
                raise AssertionError(key)
    print('ADAPTIVE_COMPARE_OK')


if __name__=='__main__':
    test()
