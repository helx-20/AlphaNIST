from five_report import summarize, TASKS


def test_rj45():
    n=512*5
    r=dict(sha='sample',factor=.9,flags=['abnormal','assembly_contact_force','oob','success','time_out'],
           names=list(TASKS),lane=list(range(n-1)),excluded=1,task=[i//512 for i in range(n-1)],
           tag=[0]*(n-3)+[1,2],length=[350]*(n-1),
           outcome=[[0,0,0,1,0]]*(n-3)+[[0,0,0,0,1],[1,0,0,1,0]])
    d=summarize(dict(info=dict(tasks=list(TASKS),tags=list('abcdefg')),
                     trials=[dict(r,seed=i) for i in range(64)]))
    quick=summarize(dict(info=dict(tasks=list(TASKS),tags=list('abcdefg')),quick_per_task=4096,
                         trials=[dict(r,seed=i) for i in range(8)]))
    assert quick['tasks']['rj45']['excluded']==8 and quick['macro']==d['macro']
    g=d['rj45_by_start']
    assert g[0]['rate']==1 and g[1]['timeout_only']==64 and g[2]['rate']==0
    assert g[3]['rate'] is None and d['tasks']['rj45']['excluded']==64
    assert d['tasks']['rj45']['rate']==509/511


if __name__=='__main__':
    test_rj45()
