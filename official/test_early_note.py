"""Exercise all report tables with synthetic panels. Never read a simulator or five-bank result."""
import contextlib,io,json
import numpy as np
import torch
import early_note as m
from early_evidence import inspect
from early_stats import vector,cohort,analyze,WIDTH
from test_early_evidence import make


def test():
    torch.set_num_threads(2)
    pool=[inspect(*make(j,32 if j%3 else 1),False) for j in range(12)]
    groups={t:[] for t in m.AGES}
    records=[]
    data=[]
    for i in range(512):
        rows=[]
        for rank in range(2):
            t=m.AGES[i%4]
            u=pool[(i+4*rank)%12]
            groups[t].append(u)
            rows.append(vector(u))
            records.append(dict(index=9000+i,rank=rank,age=t,union=len(u['w']),sha=f'{i}_{rank}'))
        data.append(np.mean(rows,0))
    x=np.array(data)
    fake=dict(mode='formal',count=len(x),rules=list(m.RULES),tasks=list(m.TASKS),columns=list(m.CREDIT),
              age=list(m.AGES),price=m.PRICE,version=m.CODE,policy=m.POLICY,center=m.PIN,head=m.FITTED,
              fit=m.FIT_LOG,prior=m.FIRST,table=m.LAW,risk=m.RISK,nets=m.NETS,errors={'gae':0.},
              by_age={str(t):cohort(g) for t,g in groups.items()},records=records,measure=x.tolist(),
              stats=analyze(x.reshape(4,32,4,WIDTH).transpose(0,2,1,3)))
    obj=json.loads(json.dumps(fake,allow_nan=False))
    f=io.StringIO()
    with contextlib.redirect_stdout(f):
        m.describe(obj,False)
    report=f.getvalue()
    assert '五任务成功率' in report and report.count('RJ45')==4 and 'nan' not in report
    obj['by_age']['8']['rules']['ratio']['tasks'][0]['d']+=1.
    try:
        m.checked(obj)
    except AssertionError:
        pass
    else:
        raise AssertionError('inconsistent task cost was accepted')
    print('Full synthetic panel, stratified bootstrap, task/cross/flag tables and negative control OK')


if __name__=='__main__':
    test()
