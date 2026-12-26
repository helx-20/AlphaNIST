"""Render the two-law report from artificial complete records. Do not substitute illustrative values."""
from contextlib import redirect_stdout
from io import StringIO
from failure_joint_note import render, size_balance
from test_failure_joint import inputs
from failure_joint import table
from failure_stats import data,inference,LAWS


def run():
    cases={}
    arrays=[]
    for j,t in enumerate(LAWS):
        m,f=inputs(j,'formal')
        x=data(f,m)
        arrays.append(x)
        cases[t]=table(x,f)
    v=inference(*arrays,reps=300)
    d=dict(tables=cases,estimates=v,mean_square_ratio=1.05)
    assert 'success' in cases['ten']['moments']['classes']
    c=cases['ten']['moments']['classes']
    original=c['safety']['weighted_rms'][0]
    c['safety']['weighted_rms'][0]=original*2.
    try:size_balance(c,0)
    except AssertionError:pass
    else:raise AssertionError('forged per-episode magnitude')
    c['safety']['weighted_rms'][0]=original
    a=StringIO()
    with redirect_stdout(a):
        render(d)
    s=a.getvalue()
    assert '10,000' not in s and '300 次' in s
    assert '各占一半时的 r' in s
    assert '均方根' in s and '方差' in s
    for t in ('十档','逐槽'):
        for r in ('N','I','M','U'):
            assert t+' · '+r in s
    assert 'nan' not in s and 'inf' not in s and '成本 × 二阶矩' in s
    print('Artificial rendering used all three confidence families and both cost baselines')


if __name__=='__main__':
    run()
