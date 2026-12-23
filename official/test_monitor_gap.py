"""Check that the training display, completed episodes and reset slots have separate denominators."""
import numpy as np
from monitor_gap import display,extract,snapshot
from test_seed_selection import reject


if __name__=='__main__':
    s=[ [1600,1550,1300,.99] for _ in range(4) ]+[[1792,1700,1200,.75]]
    m=snapshot(s)
    assert m['available']==8192 and m['measured']==7900 and m['full']==6400
    np.testing.assert_allclose(m['mean'],(6200*.99+1700*.75)/7900)
    reject(lambda:snapshot(s[:-1]+[[1792,1200,1201,.7]]))
    coverage=[[256,200,180,9,8] for _ in range(7)]
    local=[[50000,1000,750,100,760] for _ in range(7)]
    merged=(np.array(local)*2).tolist()
    task=[[6000000,100000,90000,8000,90050]]*3+[[7514400,200000,150000,15000,151000],
           np.sum(merged,axis=0).tolist()]
    assert sum(z[0] for z in task)==8192*32*100
    n=sum(z[1] for z in task)
    a=sum(z[4] for z in task)
    logs=['Learning iteration 53999/54001','   Metrics/success_rate: 0.1300',
          'Learning iteration 54000/54001','   Metrics/success_rate: 0.9821',
          f'FIVE_WINDOW 32000 {task}',f'RJ_WINDOW 32000 {merged}',
          'AUDIT 28800 [0, 100, 0, 80, 0] lr 0.1',
          f'AUDIT 32000 [0, {100+n}, 0, {80+a}, 0] lr 0.1']
    for rank in range(2):
        logs.extend([f'FIVE_LOCAL {rank} 32000 {s}',f'RJ_LOCAL {rank} 32000 {local} {coverage}'])
    r=extract(logs,54000,32000)
    assert r['display']==.9821 and display(logs,53999)==.1300
    assert r['window']['pooled']==430500/n and np.isclose(r['window']['macro'],.84)
    assert r['rj45']['available']==3584 and r['rj45']['used']==2800 and r['rj45']['max_completed']==9
    reject(lambda:extract(logs[:-1],54000,32000))
    reject(lambda:extract(logs+[logs[4]],54000,32000))
    bad=logs.copy()
    bad[7]=bad[7].replace(str(100+n),str(101+n))
    reject(lambda:extract(bad,54000,32000))
    reject(lambda:display(logs+['Metrics/success_rate: 0.9822'],54000))
    print('MONITOR_GAP_OK')
