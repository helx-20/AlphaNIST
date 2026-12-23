"""Use full-sized artificial lanes to check both directions, cross-task totals and the printed intervals."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO

import numpy as np
from finish_note import contrasts,direction,render,PARENTS
from finish_suite import effects,ORDER,ORIGINS
from test_finish_build import rejects


def panel():
    rng=np.random.default_rng(217)
    slots=np.tile(np.arange(4096)//128,(5,5,1))
    totals={}
    records=[dict(models={}) for j in range(5)]
    raw={}
    for m in ORDER:
        y=rng.choice([0,1,2],p=[.99,.008,.002],size=slots.shape)
        raw[m]=(y,np.where(y==2,375,92))
        fields=('by_task','safety','timeout')
        totals[m]={k:(y==i).sum((0,2)).tolist() for i,k in enumerate(fields)}
        totals[m]['success']=sum(totals[m]['by_task'])
        for row,x in zip(records,y,strict=True):
            row['models'][m]={k:(x==i).sum(1).tolist() for i,k in enumerate(fields)}
    report=dict(effects(raw,slots),totals=totals,records=records)
    rejects(contrasts,dict(report,bootstrap=100))
    return report


def test():
    data=panel()
    contrasts(data)
    diff=data['contrasts']
    action=dict(first_eight=8)
    row=dict(common=7100,risk_common=7201,common_with_flat=100,
             risk_actions=dict(before=action,after=action,actions=action))
    streams={m:[dict(row,seed=j) for j in [152,153]] for m in ORIGINS}
    buffer=StringIO()
    with redirect_stdout(buffer):
        render(data,streams,diff['growplain_reset'])
    text=buffer.getvalue()
    assert '58,000，此前不分裂，B 减 A' in text
    assert text.count('8 / 8')==12 and text.count('两起点等权均值')==3
    assert text.count('| — |')==6
    for k in ('split','reset'):
        for a,b,want in ((1,-2,'尚未分清'),(0,2,'尚未分清'),(1,2,'都多成功'),(-1,-1,'都少成功'),(0,0,'都为零')):
            examples={o+'_'+k:dict(clean=dict(net=x)) for o,x in zip(ORIGINS,(a,b),strict=True)}
            assert want in direction(examples,k)
    for f in ('by_bank','by_task','joint'):
        wrong=deepcopy(data)
        wrong['contrasts']['growplain_reset']['clean'][f][0]+=1
        rejects(contrasts,wrong)
    wrong=deepcopy(data)
    wrong['contrasts']['mean_split']['safety']['by_bank'][0]+=1
    wrong['contrasts']['mean_split']['safety']['by_bank'][1]-=1
    rejects(contrasts,wrong)
    wrong=deepcopy(data)
    wrong['contrasts']['growtree_split']['clean']['wins']+=1
    rejects(contrasts,wrong)
    wrong=deepcopy(data)
    wrong['counts'][ORDER[0]]['clean']-=1
    rejects(contrasts,wrong)
    assert len(PARENTS)==3
    print('six-model rendering, direction, mean, wins, totals, table and joint interval checks passed')


if __name__=='__main__':
    test()
