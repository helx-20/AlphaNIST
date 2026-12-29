"""Report the predeclared early or combined recovery contrast, plus outcome timing per task."""
import json
import sys
from hashlib import sha256
from pathlib import Path
import numpy as np
from midway_stream import STEMS,CODES
from half_check import BANDS,ENDINGS

NAMES=['大齿轮','16 毫米销','12 毫米销','8 毫米杆','RJ45']
TITLES={'E':'短局存中点','Z':'短局存中点并加强晚段重开'}


def read(p,h):
    body=p.read_bytes()
    assert sha256(body).hexdigest()==h
    return json.loads(body)


def verify(root,both):
    name='midwayCombo97.json' if both else 'midwayFull97.json'
    d=json.loads((root/name).read_bytes())
    assert d['seed']==(970224 if both else 970208) and d['draws']==5000 and d['slots']==37530
    assert d['trials']==102400 and d['coverage']==.975 and d['family']==len(d['items'])==(15 if both else 10)
    codes=CODES if both else CODES[:3]
    ages=range(85,89)
    assert d['groups']==[[m,a] for a in ages for m in codes]
    base='midwayBoth' if both else 'midwayPoint'
    assert set(d['inputs'])=={f'{base}{a}.json' for a in ages}
    refs=[]
    for a in ages:
        f=f'{base}{a}.json'
        q=read(root/f,d['inputs'][f])
        assert q['at']==1000*a and q['codes']==list(codes) and q['order']==list(q['training'])
        assert len(q['records'])==5 and all(x['gpu']==1 for r in q['records'] for x in r['logs'].values())
        for source,h in q['inputs'].items():
            read(root/source,h)
        refs.extend(q['totals'][n] for n in q['order'])
    proof=json.loads((root/('midwayComboStream88.json' if both else 'midwayStream88.json')).read_bytes())
    assert len(proof['inputs'])==2*len(codes)+1 and proof['at']==88000
    assert set(proof['rows'])==set(codes) and proof['inputs'][f]==d['inputs'][f]
    for src,h in proof['inputs'].items():
        read(root/src,h)
    assert len(refs)==len(d['groups'])
    for j,r in enumerate(refs):
        for k,field in enumerate(('by_task','safety','timeout')):
            assert [group[j] for group in d['counts'][k]]==r[field]
        assert sum(r['by_task'])==r['success']==102400-sum(r['safety'])-sum(r['timeout'])
    for key,x in d['items'].items():
        code,r,w=key.split('_')
        assert code==codes[-1] and r in codes[:-1]
        expected=d['averages'][code][w]-d['averages'][r][w]
        assert abs(expected/1024-x['pp'])<1.e-10
    return d,codes


def table(r,m):
    assert m in TITLES
    assert r['total']['steps']==1048576000 and r['age']==88000 and r['updates']==4000
    assert [z['seed'] for z in r['ranks']]==[80,81]
    rows=np.zeros((6,5,8),np.int64)
    for rank in r['ranks']:
        src=rank['recovery']
        q=src['half']
        assert q['bands']==BANDS and q['endings']==ENDINGS
        assert (q['lead'],q['late_eighths'])=={'E':(8,4),'Z':(24,7)}[m]
        x,d,y,o=(np.asarray(q[k]) for k in ('steps','drawn','closed','open'))
        assert x.shape==d.shape==(7,5,2) and y.shape==(7,5,5) and o.shape==(6,5)
        assert all(z.dtype.kind in 'iu' and (z>=0).all() for z in (x,d,y,o))
        assert not d[0,:,1].any() and not x[(5 if m=='E' else 6):,:,0].any()
        assert x.sum()==rank['steps']==524288000 and d[:,:,1].sum()==src['played']
        assert not y[0,:,1:3].any() and (y.sum(2)<=x.sum(2)).all()
        np.testing.assert_array_equal(y[1:].sum(2)+o,d[1:,:,1])
        assert o.sum()<=4096
        starts=d[1:,:,1]
        steps=x[1:].sum(2)
        assert (steps>=starts).all()
        total=y[1:].sum(0)
        expected=np.column_stack([steps.sum(0),total.sum(1),total[:,0],total[:,1:4].sum(1),total[:,4]])
        np.testing.assert_array_equal(expected,src['per_group'][2])
        rows+=np.concatenate((starts[:,:,None],steps[:,:,None],y[1:],o[:,:,None]),axis=2)
    return rows


def render(root,both):
    d,codes=verify(root,both)
    arm=codes[-1]
    ok=d['status'][arm]
    pos='四点平均对两条对照均有提升。' if ok else '四点平均未能同时超过两条对照。'
    lines=['# '+TITLES[arm]+'能否提高原初态成功率？','',pos+'主看原噪声、起点和训练配置相同的 85–88 千轮评测。每点 102,400 局，99.9% 要求至多 102 次失败。','',
           '## 从原初态开始的评测','',
           'P 是按原库续训，MR 是混合初态加一倍并从失败前八步重开。E 将原第 2–8 步失败的短局也保存，重开时从做完一半动作的状态再试。'+
           ('Z 还将第 33 步起失败的重开概率提高到 7/8，提前到失败前 24 步。Z 减 E 同时改变了两项。' if both else ''),
           '同卡评测五库。对 P、MR 复用同卡的两库，重测另三库，故与旧报表可能略有差别。','',
           '| 轮次 | '+' | '.join(codes)+' |','|---|'+'---:|'*len(codes)]
    def part(c,w):
        n=d['averages'][c][w]
        return f'{n/1024:.4f}%（{102400-n:,.2f}）' if w=='full' else f'{n/1024:.4f}%（{102400-n:,.0f}）'
    windows=[str(i) for i in range(85,89)]+['full']
    for w in windows:
        title='四点平均' if w=='full' else w+' 千'
        lines.append('| '+title+' | '+' | '.join(part(c,w) for c in codes)+' |')
    lines+=['','括号里是失败局数。下表为成功率差，单位为百分点。每项给出同一组内同时 97.5% 区间。两组各使用 2.5% 的错误概率预算。按库和任务分层，37,530 个初态槽共同重抽 5,000 次。区间只反映评测抽样，不含训练重复间的差异。','',
            '| 比较 | 85 千 | 86 千 | 87 千 | 88 千 | 四点平均 |','|---|---:|---:|---:|---:|---:|']
    for b in codes[:-1]:
        def cell(w):
            x=d['items'][arm+'_'+b+'_'+w]
            p=x['joint']
            ci=f"[{p[0]:+.4f}, {p[1]:+.4f}]" if p else '不可估'
            return f"{x['pp']:+.4f} {ci}"
        lines.append('| '+arm+' − '+b+' | '+' | '.join(map(cell,windows))+' |')
    lines+=['','## 重开的训练数据','',
            '只统计已经执行过动作的重开。安全失败分早于、恰在、迟于原来出错的动作编号，沿用原局龄。成功、三类安全失败、纯超时和段末未完相加为起步数。按后来训练中的重开次数计数，同一个档可能被多次读取。该表只解释训练数据的组成，不能当作原初态的成功率。']
    t=table(json.loads((root/(STEMS[88][arm]+'GrowplainS80U4000.json')).read_bytes()),arm)
    for title,rows in zip(['2–7','8','9–32','33–39','40–55','56–350'],t,strict=True):
        lines+=['','### 原第 '+title+' 步失败','',
                '| 任务 | 起步数 | 训练步 | 成功 | 早于 | 同步 | 迟于 | 纯超时 | 段末未完 |','|---|'+'---:|'*8]
        for label,row in zip(NAMES+['合计'],[*rows,rows.sum(0)],strict=True):
            lines.append('| '+label+' | '+' | '.join(f'{x:,}' for x in row)+' |')
    return '\n'.join(lines+['','[预设方案](HALF_TRAIN_CN.md) · [同卡逐点校验](midway_panel.py) · [统计代码](midway_stats.py)'])


if __name__=='__main__':
    assert sys.argv[2] in ('early','both')
    print(render(Path(sys.argv[1]),sys.argv[2]=='both'))
