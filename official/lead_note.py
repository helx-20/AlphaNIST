"""Render the primary T8 and T24 comparisons and the read history under each policy."""
import json
import sys
from hashlib import sha256
from pathlib import Path
import numpy as np
from lead_stream import STEMS

ARMS=('P','M','MR','T8','T24')
PAIRS={'T8_MR':'T8 − MR','T24_MR':'T24 − MR','T24_T8':'T24 − T8','T8_P':'T8 − P','T24_P':'T24 − P'}
NAME='leadFull97.json'


def read(p,h):
    body=p.read_bytes()
    assert sha256(body).hexdigest()==h
    return json.loads(body)


def verify(root):
    d=json.loads((root/NAME).read_bytes())
    assert d['seed']==9708324 and d['draws']==5000 and d['slots']==37530 and d['trials']==102400
    assert d['family']==len(d['items'])==25
    ages=range(85,89)
    assert d['groups']==[['start',84]]+[[m,a] for a in ages for m in ARMS]
    assert set(d['inputs'])=={f'leadPoint{a}.json' for a in ages}
    refs=[]
    for a in ages:
        f=f'leadPoint{a}.json'
        q=read(root/f,d['inputs'][f])
        assert q['at']==1000*a
        if a==85:
            refs.append(q['totals'][q['order'][0]])
        assert q['totals'][q['order'][0]]==refs[0]
        refs.extend(q['totals'][n] for n in q['order'][1:])
    for a in (88,):
        proof=json.loads((root/f'leadStream{a}.json').read_bytes())
        assert len(proof['inputs'])==11 and proof['at']==a*1000
        assert set(proof['rows'])==set(ARMS)
        for f,h in proof['inputs'].items():
            read(root/f,h)

    assert len(refs)==len(d['groups'])
    for j,r in enumerate(refs):
        for k,field in enumerate(('by_task','safety','timeout')):
            assert [group[j] for group in d['counts'][k]]==r[field]
        assert sum(r['by_task'])==r['success']==102400-sum(r['safety'])-sum(r['timeout'])
    return d


def cell(x):
    pair=x['joint']
    ci=f"[{pair[0]:+.4f}, {pair[1]:+.4f}]" if pair else '区间不可估'
    return f"{x['pp']:+.4f} {ci}"


BANDS=['from_start','9_32','33_39','40_55','56_350']


def table(r,m):
    assert r['total']['steps']==1048576000 and r['age']==88000 and r['updates']==4000
    assert [z['seed'] for z in r['ranks']]==[80,81]
    steps=np.zeros((5,2),np.int64)
    draws=np.zeros((5,2),np.int64)
    fails=np.zeros((5,2,2),np.int64)
    for row in r['ranks']:
        src=row['recovery']
        q=src['late']
        assert q['bands']==BANDS and q['lead']=={'T8':8,'T24':24}[m]
        x,d,y=(np.asarray(q[k]) for k in ('steps','drawn','fail'))
        assert x.shape==d.shape==(5,5,2) and y.shape==(5,5,2,2)
        assert all(z.dtype.kind in 'iu' and (z>=0).all() for z in (x,d,y))
        assert not d[0,:,1].any() and not x[(3 if m=='T8' else 4):,:,0].any()
        assert x.sum()==row['steps']==524288000 and d[:,:,1].sum()==src['played']
        assert (y.sum(3)<=x).all() and not y[:,:,0,1].any()
        prior=np.array(src['per_group'])
        starts=np.array(src['starts'])
        assert prior.shape==(3,5,5) and starts.shape==(4,5)
        assert starts.sum()==d.sum()+4096
        np.testing.assert_array_equal(d[1:,:,1].sum(0),starts[3])
        np.testing.assert_array_equal(d[1:,:,0].sum(0),starts[2])
        np.testing.assert_array_equal(x[0].sum(1),prior[:2,:,0].sum(0))
        np.testing.assert_array_equal(x[1:].sum((0,2)),prior[2,:,0])
        np.testing.assert_array_equal(y[0].sum(1),prior[:2,:,3:].sum(0))
        np.testing.assert_array_equal(y[1:].sum((0,2)),prior[2,:,3:])
        steps+=x.sum(1)
        draws+=d.sum(1)
        fails+=y.sum(1)
    assert steps.sum()==1048576000
    return steps,draws,fails


def use(root):
    print('\n## 实际练到多少晚段动作\n')
    print('按原局动作编号，前 32 步算早段，第 33 步起算晚段。下表的动作和失败数都按每百万训练步折算。'
          '每组总步数为 1,048,576,000，两卡一起计。纯超时与安全失败互斥。\n')
    print('| 组 | 起点或原失败步 | 有档并抽签的局数 | 实际读档率 | 早段动作 | 晚段动作 | 晚段安全失败 | 纯超时 |')
    print('|---|---|---:|---:|---:|---:|---:|---:|')
    total={}
    for m in ('T8','T24'):
        f=STEMS[88][m]+'GrowplainS80U4000.json'
        x,d,y=table(json.loads((root/f).read_bytes()),m)
        scale=1.e6/1048576000
        for j,name in enumerate(['从头走','9–32','33–39','40–55','56–350','合计']):
            r=j if j<5 else slice(None)
            draws=d[j] if j<5 else d[1:].sum(0)
            n=draws.sum()
            offer,rate=(f'{n:,}',f'{draws[1]/n:.2%}') if j and n else ('—','—')
            values=[z[r].sum()*scale for z in (x[:,0],x[:,1],y[:,1,0],y[:,1,1])]
            print(f'| {m} | {name} | {offer} | {rate} | '+' | '.join(f'{v:,.1f}' for v in values)+' |')
        total[m]=x[:,1].sum()*scale
    print(f'\nT24 减 T8 每百万步的晚段动作差为 {total["T24"]-total["T8"]:+,.1f}。'
          '读档率的分母含有档却从头走的开局，且至少执行过一次动作。从头走一行汇总所有从原初态执行的动作。'
          '例如在第 40 步失败，提前 8 步重开后从第 33 步起走，提前 24 步则从第 17 步起走。'
          '这里按实际执行的数据统计，两组训练中存下的状态也会逐渐不同。')


def render(d):
    labels=d['groups']
    by={tuple(k):[sum(group[j] for group in row) for row in d['counts']] for j,k in enumerate(labels)}
    ages=tuple(range(85,89))
    windows={**{str(a):(a,) for a in ages},'full':ages}
    print('# 多读晚段失败的存档和提前重开，能提高成功率吗？\n')
    winners=[m for m in ('T8','T24') if d['status'][m]]
    if winners:
        print('**'+'、'.join(winners)+' 四点平均成功率同时超过固定半概率重开组和原库。**')
    else:
        print('**没有一组能确认四点平均成功率同时超过固定半概率重开组和原库。**')
    direction={'positive':'上升','negative':'下降'}.get(d['items']['T24_T8_full']['direction'])
    print('对晚段失败从提前 8 步改为提前 24 步后，成功率'+direction+'。' if direction else '尚不能确定增加提前量是否会提高成功率。')
    print('\nP 用原库。M 给历史上有成有败的初态加一倍份数。MR 在 M 上增加提前八步重开，有存档就按一半概率读档。T8 和 T24 对第 33 步起的安全失败按 7/8 读档。'
          'T8 保留提前 8 步，T24 改为提前 24 步。原失败第 9–32 步的读档规则不变。五库评测一律从原始初态开始，使用各自原动作噪声。\n')
    print('## 五库评测\n')
    print('每组每点 102,400 局。起点 84 千轮成功率为 %.4f%%。括号内是失败局数。\n'%(by['start',84][0]/1024))
    print('| 千轮 | P | M | MR | T8 | T24 |\n|---|---:|---:|---:|---:|---:|')
    for a in ages:
        row=[by[m,a][0] for m in ARMS]
        print(f'| {a} | '+' | '.join(f'{n/1024:.4f}%（{102400-n:,}）' for n in row)+' |')
    print('| 四点均值 | '+' | '.join(f"{d['averages'][m]['full']/1024:.4f}%" for m in ARMS)+' |')
    best=min((102400-by[m,a][0],m,a) for m in ARMS for a in ages)
    print(f'\n单点最少失败 {best[0]} 局（{best[1]}，{best[2]} 千轮）。'+
          ('已达到 99.9% 的计数线，仍需独立初态确认。' if best[0]<=102 else '未达到每点最多失败 102 局的目标。'))
    print('\n## 成功率差和 95% 同时区间\n')
    print('单位为百分点，正值表示左侧较高。T8−MR 检验多读晚段失败的档，T24−T8 在同样多读时检验增加提前量。\n')
    print('| 比较 | 85 千轮 | 86 千轮 | 87 千轮 | 88 千轮 | 四点均值 |\n|---|---:|---:|---:|---:|---:|')
    for k,label in PAIRS.items():
        print('| '+label+' | '+' | '.join(cell(d['items'][k+'_'+w]) for w in windows)+' |')
    print('\n## 失败来自哪里\n')
    print('每点平均局数，按显示位数四舍五入。两类互斥，安全失败优先计入。\n')
    print('| 组 | 千轮 | 安全失败 | 纯超时 | 失败合计 | 失败数与 P 之比 |\n|---|---:|---:|---:|---:|---:|')
    for w,span in [('full',ages)]:
        def mean(m,t):
            return sum(by[m,a][t] for a in span)/len(span)
        name=str(span[0]) if len(span)==1 else f'{span[0]}–{span[-1]}'
        for m in ARMS:
            s,b,c=[mean(m,t) for t in range(3)]
            assert d['averages'][m][w]==s and b+c==102400-s
            ref=102400-mean('P',0)
            ratio=f'{(b+c)/ref:.3f} 倍' if ref else '不可估'
            print(f'| {m} | {name} | {b:.3f} | {c:.3f} | {b+c:.3f} | {ratio} |')
    print('\n## 读表限制\n')
    print(f"按[实训及统计方案](LEAD_TRAIN_CN.md)，五库五任务分层，同一初态槽的所有道、模型和轮次一起重抽 "
          f"5,000 次，覆盖 37,530 个槽，{d['family']} 项共同计算区间。区间只含评测初态的抽样误差。"
          "P、M 和 MR 复用已有训练，两组新训练均从 84 千轮开始，未重复抽取训练种子。"
          "这里检验最终成功率，未直接测量梯度方差。")
    print(f"\n[汇总数据]({NAME}) · [首批核对](leadStream88.json)")


if __name__=='__main__':
    root=Path(sys.argv[1])
    render(verify(root))
    use(root)
