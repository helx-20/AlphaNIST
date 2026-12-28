"""Human-readable forward check of frozen and updated initial-state multiplicities."""
import json
from pathlib import Path
import sys

NAMES={'base':'原库','frozen':'固定','recent':'最近八千轮','cumulative':'累计'}
TASKS=['大齿轮','16 毫米销','12 毫米销','8 毫米杆','RJ45']


def avg(row,law,m='all',key='value'):
    return sum(t['measures'][m]['by'][law][key] for t in row['tasks'])*20.


def show(root,last):
    assert last in (92,96,100)
    read=lambda k: json.loads((root/f'historyFit103s{k}.json').read_bytes())
    data=read(last)
    assert list(map(int,data['windows']))==list(range(88,last+1,4))
    for k in range(92,last,4):
        previous=read(k)
        assert all(data['inputs'][a]==v for a,v in previous['inputs'].items())
        assert all(data['windows'][a]==v for a,v in previous['windows'].items())
    base=data['windows']['88']
    assert base['signature']['recent']==base['signature']['cumulative']==base['signature']['frozen']
    row=data['windows'][str(last)]
    score=avg(row,'frozen')
    extra=avg(row,'recent')-score
    r=['# 加份表固定以后，还能覆盖多少成败分歧？','',
       f"第 {last-4}–{last} 千轮的原库训练记录中，按每个初态等权再对五任务平均，先失败后成功的比例为 {avg(row,'base'):.4f}%。按第 84 千轮就固定的份数加权为 {score:.4f}%。每段按最近八千轮记录重算份数，和固定表相差 {extra:+.4f} 个百分点。这里的记录都来自原库训练，**不能按这个差值推算成功率**。",'',
       '## 原库各段分别重算','',
       '同一槽不放回抽两局，只计第一局失败且第二局成功。计入两个顺序时表中分歧率乘二。只在原库已记录的各槽结果上换算权重。段内按终止时刻从中间切为两半。','',
       '| 观察段（千轮） | 加份依据 | 额外加份槽数 | 分歧率 | 同半段 | 跨半段 | 覆盖分歧量 | 失败率 |',
       '|---|---|---:|---:|---:|---:|---:|---:|']
    for age,z in data['windows'].items():
        assert len(z['tasks'])==5 and sum(t['slots'] for t in z['tasks'])==262144
        for name,title in NAMES.items():
            count=sum(t['groups'][name]['added'] for t in z['tasks'])
            a,b,c,d=[avg(z,name,key) for key in ('all','same','cross','failure')]
            cov=f"{avg(z,name,'all','coverage'):.2f}%" if name!='base' else '—'
            r.append(f'| {int(age)-4}–{age} | {title} | {count:,} | {a:.4f}% | {b:.4f}% | {c:.4f}% | {cov} | {d:.4f}% |')
    r+=['','覆盖分歧量指额外加份的槽占该任务原库全部逐槽分歧率之和的比例，再对五任务求平均。累计从第 76 千轮算到观察段开始。不同规则都保留全部初态。','',
        '## 最新一段按任务看','',
        '| 任务 | 原库 | 固定 | 最近八千轮 | 累计 | 最近减固定（百分点） |',
        '|---|---:|---:|---:|---:|---:|']
    for title,t in zip(TASKS,row['tasks'],strict=True):
        v=[t['measures']['all']['by'][k]['value']*100 for k in NAMES]
        r.append('| '+title+' | '+' | '.join(f'{x:.4f}%' for x in v)+f' | {v[2]-v[1]:+.4f} |')
    r+=['','## 核对分母','',
        '下表的缺失数是没有该类配对的初态槽数。缺失分数暂计零，每种表缺失的权重份额和比较范围保存在汇总中。','',
        '| 观察段（千轮） | 完成局数 | 失败局数 | 整段缺失 | 同半段缺失 | 跨半段缺失 |',
        '|---|---:|---:|---:|---:|---:|']
    for a,v in data['windows'].items():
        info=data['inputs'][a]
        n,f,s=info['totals']
        assert all(x+y==w for x,y,w in zip(*info['split'],info['totals'],strict=True))
        missing=[sum(t['slots']-t['measures'][k]['defined'] for t in v['tasks']) for k in ('all','same','cross')]
        r.append(f'| {int(a)-4}–{a} | {n:,} | {f:,} | '+' | '.join(f'{n:,}' for n in missing)+' |')
    r+=['',f'[计算口径](HISTORY_FIT_CN.md)和[逐任务汇总](historyFit103s{last}.json)。同一份原库记录的重加权只描述挑选能力。风险刷新会改变实际抽样概率，步数和策略也会变化。分歧量不等于可降低的梯度方差。这项核对不改变三组长训的数据。']
    return '\n'.join(r)


if __name__=='__main__':
    print(show(Path(sys.argv[1]),int(sys.argv[2])))
