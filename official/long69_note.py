"""Build a compact chronology from verified five-bank contrasts; keep both 65k versions."""
import json
from pathlib import Path
import sys

from fixed_five import TASKS,verify
from long69_source import KINDS,key
from long69_report import PREVIOUS,design

LABELS=dict(moreplain='更新风险，不分裂',moretree='更新风险，加分裂',moreflat='大库均匀 PPO',span='官方自适应 PPO')
DOCS=dict(moreplain='MORE_PLAIN_CN.md',moretree='MORE_TREE_CN.md',moreflat='MORE_FLAT_CN.md',span='SPAN_EVAL_CN.md')


def percent(n):
    return f'{n/1024:.3f}%'


def interval(x):
    a,b=x
    return f'[{a:+.3f}, {b:+.3f}]'.replace('-','−')


def row(result,comparison):
    a=result['pairs']['clean'][comparison]
    v=a['macro']
    assert a['net']==a['won']-a['lost']==sum(a['by_task'])==sum(a['by_bank'])
    return f"{a['net']:+,} | {v['pp']:+.3f} | {interval(v['interval'])}".replace('-','−')


def record(folder,which,age):
    p=folder/f'long69{which}{age//1000}.json'
    d=json.loads(p.read_bytes())
    verify(d)
    g,names,terms=design(which,age)
    assert d['at']==age and d['order']==names and d['group']==list(g) and d['bootstrap']==5000
    assert set(d['counts'])==set(names) and d['machine']=='original'
    assert set(d['pairs'])=={'clean','timeout','safety','by100'}
    for metric,sign in d['pairs'].items():
        assert set(sign)==set(terms)
        for m,value in sign.items():
            assert value['coefficients']==terms[m]
            net=sum(c*d['counts'][k][metric] for k,c in terms[m].items())
            assert value['net']==net==sum(value['by_bank'])==sum(value['by_task'])
            assert abs(value['macro']['pp']-net/1024)<1.e-10
            lo,hi=value['macro']['interval']
            assert -200<=lo<=hi<=200
            if len(terms[m])==2:
                assert net==value['won']-value['lost'] and 0<=value['won']+value['lost']<=102400
    for m,v in d['counts'].items():
        t=d['totals'][m]
        assert v['clean']==t['success'] and v['safety']==sum(t['safety']) and v['timeout']==sum(t['timeout'])
        assert v['clean']+v['safety']+v['timeout']==102400 and 0<=v['by100']<=v['clean']
        assert d['training'][m]['sha']==t['sha']
    return p.name,d


def description(kind):
    if kind=='span':
        return ('从原机官方组第 59,000 轮的策略及 Adam 状态恢复，改在八卡机训练。'
                '全程保留官方熵系数 0.006，重新积累自适应抽样记录，沿用随机初始局龄。五库评估仍在原机执行。')
    return ('从本组第 64,000 轮关熵前的策略及 Adam 状态恢复。'
            '追加训练的第 65,000 轮仍开熵，表中的原 65,000 轮已关熵。两者还相差重启与所用随机数，不能只归因于熵。')


def series(folder,kind,last):
    assert kind in KINDS
    start=59000 if kind=='span' else 64000
    assert start<last<=69000 and last%1000==0
    anchor=PREVIOUS[kind]+str(start//1000)
    rows={}
    common={}
    ref=None
    for t in range(start+1000,last+1,1000):
        file,d=record(folder,kind,t)
        if ref:
            assert verify(ref)==verify(d)
        else:
            ref=d
        rows[t]=(file,d)
        for name in d['order']:
            value=(d['training'][name],d['totals'][name],d['counts'][name],
                   [(e['models'][name],e['logs'][name]) for e in d['records']])
            assert common.setdefault(name,value)==value
        tr=d['training'][key(kind,t)]
        assert tr['parent']==d['training'][anchor]['sha'] and tr['age']==t
        from long69_source import check_schedule
        check_schedule(kind,t,tr)
    assert len({v[1]['sha'] for v in common.values()})==len(common)
    return start,anchor,rows,common


def show(folder,kind,last):
    base,first,rows,s=series(folder,kind,last)
    name=key(kind,last)
    orig=PREVIOUS[kind]+'65' if kind!='span' else first
    _,d=rows[last]
    counts=s[name][2]
    gain=counts['clean']-s[orig][2]['clean']
    old='官方第 59,000 轮' if kind=='span' else '原先关熵后的第 65,000 轮'
    state='已关熵 1,000 轮' if last==69000 and kind!='span' else '开熵'
    print(f"# {LABELS[kind]}，续训到第 {last:,} 轮")
    print()
    print(f"第 {last:,} 轮（{state}）成功 {counts['clean']:,} / 102,400 局，"
          f"五任务等权成功率 **{percent(counts['clean'])}**，与{old}相差 {gain:+,} 局。")
    print()
    print(description(kind))
    if kind=='span' and last>=67000:
        assert [r['logs']['span67']['gpu'] for r in rows[67000][1]['records']]==[1]*5
        print('\n第 67,000 轮测试时，原机另一张卡仍在工作，五张表在开测前都排到了同机编号 1 的 RTX 4090 上。'
              '其余轮次按默认规则把五张表分给两张 4090。第 67,000 轮按两批排队记录核对卡号，每张表只测一次，保留原始结果。')
    print()
    print(f'![{LABELS[kind]}的成功率及两类失败变化](long69{kind}.png)')
    print()
    print('| 轮次 | 熵系数 | 成功局 | 成功率 | 安全失败 | 纯超时 | 100 步内成功 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    def one(k,label,heat):
        c=s[k][2]
        print(f"| {label} | {heat} | {c['clean']:,} | {percent(c['clean'])} | {c['safety']:,} | {c['timeout']:,} | {c['by100']:,} |")
    one(first,f'起点 {base:,}','0.006')
    if kind!='span':
        one(orig,'原 65,000','0')
    for t,(path,_) in rows.items():
        one(key(kind,t),f'[{t:,}]({path})','0.006' if t<=68000 or kind=='span' else '0')
    print()
    print('## 与起点和原终点的逐槽配对差值')
    print()
    print('| 轮次 | 参照 | 净增成功局 | 百分点 | 配对 95% 区间 |')
    print('|---|---|---:|---:|---:|')
    for t,(path,v) in rows.items():
        for k in dict.fromkeys((first,orig,*([key(kind,68000)] if t==69000 else []))):
            comp=key(kind,t)+'_minus_'+k
            label=f'起点 {base:,}' if k==first else '原 65,000' if k==orig else '开熵 68,000'
            print(f'| {t:,} | {label} | {row(v,comp)} |')
    print()
    print(f'## 第 {last:,} 轮相对{old}')
    print()
    print('| 任务 | 成功局 | 成功率 | 成功变化 | 安全失败变化 | 纯超时变化 |')
    print('|---|---:|---:|---:|---:|---:|')
    for j,title in enumerate(TASKS):
        fields=['by_task','safety','timeout']
        change=[s[name][1][f][j]-s[orig][1][f][j] for f in fields]
        assert sum(change)==0
        c=s[name][1]['by_task'][j]
        print(f'| {title} | {c:,} | {100*c/20480:.3f}% | '+' | '.join(f'{v:+,}' for v in change)+' |')
    print()
    print('每个模型在重复使用的固定五库各评测 102,400 局，每项任务 20,480 局。'
          '随机执行，限幅系数 0.9，时限 15 秒。100 步内成功是成功局的子集。'
          '按测试表和任务分层，以初态槽为单位配对重抽 5,000 次。单项区间未校正多次比较，未包含重新训练的随机性。')
    print()
    design_doc='SPAN_CN.md' if kind=='span' else 'MORE_CN.md'
    print(f'[训练设计]({design_doc}) · [原始统计程序](long69_report.py) · [制表](long69_note.py)')


if __name__=='__main__':
    show(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
