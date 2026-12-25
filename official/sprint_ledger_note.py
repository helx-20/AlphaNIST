"""Cross-check the training side of the eight-point split study, independent of test outcomes."""
from pathlib import Path
import json
import sys
import numpy as np
from renew_binary import total,finish
from renew_traffic import digest
from sprint_ledger import AGES,METHODS,audit,parents,check,NEW

TITLES={'plain':'不分裂','price':'旧版','sprint':'新版'}
INTERVAL={74:'72–76',76:'76–80'}
STEPS=2*4096*32*4000


def close(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k,v in a.items():
            close(v,b[k])
    elif isinstance(a,(tuple,list)):
        for x,y in zip(a,b,strict=True):
            close(x,y)
    elif isinstance(a,float):
        np.testing.assert_allclose(a,b,atol=1.e-13,rtol=5.e-10)
    else:
        assert a==b


def reducer(x):
    assert len(x['tasks'])==5 and len(x['periods'])==4 and len(x['ranks'])==2
    ages=[]
    for field,size in [('tasks',5),('periods',4),('age_parts',5)]:
        parts=[total(pair) for pair in zip(*(r[field] for r in x['ranks']),strict=True)]
        assert len(parts)==size
        close(finish(total(parts)),x['all'])
        if field=='age_parts':
            ages=parts
        else:
            close([finish(r) for r in parts] if field=='periods' else parts,x[field])
    return ages


def trace(row,table,key):
    t=row['traffic']['groups'][key]
    parts=t['by_task']
    a=t['total']
    assert len(parts)==5 and a['total_steps']==STEPS==table['total']['steps']
    for field in parts[0]:
        close(sum(r[field] for r in parts),a[field])
    assert a['replaced']==a['selected']
    assert a['raw']==a['safety']+table['total']['timeout']
    for task,r in zip(table['total']['by_task'],parts,strict=True):
        assert task[2:]==[r['raw'],r['safety']]
        assert r['raw']==r['roots']+r['extra']
        assert 0<=r['cross_steps']<=r['steps']<=342*r['selected']
    u=row['time'][key]
    assert u['log']==table['log'] and u['stem']==table['stem']
    assert len(u['training'])==2 and 0<u['seconds']<=min(u['training'])+4
    assert [r['end'] for r in u['rows']]==list(range(table['age']-3000,table['age']+1,1000))
    for field in ('collect','learn'):
        assert abs(sum(x[field] for x in u['rows'])-u[field])<.003
    b=row['binary']['groups'][key]
    close(reducer(b),row['selected_ages'][key])
    if key!='plain':
        g=row['gate']['groups'][key]
        close(total(g['ranks']),g['total'])
        z=g['total']
        assert z['same_steps']+z['cross_steps']==z['steps']
        assert z['censored']==a['censored']
        assert 0<=z['vetoes']<=z['pre_space_vetoes']


def parse(root,first):
    def get(name):
        return json.loads((root/name).read_bytes())
    z=get(f'sprintLedgerS{first}U4000.json')
    assert (z['updates'],z['seed'])==(4000,first)
    assert z['decision']==digest(root/'sprintGate76.json')
    cfg=get('sprintGate76.json')
    assert cfg['train'] is True and cfg['scorer']==NEW and cfg['age']==8 and cfg['source']=='new8'
    assert cfg['limit']==z['limit'] and cfg['frozen']*5==cfg['limit']*4
    assert cfg['limit'] in (5,10,20,40)
    assert [list(r) for r in AGES]==z['bands']
    assert z['traffic']['tasks']==z['binary']['tasks']
    assert set(z['previous'])==(set(METHODS) if first==76 else set())
    tags={}
    for k,name in METHODS.items():
        f=f'{name}S{first}U4000.json'
        t=tags[k]=get(f)
        assert t['stem']+'.json'==f and z['receipts'][k]==digest(root/f)
        audit(t,k,first,4000,z['limit'])
        if first==76:
            back=f'{name}S74U4000.json'
            assert z['previous'][k]==digest(root/back)
            parents(get(back),t)
        for col in ('sim','bank','ticks')+(('initial','start','first','initial_lr','reference') if first==74 else ()):
            assert t[col]==tags['plain'][col]
        trace(z,t,k)
    check(z,tags)
    return z


def pool(group):
    terms=[r['binary']['groups'][k] for r,k in group]
    rows=total([q for b in terms for q in b['tasks']])
    return finish(rows)


def fmt_rate(a,b):
    return f'{a/b:.2%}' if b else '—'


def report(runs):
    latest=runs[-1]
    cap=latest['limit']
    assert len(runs) in (1,2) and all(r['decision']==runs[0]['decision'] for r in runs)
    assert all(r['seed']==74+2*i for i,r in enumerate(runs))
    if len(runs)==2:
        assert latest['previous']==runs[0]['receipts']
    assert all(r['traffic']['tasks']==runs[0]['traffic']['tasks'] for r in runs)
    duration=len(runs)*4000
    timeline=[(INTERVAL[r['seed']],[r]) for r in runs]
    if len(runs)==2:
        timeline.append(('合计',runs))
    def stat(k):
        return total([r['traffic']['groups'][k]['total'] for r in runs])
    s=stat('sprint')
    u=stat('plain')
    old=stat('price')
    early=total([r['selected_ages']['sprint'][1] for r in runs])
    selected=pool([(r,'sprint') for r in runs])
    lines=['# 同样的仿真步数如何分给开局和分裂','',
           f"**累计 {duration:,} 轮，新版在 {s['selected']:,} 个开局借道，各增加一路，共占 {s['steps']:,} 步（{s['steps']/s['total_steps']:.2%}）。** 旧版占 {old['steps']/old['total_steps']:.2%}。与不分裂相比，新版实际开局数变化 {s['acted']-u['acted']:+,}，至少失败一次的开局数变化 {s['roots']-u['roots']:+,}。",'',
           f"三组都从同一个 72 千轮模型出发。旧版允许从局龄 32 步开始分裂，每次每卡上限 20。新版改用重新拟合的分裂头，从 8 步开始，按[事先登记的筛选结果](sprintGate76.json)每次每卡最多 {cap} 个。两者都每 8 步检查，最多占用当步自然重置道的一半，每个开局最多二分一次。",'',
           '## 训练记录中的开局和失败','',
           '每四千轮固定 1,048,576,000 个仿真步。开局按至少执行过一次动作的原始抽样计，重复抽到同一个初态分别计，借道替换后未执行动作的抽样不计。失败按自然终止计，两路都失败贡献一条额外失败。记录结束时尚在跑的局仍计已用步数，未出的结局不算失败。各行都保留实际抽样分布。','',
           '| 千轮 | 方法 | 开局 | 至少一路失败的开局 | 额外失败 | 总失败 | 其中安全失败 | 每万步总失败 | 每万步失败开局 |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for section,items in timeline:
        for k,label in TITLES.items():
            d=total([r['traffic']['groups'][k]['total'] for r in items])
            assert d['raw']==d['roots']+d['extra']
            v=d['total_steps']/1.e4
            fields=' | '.join(f"{d[h]:,}" for h in ['acted','roots','extra','raw','safety'])
            lines.append(f"| {section} | {label} | {fields} | {d['raw']/v:.3f} | {d['roots']/v:.3f} |")
    lines.extend(['','## 从名额到真实副本','',
                  '按候选不足、可借道不足、可用名额内净分非正的顺序扣减，三列加实际借道数等于名额上限总数。跨段步数只计副本离开分裂所在的 32 步采样段后继续执行的部分。','',
                  '| 千轮 | 方法 | 名额上限合计 | 候选不足 | 借道不足 | 净分未过 | 实际借道 | 副本步数 | 占总步数 | 副本跨段步数 |',
                  '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for section,items in timeline:
        for k in ['price','sprint']:
            d=total([r['gate']['groups'][k]['total'] for r in items])
            fields=' | '.join(f"{d[h]:,}" for h in ['nominal','limited_by_age_or_history','limited_by_space','vetoes','chosen','steps'])
            lines.append(f"| {section} | {TITLES[k]} | {fields} | {d['steps']/(STEPS*len(items)):.2%} | {d['cross_steps']:,} |")
    lines.extend(['','## 首次分裂时机和成败分歧','',
                  '每段按开局时刻截取，只留记录结束前至少有 350 步的原始开局，两路都能观察到终点。以下使用真实局龄，8–31 步包括在采样段中途出生的开局。分歧为一路成功、另一路失败，两路都成功不等于动作或梯度相同。','',
                  f"新版有 {early['split']:,} 对发生在第 8–31 步，占全部完整样本分裂的 {fmt_rate(early['split'],selected['split'])}，占完整样本副本步数的 {fmt_rate(early['actual_copy'],selected['actual_copy'])}。",'',
                  '| 千轮 | 版本 | 已走步数 | 开局对数 | 副本步数 | 平均副本步数 | 一成一败 | 两路均败 | 成败分歧率 |',
                  '|---|---|---|---:|---:|---:|---:|---:|---:|'])
    for r in runs:
        for k in ['price','sprint']:
            for (lo,hi),v in zip(AGES[1:],r['selected_ages'][k][1:],strict=True):
                n=v['split']
                cost=f"{v['actual_copy']/n:.2f}" if n else '—'
                lines.append(f"| {INTERVAL[r['seed']]} | {TITLES[k]} | {lo}–{hi-1} | {n:,} | {v['actual_copy']:,} | {cost} | {v['opposite']:,} | {v['both']:,} | {fmt_rate(v['opposite'],n)} |")
    lines.extend(['','## 若只估计二值失败率，分裂能否抵偿成本','',
                  '同一批完整开局内比较两路平均与随机保留一路。按目标概率除以实际抽样概率加权，分母为原始开局数。每个一成一败的开局将二阶矩分子减少开局权重平方的四分之一，其他开局不变。成本用两路后缀平均长度计算，多走一路后的方差比乘以成本比再减一，负值表示节省。这个计算把开局当作独立样本，只描述该条训练记录内的二值估计，无法反映策略梯度、优化器或成功率的变化。','',
                  '| 千轮 | 版本 | 完整开局 | 完整分裂 | 额外成本 | 需节省的比例 | 估计节省 | 计成本后方差变化 |',
                  '|---|---|---:|---:|---:|---:|---:|---:|'])
    for section,items in timeline:
        for k in ['price','sprint']:
            b=pool([(r,k) for r in items])
            f=b['plain']
            lines.append(f"| {section} | {TITLES[k]} | {b['roots']:,} | {b['split']:,} | {b['overhead']:.3%} | {b['min_saved']:.3%} | {f['saved']:.3%} | {f['cost_adjusted']:+.3%} |")
    lines.extend(['','## 各任务承担的成本','',
                  '合并已完成的训练段。借入道数按原道任务归属，让出道数按被替换的重置归属，两者在全局抵消，单个任务可不同。分裂副本只计实际执行步数。','',
                  '| 任务 | 方法 | 实际开局 | 借入道数 | 让出道数 | 副本步数 | 失败开局 | 其中双败 |',
                  '|---|---|---:|---:|---:|---:|---:|---:|'])
    for i,name in enumerate(runs[0]['traffic']['tasks']):
        for k,label in TITLES.items():
            d=total([r['traffic']['groups'][k]['by_task'][i] for r in runs])
            fields=' | '.join(f"{d[h]:,}" for h in ['acted','selected','replaced','steps','roots','extra'])
            lines.append(f"| {name} | {label} | {fields} |")
    lines.extend(['','## 耗时','',
                  '总用时取每段较慢进程的训练记录，不计环境启动、模型转运和评测。卡时按两个进程时间相加。采样和学习来自逐轮日志之和。各次运行的机器负载不同。','',
                  '| 千轮 | 方法 | 采样（秒） | 学习（秒） | 总用时（小时） | 比不分裂 | 卡时 |',
                  '|---|---|---:|---:|---:|---:|---:|'])
    for section,items in timeline:
        baseline=sum(max(r['time']['plain']['training']) for r in items)
        for k,label in TITLES.items():
            timing=[r['time'][k] for r in items]
            elapsed=sum(max(t['training']) for t in timing)
            usage=sum(sum(t['training']) for t in timing)
            lines.append(f"| {section} | {label} | {sum(t['collect'] for t in timing):,.0f} | {sum(t['learn'] for t in timing):,.0f} | {elapsed/3600:.3f} | {elapsed/baseline-1:+.2%} | {usage/3600:.3f} |")
    links=[f"[{INTERVAL[r['seed']]} 千轮统计](sprintLedgerS{r['seed']}U4000.json)" for r in runs]
    lines.extend(['','以上是已经进行的训练路径，尾部截取只用于完整开局对照。两段使用各自的策略和风险模型，合并时按原始观测累加，无法从这些汇总量分离单独更改打分器、名额或起始局龄的作用。训练提速由[八点判据](SPRINT_CN.md)单独判断。','',
                  ' · '.join(links+['[原始记录核对](sprint_ledger.py)','[二值指标计算](renew_binary.py)'])])
    return '\n'.join(lines)


if __name__=='__main__':
    args=sys.argv
    last=int(args[2])
    assert last in (74,76)
    entries=[parse(Path(args[1]),s) for s in (74,76) if s<=last]
    print(report(entries))
