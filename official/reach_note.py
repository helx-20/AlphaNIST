"""Render a verified extension, explicitly separating the two policies at the overlapping iteration."""
import json
from pathlib import Path
import sys
from fixed_five import STAMP,verify,TASKS
from reach_report import prior,key,route,refs,check_names,digest,record
from reach_source import ARMS

TITLE={'plain':'更新风险，不分裂','tree':'更新风险，加分裂','flat':'均匀 PPO'}
TASK_NAMES=('大齿轮','16 毫米插销','12 毫米插销','8 毫米插杆','RJ45')


def get(root,k,m,a):
    file=record(k,m,a) if m in ARMS else f'reach{k+5}{m}{a}.json'
    d=json.loads((root/file).read_bytes())
    verify(d)
    group,names,rules=route(k,m,a)
    assert d['order']==names and d['group']==list(group) and d['at']==a*1000 and d['start']==k
    assert d['bootstrap']==5000 and d['tasks']==list(TASKS) and d['manifest']==STAMP
    check_names(k,m,a,d['training'])
    assert d['inputs']=={x:digest(root/x) for x in refs(k,m,a,names).values()}
    for h in names:
        r=d['counts'][h]
        assert r['clean']==d['totals'][h]['success']==102400-r['safety']-r['timeout']
        assert d['training'][h]['sha']==d['totals'][h]['sha']
    for metric,hits in d['pairs'].items():
        assert {z:r['coefficients'] for z,r in hits.items()}==rules
        for z,r in hits.items():
            assert r['net']==sum(d['counts'][h][metric]*c for h,c in rules[z].items())
            assert sum(r['by_task'])==sum(r['by_bank'])==r['net']
    return d


def timeline(root,k,m,end):
    report={}
    observed={}
    for a in range(k+1,end+1):
        d=get(root,k,m,a)
        report[a]=d
        for name,x in d['counts'].items():
            value=x,d['training'][name],d['totals'][name]
            assert observed.setdefault(name,value)==value
    counts={h:v[0] for h,v in observed.items()}
    return report,counts


def pct(n):
    return f'{n/1024:.3f}%'


def interval(z):
    return f'[{z[0]:+.3f}, {z[1]:+.3f}]'


def render(root,k,m,end):
    assert m in TITLE and k<end<=k+5
    docs,c=timeline(root,k,m,end)
    d=docs[end]
    clean=d['pairs']['clean']
    start=prior(k,m,k)
    past=prior(k,m,k+1)
    latest=key(k,m,end)
    net=clean[m+'_endpoint']['net']
    label='关熵收尾后' if end==k+5 else '开熵中'
    lines=[f'# {TITLE[m]}，从 {k*1000:,} 轮续训到 {end*1000:,} 轮','',
           f"第 {end*1000:,} 轮（{label}）成功 {c[latest]['clean']:,} / 102,400 局，五任务平均 **{pct(c[latest]['clean'])}**。",'']
    if end==k+5:
        lines.extend([f"较本组原 {(k+1)*1000:,} 轮的 {pct(c[past]['clean'])}，同长度关熵终点相差 **{net:+,} 局**。两段收尾前相差 {clean[m+'_open']['net']:+,} 局，收尾增量相差 {clean[m+'_change']['net']:+,} 局。",''])
    lines.extend([f"原 {(k+1)*1000:,} 轮在最后千轮关熵。新路径从上次关熵前的检查点重启仿真，恢复策略、归一化统计和优化器。新路径到 {(k+4)*1000:,} 轮仍开熵，之后关熵 1,000 轮。重启同时更换了随机数流。",'',
        '| 轮次 | 熵系数 | 成功 | 成功率 | 安全失败 | 纯超时 | 100 步内成功 |',
        '|---|---:|---:|---:|---:|---:|---:|'])
    def add(h,label,coef):
        r=c[h]
        lines.append(f"| {label} | {coef} | {r['clean']:,} | {pct(r['clean'])} | {r['safety']:,} | {r['timeout']:,} | {r['by100']:,} |")
    add(start,f'起点 {k*1000:,}','0.006')
    add(past,f'原 {(k+1)*1000:,}','0')
    for a in docs:
        add(key(k,m,a),f'[新 {a*1000:,}]({record(k,m,a)})','0' if a==k+5 else '0.006')
    lines.extend(['','## 逐槽配对比较','',
         '成功差、各任务和两类失败均按局数统计，失败数负值表示减少。区间为成功率差的单项 95% 区间，单位为百分点。各任务各 20,480 局。','',
         '| 比较 | 成功差 | 区间 | '+' | '.join(TASK_NAMES)+' | 安全失败 | 纯超时 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
    titles={'start':'最新减起点','endpoint':'最新减原关熵终点','adjacent':'最新减上千轮','open':'关熵前两点之差',
            'change':'两次收尾增量之差','late':'开熵后 3,000 轮'}
    for suffix,title in titles.items():
        name=m+'_'+suffix
        if name not in clean:
            continue
        r=clean[name]
        z=[*r['by_task'],d['pairs']['safety'][name]['net'],d['pairs']['timeout'][name]['net']]
        lines.append('| '+' | '.join([title,f"{r['net']:+,}",interval(r['macro']['interval']),*[f'{n:+,}' for n in z]])+' |')
    lines.extend(['','五库多次用于开发。按表和任务分层，用 37,530 个初态槽配对重抽 5,000 次，不包含训练随机性。每次评测只执行当次策略，动作随机采样后限幅至 0.9 倍，时限 15 秒，剔除整局求解故障。','',
            '[延长方案](REACH_CN.md) · [起点核对](reach'+ARMS[m]+str(k)+'.json) · [复算程序](reach_report.py)'])
    return '\n'.join(lines)


if __name__=='__main__':
    print(render(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],int(sys.argv[4])))
