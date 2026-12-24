"""Cross-check and render an extension with live entropy throughout."""
import json
from pathlib import Path
import sys
from fixed_five import STAMP,verify,TASKS
from steady_report import prior,key,route,refs,check_names,digest
from steady_source import ARMS
from grow_progress import same

TITLE={'plain':'更新风险，不分裂','tree':'更新风险，加分裂'}
TASK_NAMES=('大齿轮','16 毫米插销','12 毫米插销','8 毫米插杆','RJ45')


def record(k,m,a):
    key(k,m,a)
    return f'steady{k+4}{m}{a}.json'


def get(root,k,m,a):
    file=record(k,m,a)
    d=json.loads((root/file).read_bytes())
    verify(d)
    group,names,rules=route(k,m,a)
    assert d['order']==names and d['group']==list(group) and d['at']==a*1000 and d['start']==k
    assert d['bootstrap']==5000 and d['tasks']==list(TASKS) and d['manifest']==STAMP
    check_names(k,m,a,d['training'])
    assert d['inputs']=={x:digest(root/x) for x in refs(k,m,a,names).values()}
    for name,path in refs(k,m,a,names).items():
        same(d,json.loads((root/path).read_bytes()),[name])
    for h in names:
        r=d['counts'][h]
        assert r['clean']==d['totals'][h]['success']==102400-r['safety']-r['timeout']
        assert d['training'][h]['sha']==d['totals'][h]['sha']
    for metric,hits in d['pairs'].items():
        assert {z:r['coefficients'] for z,r in hits.items()}==rules
        for z,r in hits.items():
            assert r['net']==sum(d['counts'][h][metric]*c for h,c in rules[z].items())
            assert sum(r['by_task'])==sum(r['by_bank'])==r['net']
            assert abs(r['macro']['pp']-r['net']/1024)<1.e-10
            if metric=='clean':
                assert r['net']==r['won']-r['lost']
                assert r['by_task']==[sum(d['totals'][h]['by_task'][i]*c for h,c in rules[z].items()) for i in range(5)]
                assert r['by_bank']==[sum(b['models'][h]['success']*c for h,c in rules[z].items()) for b in d['records']]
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
    assert m in TITLE and k<end<=k+4
    docs,c=timeline(root,k,m,end)
    d=docs[end]
    clean=d['pairs']['clean']
    start=prior(k,m)
    latest=key(k,m,end)
    delta=clean[m+'_start']
    lines=[f'# {TITLE[m]}，从 {k*1000:,} 轮续训到 {end*1000:,} 轮','',
           f"第 {end*1000:,} 轮成功 {c[latest]['clean']:,} / 102,400 局，五任务平均 **{pct(c[latest]['clean'])}**。与本段起点相比，成功局数变化为 **{delta['net']:+,}**。",'',
           f"从本组第 {k*1000:,} 轮恢复策略、归一化统计、优化器和最新的风险模型。重启仿真并更换随机数流，全程使用 0.006 的熵系数。第 {(k+2)*1000:,} 轮更新的风险表供本段后半程抽样，第 {(k+4)*1000:,} 轮生成的表留给下一段。",'',
        '| 轮次 | 熵系数 | 成功 | 成功率 | 安全失败 | 纯超时 | 100 步内成功 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    def add(h,label,coef):
        r=c[h]
        lines.append(f"| {label} | {coef} | {r['clean']:,} | {pct(r['clean'])} | {r['safety']:,} | {r['timeout']:,} | {r['by100']:,} |")
    add(start,f'起点 {k*1000:,}','0.006')
    for a in docs:
        add(key(k,m,a),f'[{a*1000:,}]({record(k,m,a)})','0.006')
    lines.extend(['','## 逐槽配对比较','',
         '成功差、各任务和两类失败均按局数统计，失败数负值表示减少。区间为成功率差的单项 95% 区间，单位为百分点。各任务各 20,480 局。','',
         '| 比较 | 成功差 | 区间 | '+' | '.join(TASK_NAMES)+' | 安全失败 | 纯超时 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
    titles={'start':'最新减本段起点','adjacent':'最新减上千轮'}
    for suffix,title in titles.items():
        name=m+'_'+suffix
        if name not in clean:
            continue
        r=clean[name]
        z=[*r['by_task'],d['pairs']['safety'][name]['net'],d['pairs']['timeout'][name]['net']]
        lines.append('| '+' | '.join([title,f"{r['net']:+,}",interval(r['macro']['interval']),*[f'{n:+,}' for n in z]])+' |')
    lines.extend(['','五库多次用于开发。按表和任务分层，用 37,530 个初态槽配对重抽 5,000 次，不包含训练随机性。每次评测只执行当次策略，动作随机采样后限幅至 0.9 倍，时限 15 秒，剔除整局求解故障。','',
            '[延长方案](REACH_CN.md) · [起点核对](reach'+ARMS[m]+str(k)+'.json) · [复算程序](steady_report.py) · [开熵三组走势](OPEN_TREND_CN.md)'])
    return '\n'.join(lines)


if __name__=='__main__':
    print(render(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],int(sys.argv[4])))
