"""Contrast a new endpoint with its predecessor and the earlier measured best."""
import json
from pathlib import Path
import sys
from itertools import combinations
from fixed_five import STAMP,TASKS
from history_window import N,HERE,file
from reach_history import ARMS,OFFICIAL,schedule,source

METHOD={'plain':'不分裂','tree':'加分裂'}


def verify(z):
    assert (z['trials'],z['slots'],z['bootstrap'],z['manifest'])==(N,37530,5000,STAMP)
    assert tuple(z['tasks'])==TASKS
    for f,h in z['inputs'].items():
        assert file(f)[1]==h
    data={x['key']:x for x in z['rows']}
    assert len(data)==len(z['rows'])==len({x['sha'] for x in data.values()})
    for m in ARMS:
        rows=[r for r in data.values() if r['method']==m]
        assert [r['age'] for r in rows]==[a*1000 for a in schedule(rows[-1]['age']//1000)]
        parent=OFFICIAL
        for j,x in enumerate(rows):
            assert parent==x['parent'] and sum(x['by_task'])==x['success']
            assert x['success']+x['safety']+x['timeout']==N
            age=x['age']//1000
            for pre in (True,False):
                f,name=source(m,age,pre)
                assert f in z['inputs']
                d=file(f)[0]
                assert d['totals'][name]['sha']==x['before' if pre else 'sha']
                assert d['training'][name]['parent']==parent
                if not pre:
                    assert name==x['key'] and x['success']==d['totals'][name]['success']
            parent=x['before']
            if j:
                previous=rows[j-1]
                best=max(rows[:j],key=lambda t:t['success'])
                assert z['anchors'][x['key']]==dict(previous=previous['key'],best=best['key'])
    assert len(z['anchors'])==len(data)-2
    assert len(z['contrasts'])==z['comparisons']==len(data)*(len(data)-1)//2
    for a,b in combinations(data.values(),2):
        r=z['contrasts'][b['key']+'-'+a['key']]
        assert r['net']==b['success']-a['success']==round(r['pp']*1024)
        assert r['safety']==b['safety']-a['safety'] and r['timeout']==b['timeout']-a['timeout']
        assert r['simultaneous']==[r['pp']-z['radius'],r['pp']+z['radius']]
    return data


def render(root):
    assert root.resolve()==HERE
    z=file('reachHistory')[0]
    data=verify(z)
    def delta(x,k):
        return z['contrasts'][x['key']+'-'+k]
    def name(x):
        return f"{x['age']:,}"
    def interval(s):
        return f'[{s[0]:+.4f}, {s[1]:+.4f}]'
    def cell(x,k):
        r=delta(x,k)
        return f"{r['net']:+,}　{interval(r['simultaneous'])}"
    lines=['# 延长训练后是否超过本组此前的最好成绩？','',
           '只比较最后 1,000 轮关熵后的终点。每次延长都从关熵前的检查点继续，每个模型单独测试固定五库的 102,400 局，五任务等权。','']
    for m in ARMS:
        rows=[r for r in data.values() if r['method']==m]
        x=rows[-1]
        ref=z['anchors'][x['key']]['best']
        r=delta(x,ref)
        lines.append(f"- **{METHOD[m]}**在第 {name(x)} 轮为 **{x['success']/N:.3%}**，相对本组此前最高的第 {name(data[ref])} 轮，成功局数差为 {r['net']:+,}，成功率差为 {r['pp']:+.4f} 个百分点。")
    lines.extend(['','## 每个终点与两种参照的差','',
        '差值为本次成功局数减参照成功局数。括号内是成功率差的同时 95% 区间，单位为百分点。之前最高若并列，取较早的一次。各组首行没有更早的参照。','',
        '| 方法 | 轮次 | 成功局数 | 成功率 | 比上一点 | 此前最高轮次 | 比此前最高点 |',
        '|---|---:|---:|---:|---:|---:|---:|'])
    for x in data.values():
        row=[METHOD[x['method']],name(x),f"{x['success']:,}",f"{x['success']/N:.3%}"]
        a=z['anchors'].get(x['key'])
        row+=([cell(x,a['previous']),name(data[a['best']]),cell(x,a['best'])] if a else ['—']*3)
        lines.append('| '+' | '.join(row)+' |')
    lines.extend(['','## 同轮次比较','',
                  '以下均为加分裂组减不分裂组，负的失败差表示失败更少。两组从第 54,000 轮起训练路径已不同。','',
                  '| 轮次 | 成功差 | 安全失败差 | 纯超时差 | 成功率差（百分点） | 同时 95% 区间 |',
                  '|---:|---:|---:|---:|---:|---:|'])
    plain={x['age']:x for x in data.values() if x['method']=='plain'}
    for x in data.values():
        if x['method']=='tree' and x['age'] in plain:
            r=delta(x,plain[x['age']]['key'])
            lines.append(f"| {name(x)} | {r['net']:+,} | {r['safety']:+,} | {r['timeout']:+,} | {r['pp']:+.4f} | {interval(r['simultaneous'])} |")
    lines.extend(['','## 区间覆盖哪些比较？','',
       f"本次共 {len(data)} 个终点，区间同时覆盖它们之间的全部 {z['comparisons']} 个两两比较。按测试表和任务分层，将同一初态槽的重复局一起抽取。每次对所有模型抽取相同的槽，保留同一槽的重复次数。对 37,530 个初态槽配对重抽 5,000 次，取每次所有两两差值相对实测值的最大绝对偏差，再取其 95% 分位数作为统一半宽（{z['radius']:.4f} 个百分点）。",'',
       '这张表区分从上次回升与创下新高。区间允许从本表选出之前的最好点作为参照。区间只描述这些已训练模型在测试初态上的差异，没有涵盖训练随机性、此前的模型筛选或后续反复查看再决定是否延长的过程。五张测试表已多次使用。','',
       '[全部区间和逐任务成功数](reachHistory.json) · [统计程序](reach_history.py) · [边界测试](test_reach_history.py) · [训练与评测方案](REACH_CN.md)'])
    return '\n'.join(lines)


if __name__=='__main__':
    print(render(Path(sys.argv[1])))
