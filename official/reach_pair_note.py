"""Four endpoints and four pre-cooldown policies, all compared on the same lanes."""
from pathlib import Path
import sys
from reach_note import get, timeline, pct, interval, prior, key, TASK_NAMES


def paired(root,k):
    d=get(root,k,'pair',k+5)
    for m in ('plain','tree'):
        docs,c=timeline(root,k,m,k+5)
        names=docs[k+5]['order']
        for h in names:
            for field in ('counts','training','totals'):
                assert docs[k+5][field][h]==d[field][h]
        for metric,rows in docs[k+5]['pairs'].items():
            for name,row in rows.items():
                for fld in ('net','coefficients','by_task','by_bank'):
                    assert row[fld]==d['pairs'][metric][name][fld]
    return d


def render(d,k):
    counts=d['counts']
    s=d['simultaneous']
    clean=d['pairs']['clean']
    assert set(s)=={'open','endpoint'}
    for kind in s:
        labels=[m+'_'+kind for m in ('plain','tree')]
        assert s[kind]['labels']==labels and s[kind]['metric']=='clean'
        for h in labels:
            a,b=s[kind]['intervals'][h]
            assert abs((a+b)/2-clean[h]['net']/1024)<1e-9
            assert abs((b-a)/2-s[kind]['radius'])<1e-9
    for metric,rows in d['pairs'].items():
        for field in ('net','by_bank','by_task'):
            for kind,tag in [('endpoint','change'),('open','open_change')]:
                h=rows['tree_plain_'+tag][field]
                x,y=(rows[m+'_'+kind][field] for m in ('tree','plain'))
                assert h==(x-y if field=='net' else [a-b for a,b in zip(x,y)])
        assert rows['tree_plain_change']['net']==rows['tree_plain']['net']-rows['tree_plain_previous']['net']
    e,o=(clean['tree_plain_'+m] for m in ('change','open_change'))
    now,past=(clean[h]['net'] for h in ('tree_plain','tree_plain_previous'))
    t=lambda n:f'{(k+n)*1000:,}'
    lines=[f'# 延训到 {t(5)} 轮后，分裂和不分裂相差多少？','',
           f"同样关熵收尾 1,000 轮，分裂组减不分裂组的成功局数差从 {t(1)} 轮的 **{past:+,}** 变为 {t(5)} 轮的 **{now:+,}**。两条路径这段延训的增量相差 **{e['net']:+,} 局**，配对 95% 区间为 {interval(e['macro']['interval'])} 个百分点。",'',
           f"开熵阶段的增量之差为 {o['net']:+,} 局，其余 {e['net']-o['net']:+,} 局来自两组收尾增益变化的差异。两条路径分别从各自关熵前的模型恢复，已经有不同的训练历史。不能把差距全部归因于这一段的分裂操作。",'',
           '| 轮次 | 阶段 | 不分裂 | 加分裂 | 加分裂减不分裂（局） |',
           '|---|---|---:|---:|---:|']
    for j in (0,1,4,5):
        label='开熵' if j in (0,4) else '关熵收尾后'
        a,b=(counts[(prior if j<2 else key)(k,m,k+j)]['clean'] for m in ('plain','tree'))
        lines.append(f'| {t(j)} | {label} | {pct(a)} | {pct(b)} | {b-a:+,} |')
    lines.extend(['','## 每组多训 4,000 轮的变化','',
                  '关熵终点和开熵检查点分别计算。每种比较的同时 95% 区间覆盖该比较下的两条训练路径，使用相同初态槽上的最大绝对偏差。区间单位为百分点，成功和失败均为局数。','',
                  '| 对照 | 组别 | 成功差 | 同时区间 | 安全失败差 | 纯超时差 |',
                  '|---|---|---:|---:|---:|---:|'])
    for kind,a,b in [('endpoint',1,5),('open',0,4)]:
        for m,title in [('plain','不分裂'),('tree','加分裂')]:
            name=m+'_'+kind
            z,f,g=(d['pairs'][metric][name]['net'] for metric in ('clean','safety','timeout'))
            assert z+f+g==0
            lines.append(f"| {t(a)} → {t(b)} | {title} | {z:+,} | {interval(s[kind]['intervals'][name])} | {f:+,} | {g:+,} |")
    lines.extend(['','## 分裂组减不分裂组','',
                  '两次终点差直接相减，得到终点增量之差。开熵增量之差同理。各行给出单项 95% 区间。','',
                  '| 比较 | 成功差 | 区间 | '+' | '.join(TASK_NAMES)+' |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|'])
    for h,name in [('tree_plain_previous',t(1)+' 轮'),('tree_plain',t(5)+' 轮'),
                   ('tree_plain_change','终点增量之差'),('tree_plain_open_change','开熵增量之差')]:
        z=clean[h]
        lines.append('| '+' | '.join([name,f"{z['net']:+,}",interval(z['macro']['interval']),*[f'{x:+,}' for x in z['by_task']]])+' |')
    lines.extend(['','每个模型独立测试固定五库的 102,400 局，五任务等权。按表和任务分层，对 37,530 个初态槽配对重抽 5,000 次，同一槽的重复局共同抽取。区间不包含训练随机性。固定测试库已多次使用，每组只有一条训练路径。','',
                  f'[不分裂曲线](REACH{k+5}_PLAIN_CN.md) · [分裂曲线](REACH{k+5}_TREE_CN.md) · [逐槽配对汇总](reach{k+5}pair{k+5}.json) · [复算](reach_report.py)'])
    return '\n'.join(lines)


if __name__=='__main__':
    k=int(sys.argv[2])
    print(render(paired(Path(sys.argv[1]),k),k))
