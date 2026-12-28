"""Summarize unselected evaluation endpoints, with both directions of turnover."""
from pathlib import Path
import json
import sys

LABEL={'S':'起点','P':'原库','M':'加一倍','MR':'加一倍并重开'}


def describe(v):
    assert v['trials']==102400 and v['slots']==37530 and v['family']==9 and v['seed']==970488
    assert v['draws']==5000 and len(v['items'])==9
    assert set(v['transitions'])==set(LABEL)
    counts=v['successes']
    assert counts['S6']==101793 and counts['S4']==101795
    assert (counts['P4'],counts['M4'],counts['MR4'],counts['MR6'])==(101810,101935,101947,101950)
    assert v['transitions']['MR']['total']==[[101654,213,83],[257,123,5],[36,0,29]]
    assert all(v['items'][m+'4_'+m+'6']['direction']=='unresolved' for m in ('P','M','MR'))
    assert all(v['items'][m+'4_P4']['direction']=='positive' for m in ('M','MR'))
    assert v['items']['MR4_M4']['direction']=='unresolved'
    r=['# 第 88 千轮把推理噪声从六成降到四成','',
       '**进一步降低噪声，三组都没有测出明确的成功率变化。** 加一倍并重开组从 99.5605% 变为 99.5576%，少了 49 次安全失败，同时多了 52 次纯超时。只有 5 局从安全失败直接变为超时。','','同在四成噪声下，加一倍比原库多成功 125 局，加一倍并重开多 137 局。这两个差值的同时区间都高于零。两组互比相差 12 局，区间跨零。','',
       '| 模型 | 噪声 | 成功率 | 失败数 | 安全失败 | 纯超时 |',
       '|---|---:|---:|---:|---:|---:|']
    for m,name in LABEL.items():
        for t in ('6','4'):
            k=m+t
            row=v['totals'][v['labels'][k]]
            n=counts[k]
            assert n==row['success'] and n+sum(row['safety'])+sum(row['timeout'])==102400
            r.append(f"| {name} | {t}成 | {n/1024:.4f}% | {102400-n:,} | {sum(row['safety']):,} | {sum(row['timeout']):,} |")
    r+=['','起点为第 84 千轮。加一倍指把额外的初态份数更多分给历史上有成有败的槽。重开只用于训练，从该槽先前安全失败前八步的状态继续。测试均从原始初态开局，使用各模型自身的八维动作标准差乘以同一倍率。','',
        '## 同槽配对结果','',
        '| 比较 | 净多成功 | 差值（百分点） | 95% 同时区间 |',
        '|---|---:|---:|---:|']
    def title(k):
        return LABEL[k[:-1]]+'（'+k[-1]+'成）'
    for key,o in v['items'].items():
        l,b=key.split('_')
        q=counts[l]-counts[b]
        assert abs(o['pp']-q/1024)<1.e-11
        c=o['joint']
        ci='未估计' if c is None else f'[{c[0]:+.4f}, {c[1]:+.4f}]'
        r.append(f"| {title(l)} 减 {title(b)} | {q:+,} | {o['pp']:+.4f} | {ci} |")
    r+=['','## 同一次试验的结局如何变化','',
        '箭头左边是六成，右边是四成。救回是原来失败而后成功的局数，丢失是原来成功而后失败的局数。同一行的安全失败减少和超时增加可能来自不同试次。','',
        '| 模型 | 救回 | 丢失 | 净多成功 | 安全失败→成功 | 纯超时→成功 | 成功→安全失败 | 成功→纯超时 | 安全失败→纯超时 | 纯超时→安全失败 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for m,name in LABEL.items():
        w=v['transitions'][m]['total']
        add=w[1][0]+w[2][0]
        lost=w[0][1]+w[0][2]
        assert add-lost==counts[m+'4']-counts[m+'6']
        r.append(f'| {name} | {add} | {lost} | {add-lost:+} | {w[1][0]} | {w[2][0]} | {w[0][1]} | {w[0][2]} | {w[1][2]} | {w[2][1]} |')
    r+=['','每组 102,400 局。按[方案](FOUR_SCALE_CN.md)在五库和五任务的 25 层内对 37,530 个初态槽共同重抽 5,000 次。区间只覆盖评测槽抽样。提出这次对照前已看过六成成绩。结果不用于训练或重选轮次，沿用[长训原噪声主比较](LONG_RUN_CN.md)与[六成辅助比较](HUNDRED_SCALE_CN.md)。[逐任务转移、评测摘要和联合统计](fourPanel97.json)']
    return '\n'.join(r).replace('6成','六成').replace('4成','四成')


if __name__=='__main__':
    print(describe(json.loads((Path(sys.argv[1])/'fourPanel97.json').read_bytes())))
