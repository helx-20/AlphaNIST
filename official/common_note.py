"""Render all observed points without substituting diagnostic models in the main graph."""
from pathlib import Path
import json
import sys

from common_outcomes import design,tags,verify,GPU,digest

LABEL={'official':'官方','plain':'风险重采样','gap_change':'两组增量之差'}


def ci(row,k):
    lo,hi=row[k]
    return f'[{lo:+.3f}, {hi:+.3f}]'


def render(root,end):
    ages,cols,rules=design(end)
    fname=f'commonPath{end}.json'
    d=json.loads((root/fname).read_bytes())
    verify(d)
    r=d['contrasts']
    assert d['ages']==list(ages) and d['order']==cols and d['family']==len(r)==len(rules)
    assert all(r[k]['coefficients']==v for k,v in rules.items())
    assert d['draws']==5000 and d['seed']==7341
    for f,h in d['inputs'].items():
        assert digest(root/f)==h
    print('# 固定动作噪声后，两条开熵曲线各自怎样变化\n')
    print(f'将每个模型的八个动作标准差统一为官方第 69,000 轮的值。保留各自学到的动作均值网络和观测归一化，仍随机采样，沿用 0.9 限幅。两组都没有再训练，正式成绩继续用各自的标准差。')
    print('\n每个模型用固定五库测试 102,400 局。下表的差都按风险重采样减官方计算，单位为百分点。\n')
    print('| 千轮 | 官方原值 | 重采样原值 | 原差 | 官方固定噪声 | 重采样固定噪声 | 固定后的差 | 固定后的差，单项 95% 区间 |')
    print('|---:|---:|---:|---:|---:|---:|---:|---:|')
    for a in ages:
        native,common=tags(a)
        older,newer=r[f'native_gap_{a}']['clean'],r[f'common_gap_{a}']['clean']
        def report(g):
            return ' | '.join(f"{d['totals'][x]['macro']*100:.3f}%" for x in g)
        print(f"| {a} | {report(native)} | {older['pp']:+.3f} | {report(common)} | {newer['pp']:+.3f} | {ci(newer,'single')} |")
    print('\n## 在同一噪声下比较相同训练区间\n')
    print('每段先在组内用后一点减前一点，再用重采样的增量减官方的增量。最后一列将这个变化除以相隔的千轮数。安全失败和纯超时两列中，负值表示减少。\n')
    print('| 区间（千轮） | 对象 | 成功变化（局） | 安全失败变化 | 纯超时变化 | 成功率变化（百分点） | 单项 95% 区间 | 同时 95% 区间 | 每千轮百分点 |')
    print('|---|---|---:|---:|---:|---:|---:|---:|---:|')
    periods=[(a,b) for a,b in zip(ages,ages[1:])]
    if len(ages)==3:
        periods.append((ages[0],ages[-1]))
    for a,b in periods:
        for m,label in LABEL.items():
            z=r[f'common_{m}_{a}_{b}']
            u=z['clean']
            print(f"| {a}–{b} | {label} | {u['net']:+,} | {z['safety']['net']:+,} | {z['timeout']['net']:+,} | {u['pp']:+.3f} | {ci(u,'single')} | {ci(u,'joint')} | {u['pp']/(b-a):+.4f} |")
    print('\n## 固定噪声改变了多少表观进步\n')
    print('这次直接计算固定噪声的增量减原噪声的增量。若数值为正，表示固定噪声后，看到的进步更大或回落更小。该差值依赖所选的参考噪声以及网络与噪声的相互作用。\n')
    print('| 区间（千轮） | 对象 | 原噪声增量（局） | 固定后增量（局） | 变化（局） | 变化（百分点） | 单项 95% 区间 | 同时 95% 区间 |')
    print('|---|---|---:|---:|---:|---:|---:|---:|')
    for a,b in periods:
        for m,label in LABEL.items():
            na,co,ef=[r[f'{tag}_{m}_{a}_{b}']['clean'] for tag in ('native','common','composition')]
            assert ef['net']==co['net']-na['net']
            print(f"| {a}–{b} | {label} | {na['net']:+,} | {co['net']:+,} | {ef['net']:+,} | {ef['pp']:+.3f} | {ci(ef,'single')} | {ci(ef,'joint')} |")
    print('\n## 能判断的范围\n')
    print('按五张表顺序，官方固定使用 0、1、0、1、0 号卡，重采样固定使用 0、0、1、0、1 号卡。每组前后用卡一致，两组之间有四张表卡号不同。相同的初态和随机种子不能消除模拟器数值差异。')
    print(f"\n共 37,530 个不同初态槽。按表和任务分层配对重抽 5,000 次，各模型和轮次使用同一份抽样。单项区间取两个分位点，同时区间按每项重抽标准误缩放，取 {d['family']} 个成功率对比中最大绝对偏差的 95% 分位数 {d['multiplier']:.3f}。其中包括原噪声和固定噪声下各点的组间差、换噪声的组内变化及组间差的变化、各时间段的组内增量、增量差，以及固定噪声对这些增量的影响。等价表达式重复列入不改变最大值。")
    print('\n区间只描述测试初态的变化。每条曲线只有一次训练。不同方法还涉及开局库、抽样、训练环境重启等差别。即使噪声相同，也不能把结果全部归给某一个改动。')
    print('\n[主线实测](TRAINING_HISTORY_CN.md) · [69 千轮互换](MATCHED_OUTCOMES_CN.md) · [模型核对](common_scale.py) · [逐局复算](common_outcomes.py) · [对照测试](test_common_outcomes.py) · [数值与区间]('+fname+')')


if __name__=='__main__':
    render(Path(sys.argv[1]),int(sys.argv[2]))
