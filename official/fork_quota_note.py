"""Cost and conditional savings when each card gets four more destinations, post hoc."""
from hashlib import sha256
from pathlib import Path
import json
import sys
from cycle_note import title,span,pct


def render(path):
    data=json.loads((path/'forkQuota76.json').read_bytes())
    src=(path/'head76formal.json').read_bytes()
    assert sha256(src).hexdigest()==data['digest']
    full=json.loads(src)['statistics']['comparisons']['all']
    assert data['comparisons']==48
    print('# 每卡多给四个副本名额，收益能抵消成本吗\n')
    print('复用[单独学习分裂打分的独立检验](FORK_HEAD_RESULT_CN.md)。冻结 72,000 轮模型，每次只允许一个分裂时点。按已存的分裂前排名截取前 4、8、12、16、20、24 名。四种规则都保留原次序，包括随机组的原排列。不同名额共用同一批实测后缀。这是看过原试验后做的探索，不能代替新训练。\n')
    print('**单独学习打分的六档点估计都有净节省，每档增量的同时区间都包含零。** 无法确定最佳名额，也没有第 25 名以后的实测结果。按加权失败方差除以时长，前 16 名整体占优的点估计在增加最后两档后缩小。以下用实测梯度和步数计算，未用预测分数代替结果。\n')
    print('## 每档的打平条件\n')
    print(r'用每次初始开局的平均量计算。设不分裂时成本为 $C$、方差为 $V$，前几档已增加成本 $d$ 并节省方差 $G$。再加一档的实际平均步数和节省量分别是 $\Delta d,\Delta G$。要让单位预算的方差继续下降，需要')
    print(r'$$ (C+d+\Delta d)(V-G-\Delta G)<(C+d)(V-G). $$')
    print(r'当 $\Delta d>0$，等价于')
    print(r'$$ \frac{\Delta G}{\Delta d}>\frac{V-G}{C+d+\Delta d}. $$')
    print(f"本批数据中初始 $V/C$ 约为 {data['original_variance']/data['original_steps']:.1f}。每增加一档，表中打平线都按已计入的成本和收益重新计算。每多走一步的实际收益是该档的总收益除以总时长，允许单个样本的收益为负。\n")
    for arm in ('head','duration','weighted','random'):
        rows=data['groups'][arm]
        assert abs(rows[-1]['cumulative']['net']-full[arm]['net'])<2.e-14
        print('## '+title(arm)+'\n')
        print('| 每卡名额 | 累计副本 | 本档每步实测收益 | 打平线 | 本档对方差的影响 | 累计对方差的影响 |')
        print('|---:|---:|---:|---:|---:|---:|')
        prev=0.
        for row in rows:
            diff=row['increment']
            net=row['cumulative']
            assert abs(net['net']-prev-diff['net'])<1.e-12
            assert (diff['net']<0)==(row['actual']>row['break_even'])
            print(f"| {row['quota']} | {row['copies']:,} | {row['actual']:.1f} | {row['break_even']:.1f} | {pct(diff['net'])} {span(diff['joint'])} | {pct(net['net'])} {span(net['joint'])} |")
            prev=net['net']
        print()
    head=data['groups']['head']
    assert all(row['increment']['joint'][0]<0<row['increment']['joint'][1] and row['increment']['net']<0 for row in head)
    assert all(row['increment']['net']>0 for row in data['groups']['duration'][-2:])
    print('## 读表方法\n')
    print(f"百分数以不分裂组为共同分母，负值表示节省。每张卡有 3,840 个候选开局，计入所有开局，包括决策前已结束的开局。每个时点 16 个双卡批次，在时点内配对重抽 {data['reps']:,} 次，四个时点等权。对 4 种规则、6 个档位的累计与增量共 48 项按标准误缩放，最大偏差的 95% 分位数为 {data['critical']:.3f}。括号内为这 48 项的同时区间，和独立检验的 35 项区间覆盖范围不同。\n")
    print('连续训练每 8 步检查一次，只借刚完成重置的空道，最多 20 个。可用空道、同一条轨迹反复候选以及副本占用后续采样段的情况和这里不同，不能用此表推定连续训练中的最优名额。\n')
    print('[汇总](forkQuota76.json) · [复算](fork_quota.py) · [边界验证](test_fork_quota.py)')


if __name__=='__main__':
    render(Path(sys.argv[1]))
