"""Report midpoint comparisons with identification bounds and task-standardized checks."""
from pathlib import Path
import json,sys
import numpy as np


def interval(t,m=1e2):
    assert t[0]<=t[1]
    return '[%+.2f, %+.2f]'%(m*t[0],m*t[1])


def render(root):
    src=json.loads((root/'riskTurn109.json').read_text())
    fixed=json.loads((root/'riskMatch109.json').read_text())
    assert src['arms']==fixed['arms'] and src['history']==fixed['history']
    assert (src['start'],src['stop'])==(64001,127650)
    assert list(src['windows'])==['88','92','96','100']
    rows=src['windows']
    for k,r in rows.items():
        assert r['first']==fixed['windows'][k]['risk'] and r['first']!=r['second']
        assert r['match']['missing']==0 and r['match']['force'][0]>0 and r['match']['total']<0
        assert 0<r['force'][0]<=r['force'][1]<=r['safety']<=r['failures']<=r['draws']
        for h in r['coverage'].values():
            assert abs(h['after']['fail']-h['before']['fail']-h['change']['fail'])<1e-10
    print('# 再刷新一次风险，历史超力记录还提供额外信息吗？')
    print()
    print('**四个窗口里，模型刷新后，历史超力记录仍能区分后续失败的原因。** 只看刷新后抽到的新开局，并把所有无法确定的超力归属都往最不利的方向分配，曾经超力的初态每万次开局仍多出至少 4.45 至 7.37 次超力。相反，每万次的总失败数少 4.76 至 5.51 次。这是配对样本内的差异，不能用于判断加权重练之后的成功率。')
    print()
    print('## 更新后再配对')
    print()
    print('原库训练每两千轮刷新一次模型。沿用[四千轮比较](RISK_MATCH_CN.md)的历史记录和匹配规则，每段改用中途刷新后的分数重新匹配。历史任务、完成数、总失败数和安全失败数相同，分数相除最大为 1.05。两侧各有多少次超力，取每个初态的次数除以相应完整开局数，再在配对之间等权。单位为每万次。')
    print()
    print('| 刷新点（千轮） | 后两千轮纳入开局 | 配对数 | 曾超力侧风险 | 对照风险 | 超力差可取范围 | 总失败差 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for k,r in rows.items():
        m=r['match']
        print(f"| {int(k)-2} | {r['draws']:,} | {m['pairs']:,} | {m['mean'][0]:.4%} | {m['mean'][1]:.4%} | {interval(m['force'],1e4)} | {m['total']*1e4:+.2f} |")
    print()
    print('超力记录只提供每卡、每初态、每个失败时段的四千轮总数。每格内有 a 次安全失败属于所查时间段，另有 b 次在外，已知 a+b 次里有 k 次超力。段内超力数最少为 max(0,k−b)，最多为 min(a,k)。按首步、第 2–5 步、第 6 步及以后分别求界再加总。超力差最小时，一侧取下限，另一侧取上限。**表中是记录允许的范围，未计入抽样误差，不能当作置信区间。**')
    print()
    print('## 更新前后的高风险名单')
    print()
    print('使用同一批后续记录，比较各任务风险分最高的 10% 初态。边界同分按比例计。换入占比以各任务等权的整个原库为分母。覆盖指名单内相应失败数占全部同类失败数的比例。校正列用当时开局的目标概率除以抽样概率，使原库初态得到对应的权重。实抽列保留实际出现的次数。单位为百分点，差值都按新减旧。')
    print()
    print('| 刷新点（千轮） | 换入占比 | 校正后覆盖总失败，旧→新 | 校正后总失败覆盖差 | 校正后超力覆盖差 | 实抽超力覆盖差 |')
    print('|---|---:|---:|---:|---:|---:|')
    for k,r in rows.items():
        a=r['coverage']['adjusted']
        b=r['coverage']['observed']
        print(f"| {int(k)-2} | {r['reallocated']:.2%} | {a['before']['fail']:.2%} → {a['after']['fail']:.2%} | {a['change']['fail']*100:+.3f} | {interval(a['change']['force'])} | {interval(b['change']['force'])} |")
    print()
    print('名单换掉约四分之一的成员，校正后的总失败覆盖只变动了不到 0.2 个百分点。校正后的超力覆盖在 90 千轮刷新后下降，在 98 千轮刷新后上升，另两次的可取范围跨零。这个比较只看名单的前一成，不能据此决定是否取消模型刷新。')
    print()
    print('按开局时钟区分样本。第 64,000 步重置仍使用旧表，纳入从 64,001 到 127,650 的新开局，预留完整的 350 步。跨界的旧开局和尾部时限不足的开局都仍计入每格的约束。对两份名单覆盖率之差，每个初态的系数为新旧入选比例之差，分母是这批记录的全部超力量。按系数排序，枚举前缀从超力下限切到上限的各个分点，反向再算一次，得到比值的两个端点。程序另外用端点处的系数符号反算最优分配。')
    print()
    print('## 核对任务构成')
    print()
    print('回到原来的四千轮分析。分任务先求平均，再把五个任务各按 20% 合并，检查配对多的任务是否改变结论。两种加权下，四窗的总体方向一致。大齿轮单独看，有三窗是曾超力的初态总失败反而更多。')
    print()
    print('| 四千轮起点 | 五任务等权超力差 | 五任务等权总失败差 | 大齿轮总失败差 |')
    print('|---|---:|---:|---:|')
    for k,r in fixed['windows'].items():
        base=r['matched']['1.05']['tasks']
        changes=np.array([row['delta'] for row in base])*1.e4
        print(f'| {int(k)-4} | {changes[:,0].mean():+.2f} | {changes[:,3].mean():+.2f} | {changes[0,3]:+.2f} |')
    print()
    print('[计算程序](risk_turn.py)和[逐窗结果](riskTurn109.json)使用与前表相同的原库训练回执。每个窗口的两张名单共用同一批开局，未加入评测局，也未追加仿真。')


if __name__=='__main__':
    render(Path(sys.argv[1]))
