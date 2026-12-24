"""Physical resets, executed first actions, variance and estimated shift in one table."""
import json,sys
from pathlib import Path

LABEL={'control':'不分裂','roulette':'四选一并校正前缀','fresh':'只借用自然重置的道'}


def note(d):
    z=d['comparison']
    assert not d['pilot'] and z['n']==64 and z['reps']==10000
    r=z['rows']
    unit=r['fresh']['control']
    pct=lambda x:f'{100*x/unit:+.3f}'
    span=lambda x:'['+', '.join(pct(v) for v in x)+']'
    print('# 保留运行中的路径，整批梯度误差会更小吗？\n')
    print('统一选源规则和名额上限，分别从活跃路径中抽签让位，或从上一局刚结束的道中抽签。前一种给幸存路径的后续和回传优势都做逆概率校正。后一种只借尚未执行新局首个动作的道。\n')
    print('## 单个采样段的策略梯度\n')
    print('单位是不分裂组方差迹的百分比。前两行相对不分裂，末行是两行相减。负的误差差表示相对不分裂组平均梯度的均方误差更小。\n')
    print('| 比较 | 方差差 | 偏移平方差 | 均方误差差 | 单项 95% 区间 | 三项同时 95% 区间 |')
    print('|---|---:|---:|---:|---:|---:|')
    for k,l in [('roulette','四选一减不分裂'),('fresh','借用减不分裂'),('fresh_minus_roulette','借用减四选一')]:
        row=r[k]
        variance=row['candidate']-(unit if k in LABEL else 0.)
        assert abs(row['delta']-variance-row['shift'])<1.e-10*unit
        print(f"| {l} | {pct(variance)} | {pct(row['shift'])} | {pct(row['delta'])} | {span(row['single'])} | {span(row['simultaneous'])} |")
    print('\n偏移平方用不同批次的交叉内积估计，可能为负。三项差值使用同一套 10,000 次双卡整批重抽。若区间跨零，这次比较没分出优劣。\n')
    print('## 实际开局和复制次数\n')
    print('每段先走 352 步，再计随后 32 步。这里只列后 32 步，包括预跑最后一步重置并在计分段第一步执行首个动作的新局。每种规则的计分段总计 16,777,216 个仿真步。\n')
    print('| 规则 | 已重置 | 其中未执行就被借用 | 实际开局 | 每万步实际开局 | 副本 | 每万步副本 | 安全失败 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for k,l in LABEL.items():
        e=d['records'][k]
        skipped=e['counted_renewals']-e['counted_started']
        assert skipped==(e['counted_copies'] if k=='fresh' else 0)
        print(f"| {l} | {e['counted_renewals']:,} | {skipped:,} | {e['counted_started']:,} | {e['actual_rate']:.2f} | {e['counted_copies']:,} | {e['copy_rate']:.2f} | {e['safety']:,} |")
    print('\n整批比较均使用同一个 72,000 轮开熵检查点，冻结参数和归一化，保留完整批次的优势标准化与按权重和归一化。两种分裂规则各自在当步按同一额度公式选取状态，轨迹分开后状态和可用道不同，实际份数也可能不同。这里没有更新训练参数。\n')
    print('[方案与重置容量](RESET_ROOM_CN.md) · [数据摘要](room76formal.json) · [复算](reset_compare.py) · [检验](test_reset_compare.py)')


if __name__=='__main__':
    note(json.loads((Path(sys.argv[1])/'room76formal.json').read_bytes()))
