"""A paired reference check using frozen results only."""
import sys
import json
from pathlib import Path
from hashlib import sha256

LABEL = {'prior':'原网络', 'base':'只校正原头', 'half_any':'加半份任一峰',
         'half_run':'加半份连续峰', 'fresh_base':'正常刷新',
         'fresh_dense':'任一峰算失败', 'fresh_joint':'加辅助头'}
ORDER = [(m, 'prior') for m in list(LABEL)[1:]] + [(m, 'fresh_base') for m in ('fresh_dense', 'fresh_joint')]


def line(r, a, b, t, k, digits=2):
    v = r['items']['.'.join([a, b, t, k])]
    f = lambda x: f'{x:+.{digits}f}'
    left, right = v['interval']
    return f"{f(v['diff'])} [{f(left)}, {f(right)}]"


def table(r, t):
    print('总失败' if t == 'failure' else '其中按原规则判定的超力')
    print()
    print('| 方案 | 对照 | 每万抽多遇到几次 | 每百万步多遇到几次 | 回权方差变化（%） |')
    print('|---|---|---:|---:|---:|')
    for a,b in ORDER:
        print('| '+' | '.join([LABEL[a], LABEL[b]]+[line(r,a,b,t,k) for k in ('draw','steps','variance')])+' |')
    print()


def main(root):
    d = json.loads((root/'peakBase125.json').read_bytes())
    for f,h in d['inputs'].items():
        assert sha256((root/f).read_bytes()).hexdigest() == h
    assert sha256((root/'peak_base.py').read_bytes()).hexdigest() == d['script']
    p, q = d['primary'], d['transfer']
    assert (p['n'],p['units'],q['n'],q['units']) == (40960,40960,102400,37530)
    print('# 每 1.25 毫秒记录力峰，和现有关键度直接比较')
    print()
    print('训练库留出初态上，固定底层、只校正原头，估计失败率的等步数方差比原网络增加 '
          f"**{line(p, 'base', 'prior', 'failure', 'variance')}%**。再加半份任一峰，"
          f"相对原网络变为 **{line(p, 'half_any', 'prior', 'failure', 'variance')}%**。"
          '原先相对校正头看到的下降，主要补回了校正后多出的方差。没有证据表明它能进一步超过更新前的网络。')
    print()
    print('完整刷新后，加力峰辅助头相对正常刷新，训练库和五库的回权失败率方差变化都很小。'
          f"五库每万抽多见到 {line(q,'fresh_joint','fresh_base','failure','draw')} 次失败，"
          '无法据此推断实训成功率也会提高。')
    print()
    print('## 读表方法')
    print()
    print('每行先列方案，再列对照。前两项取次数之差，正数表示同样多的抽样或仿真步遇到更多失败。'
          '末项为两者的方差比减一，负数表示节省。括号给出各数据集内 48 项的 95% 同时区间。')
    print()
    print('原网络是十万轮末已有的关键度。前三行固定底层，先用原成败校正输出，再选择是否给成功局中出现过的超力峰加分。'
          '半份表示把预测成功概率与成功时有峰概率的乘积按一半加入原失败分。连续峰要求连续两次读数超过 50 牛。')
    print()
    print('后五行更新所有层。正常刷新只用原三类结局，任一峰算失败仅改关键度的训练标签，加辅助头则在成功局上另学是否有峰、抽样仍只看原三类输出。'
          '训练库前 204,800 个初态用于拟合。正式超力判定始终只看每个 40 毫秒动作末值。')
    for title,r in [('训练库留出，40,960 局，原噪声',p), ('五库迁移，102,400 局，六成噪声',q)]:
        assert len(r['items']) == 48 and r['count'] == 10000
        print()
        print('## '+title)
        print()
        print(f"同一初态的重复试次合在一起，共 {r['units']:,} 个初态，同时区间的临界倍数为 {r['critical']:.5f}。")
        print()
        table(r, 'failure')
        table(r, 'contact')
    print('## 怎样复核')
    print()
    print('训练库按任务、五库按库和任务分层。各层等重，层内一半均匀、一半按分数。'
          '用目标概率除以抽样概率给失败指标回权，再将其方差乘以平均局长。这里估计的是原失败率，不是策略梯度。')
    print()
    print('这次沿用已评过的同一批数据，属于补充核对。每层重新归一化的影响已计入。'
          '同一初态的影响量相加后，用随机正负号重抽 10,000 次，取各项标准化误差绝对值中最大值的第 95 百分位。'
          '另用同一初态整组微调的 576 项数值差分核对。区间只含样本波动，不含重新训练的波动。')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
