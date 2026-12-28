"""Report descriptive training-pool diagnostics on each individual continuation."""
from pathlib import Path
from hashlib import sha256
import numpy as np
import sys,json


def report(root,n):
    f=f'packetTrack97U{n}.json'
    data=json.loads((root/f).read_bytes())
    assert data['projection_order']==['time','shuffle','balance']
    other=(root/f'PacketPair86U{n}.json').read_bytes()
    assert data['reference_pair']==sha256(other).hexdigest()
    assert data['receipts']==json.loads(other)['receipts'] and n==data['n']
    print('# 实训期间平衡分组的投影误差\n')
    print('在两条训练曲线各自采到的每个数据池上，都算过按时间、随机、平衡三种分组。'
          '表中给出平衡分组与另两种分组的组间离差平方和之比。每卡每组先对投影向量求和，再扣四组均值、取平方范数。'
          '先加总卡与更新次数再算比。辅助列包括权重、优势统计和任务占比，与梯度投影分开。\n')
    print('这是用于挑选名单的目标本身，**不能解释为全梯度方差、实际更新方差或成功率的变化**。'
          '训练策略一直变化，同一池四组只是四个选择，不能当成四个独立池。\n')
    print('| 数据来自 | 更新编号 | 投影比原序 | 投影比随机 | 辅助比随机 | 每组失败均值 | 组内抽签标准差 | 抽中累计偏差 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for k,label in [('formed','平衡训练'),('mixed','随机训练')]:
        u=data['results'][k]
        full,=u[str(n)]
        parts=u[str(100 if n==2000 else 9)]
        assert sum(x['candidates'] for x in parts)==full['candidates']
        np.testing.assert_allclose(np.sum([x['sums'] for x in parts],0),full['sums'])
        np.testing.assert_allclose(np.mean([x['group_sd']**2 for x in parts]),full['group_sd']**2)
        for x in [full,*parts]:
            a,b=x['ratios']
            print(f"| {label} | {x['begin']}–{x['end']} | {a[0]:.3%} | {b[0]:.3%} | {b[1]:.3%} | "
                  f"{x['group_mean']:.2f} | {x['group_sd']:.2f} | {x['realized']:+.2f} |")
    print('\n末三列只用落地的分组。两张卡共抽一个组号，先合并同号的失败终止数。'
          '抽签标准差按每次更新四种选法的总体方差取平均后开方。抽中累计偏差是实选失败数减去每池全部失败数的四分之一，再在窗口内求和。'
          '这些都是失败终止帧数。')
    print(f'\n[分窗数据]({f}) · [统计代码](packet_tracker.py)')


if __name__=='__main__':
    report(Path(sys.argv[1]),int(sys.argv[2]))
