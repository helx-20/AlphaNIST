"""Recompute a short Chinese report with the two prespecified sets of diagnostics."""
from pathlib import Path
import sys
import numpy as np
from informative_stats import read
from informative_report import line, head, interval
from history_stats import inspect, rows, AXIS, MOVES

PIN = '0961a9d226bdad35022606e2ac906e62caa35c7cf2c72f4ec5687f0a30987bf3'
NAMES = ('全库', 'L 开局低风险', 'W 有预警或慢成功', 'M 记录不够', 'H 历次顺利',
         'H 中后来见过高分', 'H 中每次观测到终局且一直低', 'H 中记录提前结束且未见高分')
CUT = ('全部成功', '本局普通成功 D', '开局低风险 L', '历史都顺利 H')


def pc(z, digits=3):
    val, lo, hi = [u*100 for u in (z['value'], *z['joint'])]
    return f'{val:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]'


def verified(root):
    z = read(root/'historyStats84.json', PIN)
    fresh = inspect(root)
    for key in ('source', 'seed', 'draws'):
        assert z[key] == fresh[key]
    np.testing.assert_allclose(z['fractions'], fresh['fractions'], rtol=1.e-10)
    for field, keys in [('orientation', AXIS), ('history', MOVES)]:
        a, b = z[field], fresh[field]
        assert tuple(a['items']) == keys
        np.testing.assert_allclose(a['critical'], b['critical'], rtol=1.e-10)
        for k in keys:
            for col in ('value', 'se', 'joint'):
                np.testing.assert_allclose(a['items'][k][col], b['items'][k][col], atol=1.e-11)
    return z


def print_note(root):
    z = verified(root)
    a, _, (ref, strata, mix) = rows(root)
    p = np.array(a['population'])
    c = np.array(a['pool']).sum(0)
    v = ref.sum(0)
    norm = strata.sum(0)
    paired = (norm[:, :, 1:]/norm[:, :, :1]*mix[None, :, None]).sum(1)
    ori, m = [z[k]['items'] for k in ('orientation', 'history')]
    print('# 开局前识别难度，能否据此跳过训练')
    print()
    print('**历史预警和慢成功能找出下一次更容易失败或慢成功的初态。暂不把历次顺利的初态移出训练池。** 其中仍有少数失败贡献了大量梯度。在冻结策略上，数据也支持删掉本局的普通成功会改变平均梯度方向。')
    print()
    print('按历史打标签，能在下一次开始前决定练哪个初态，这更接近 [Feng 的场景筛选](FENG_TRAIN_CN.md)。按本局结果打标签，要等动作执行完才能决定保留哪条轨迹。本次只分析冻结在 72,000 轮的训练记录，没有新增训练或评测。')
    print()
    print('## 用历史判断下一次')
    print()
    print(f'十档表中 {a["prior_count"]:,} 次尝试只用来标记过去。逐槽表另取 {c[0,0]:,.0f} 次候选开局，看同槽重试的结果。只看原始轨迹，分裂的副本不增加历史尝试数。一个槽指训练库里一个固定初态，重试可有不同的接触参数与后续动作。')
    print()
    print('- 先选出 L 组。同槽过去至少试过两次且全部成功，开局风险分低于本任务第 90 百分位。')
    print('- W 包含曾经出现过早期预警或慢成功的初态。预警指最初两次检查中至少一次达到风险分界。慢成功指成功且用时超过本任务成功用时的第 90 百分位。')
    print('- 其余初态中，某次没记齐两次检查的归 M，历次都正常且观察齐的归 H。所有分界都沿用[此前的按任务门槛](INFORMATIVE_RESULT_CN.md)，没有根据重试结果调参。')
    head('历史分类', '初态数', '新开局数', '实际失败', '实际慢成功', '加权失败率', '加权慢成功率')
    for i in range(5):
        u = c[i]
        line(NAMES[i], f'{p[i,0]:,.0f}', *(f'{x:,.0f}' for x in u[:3]),
             *(f'{x/u[3]:.3%}' for x in u[4:]))
    print()
    print('L 由 W、M、H 组成。每组分母都是该组下一次的全部开局，包括失败。加权率按五任务等权、任务内每个初态等概率的目标分布在组内计算。M 的失败率也低，说明观测缺失伴随的局长、任务等差异不宜忽视。')
    print()
    print('同槽过去试得越多，至少见过一次预警的机会越大。按五个任务和过去尝试次数（2、3、4、至少 5 次）划出 20 层，在各层分别比较 W、H，再用两组在每层目标概率质量的调和平均加权。权重在观察新开局之前确定。')
    head('分层后', 'H 历次顺利', 'W 曾预警或慢成功', 'H 减 W（百分点）')
    for j, (name, key) in enumerate([('失败率', 'fail'), ('慢成功率', 'slow_success')]):
        np.testing.assert_allclose(paired[0,j]-paired[1,j], m[key]['value'], atol=1.e-12)
        line(name, f'{paired[0,j]:.3%}', f'{paired[1,j]:.3%}', pc(m[key]))
    print()
    print('这能识别难度，但分层没有控制所有初态差异。尤其是慢成功可能反映行程更长，不能直接解释为某一步在纠偏。')
    print()
    print('### 最初两次检查之后')
    print()
    print('将 H 再按每隔 8 步的历史记录拆开。先查是否有过后程高分，没见高分时再看是否每局都覆盖到终止。以下仅作描述。')
    head('H 的后程观察', '初态数', '新开局数', '实际失败', '加权失败率', '加权慢成功率')
    for i in range(5, 8):
        u = c[i]
        line(NAMES[i], f'{p[i,0]:,.0f}', *(f'{x:,.0f}' for x in u[:2]),
             *(f'{x/u[3]:.3%}' for x in u[4:]))
    print()
    print(f'历史都覆盖、每次检查都平稳的一组只占训练库目标质量的 {p[6,1]:.2%}。后续 {c[6,0]:,.0f} 次开局仍有 {c[6,1]:,.0f} 次失败。这组偏向短局，且两个时点之间仍有未观测的动作。')
    print()
    print('## 这些初态对梯度的贡献')
    print()
    print(f'独立参照道有 {v[0,0]:,.0f} 次开局，不参与分裂。每局按实际开局权重校正，计算优势标准化前的策略梯度。下表每种份额都用全体参照开局的对应总量作分母。最后两列把该组失败局单独拿出来，分母仍是全体平方和。')
    head('历史分类', '局数', '失败局', '实走步数份额', '原始平方和', '固定分母平方和', '仅失败原始', '仅失败固定分母')
    for i in range(1, 5):
        u = v[i]
        line(NAMES[i], *(f'{x:,.0f}' for x in u[:2]),
             *(f'{u[m1]/v[0,m2]:.2%}' for m1, m2 in ((2,2), (3,3), (4,4), (10,3), (11,4))))
    print()
    print(f'H 组原始梯度平方和中，{v[4,10]/v[4,3]:.1%} 来自 {v[4,1]:,.0f} 局失败。若只看 H 中本次成功的子集，这些失败会被漏掉。')
    print()
    print(f'用独立的 16 批预先确定两个投影方向，以所有参照开局数作分母。H 的原始投影贡献为 {interval(m["projection_raw"],4)}，固定 Adam 分母后的贡献为 {interval(m["projection_scaled"],2)}。这两项都不支持把遗漏贡献假设为零。')
    print()
    print('## 删组是否只改变幅度')
    print()
    print('对同一个梯度向量做两次测量。第一次沿原始平均方向取投影，第二次先按固定 Adam 分母缩放，再沿缩放后的平均方向取投影。两次都是原向量的线性函数。假如被删的平均向量与全体平均向量平行，它在两种投影上所占比例应相同。')
    print()
    print('为避免接近零的分母放大误差，用[异批交叉乘积](HISTORY_CHECK_CN.md)检验。做法是用一批的被删原始投影乘另一批的全体缩放投影，再减去交换两个方向后的乘积，汇总所有不同批次的配对。检验量应在平行时为零。占比只供直观对照。')
    head('删去的组', '原始投影占比', '缩放投影占比', '交叉乘积之差及同时区间')
    for name, k, f in zip(CUT, AXIS, z['fractions'], strict=True):
        line(name, f'{f[0]:.2%}', f'{f[1]:.2%}', interval(ori[k], 2))
    print()
    print('**本局结束后再删普通成功 D，或直接删全部成功，都不能靠把剩余梯度乘一个系数来还原平均向量。** 对于在开局前就能标出的 L、H，这个检验还没有分出是否改变方向，即使它们的平均贡献非零。两个读数不足以确定完整梯度的夹角。这里没有检验经过优势标准化、截断及优化器后的实际参数变化。')
    print()
    print('## 少采而保留正概率')
    print()
    print(f'离线核算一个可在开局时执行的改法。每个初态留一半全库均匀概率作为下限，将 H 各槽超出下限的部分减半，再统一分配所有超出下限的质量。H 的抽样概率从 {p[4,2]:.2%} 变为 {p[4,3]:.2%}。按新表抽样时，以目标概率除以新表实际概率校正，冻结策略每局原始梯度的期望不变。')
    head('尺度', '每局步数变化', '带权二阶矩变化', '两项乘积变化及同时区间（%）')
    for j, (name, key) in enumerate([('原始', 'cost_raw'), ('固定 Adam 分母', 'cost_scaled')]):
        line(name, f'{v[0,7]/v[0,2]-1.:+.3%}', f'{v[0,8+j]/v[0,3+j]-1.:+.3%}', pc(m[key]))
    print()
    print('少采后，H 中少数失败的权重也会升高。按相同模拟步数核算，原始未中心化二阶矩指标反而升高，固定分母下未分清。**保留现有开局表。** 这只检验了一种减半规则，不能据此判断所有抽样方法。')
    print()
    print('## 证据范围与复算')
    print()
    print(f'这是[主表](INFORMATIVE_RESULT_CN.md)后的探索。按[事先写下的补充方案](HISTORY_CHECK_CN.md)，用同一个序列对 96 个双卡批有放回重抽 {z["draws"]:,} 次，种子 {z["seed"]}。交叉乘积四项单独给出同时 95% 区间，临界值 {z["orientation"]["critical"]:.5f}。两项分层率差、两项 H 投影、两项代价变化共六项同时 95% 区间，临界值 {z["history"]["critical"]:.5f}。区间以既有历史、策略和投影为条件，不包括重新训练的波动。')
    print()
    print('[分组](history_groups.py) · [存档读取](history_read.py) · [逐批计数](history84.json) · [统计实现](history_stats.py) · [校验值](historyStats84.json)')
    print()
    print('在本目录用 Python 和 NumPy 运行下列命令，可由归档汇总重建报告。原始逐局记录的核对还需训练机存档与 PyTorch。')
    print()
    print(chr(96)*3+'bash')
    print('python test_history_groups.py')
    print('python test_history_stats.py')
    print('python history_report.py . | diff -u HISTORY_RESULT_CN.md -')
    print(chr(96)*3)


if __name__ == '__main__':
    print_note(Path(sys.argv[1]))
