"""Print the assembly scenario audit from pinned block totals. Needs NumPy only."""
from pathlib import Path
import sys
import numpy as np
from informative_groups import GROUPS, NAMES, HISTORY
from informative_scale import review as match
from informative_stats import read_all, inspect, read, PIN, ITEMS

EXTRA = '3e657793f198f54aa4cc6c7cf4aecae1e0a1a4a40b432c6bdc54f94892a1f3d0'
STATS = '333ae65a0f11897abe61671af426f7dbf27769a614bea040076e1295cc828d66'
TITLES = ('大齿轮', '16 mm 销', '12 mm 销', '8 mm 杆', 'RJ45')
LABELS = dict(all='全部开局', success='全部成功', low='开局低风险 L',
              low_success='L 中成功', ordinary='普通成功 D', warning='L 中有预警或用时长',
              missing='L 中早期记录不足', unseen='历史未见', once_success='只见一次成功',
              only_fail='只见失败', mixed='成败均有', prior_high='至少两次全成功，但开局风险高',
              safety='安全失败', timeout='纯超时')


def line(*args):
    print('| '+' | '.join(str(v) for v in args)+' |')


def head(*args):
    print()
    line(*args)
    line('---', *['---:']*(len(args)-1))


def interval(d, places):
    x = [d['value'], *d['joint']]
    p, lo, hi = (f'{v:+,.{places}f}' for v in x)
    return f'{p} [{lo}, {hi}]'


def price(row, total, energy, cost):
    # Reweight all items in a group by the same positive proposal multiplier.
    q, c, e = row[0]/total[0], row[cost]/total[cost], row[energy]/total[energy]
    assert min(q, c, e) > 0. and max(q, c, e) < 1.
    k = np.sqrt(e*(1.-c)/(c*(1.-e)))
    frac = k*q/(1.-q+k*q)
    proposal = (1.-c+k*c)*(1.-e+e/k)
    np.testing.assert_allclose(proposal, (np.sqrt(c*e)+np.sqrt((1.-c)*(1.-e)))**2)
    return frac, 1.-proposal


def agree(data, raw):
    assert raw['parent'] == PIN
    assert tuple(raw['pairs']) == ('all', 'tracked', 'low_before', 'others_before', 'ordinary_a', 'other_clean_a')
    assert tuple(raw['track']) == ('later_high', 'observed_low', 'right_censored')
    ac, late = np.array(raw['ac']), np.array(raw['later'])
    assert ac.shape == (96, 6, 14) and late.shape == (96, 3, 7)
    np.testing.assert_array_equal(ac[:, :, 1:5].sum(2), ac[:, :, 0])
    np.testing.assert_allclose(ac[:, 2:4].sum(1), ac[:, 1], atol=1.e-9)
    np.testing.assert_allclose(ac.sum(0)[0, [0, 5, 1, 2, 3, 4, 6, 7, 8]], data['slot']['ac'][0])
    d = np.array(data['slot']['rows'])[:, GROUPS.index('ordinary'), :]
    np.testing.assert_allclose(late.sum(1), d[:, [0, 1, 2, 4, 5, 6, 7]], rtol=2.e-10, atol=1.e-7)
    return ac.sum(0), late.sum(0)


def print_retries(data, ac):
    print('## 同一状态重试，哪些成功更像避险')
    print()
    print('用十档表 692,149 次候选开局建立每个初态槽的历史。另取逐槽表的 697,842 个候选开局检验。两次从同槽开始可能有不同的接触参数和动作。只有真正分裂的两条路才共享分裂前的状态。')
    head('历史分组', '新开局', '失败局', '加权失败率', '选中分裂', '加权成败分歧率')
    for label, u, p in zip(('all',)+HISTORY, data['slot']['pool'], data['slot']['ac'], strict=True):
        line(LABELS[label], f'{u[0]:,.0f}', f'{u[2]:,.0f}', f'{u[3]/u[1]:.2%}',
             f'{p[0]:,.0f}', f'{p[6]/p[1]:.2%}')
    print()
    print('历史有过成功也有过失败的组，加权成败分歧率最高。分歧率只在原规则入选的来源上计算，不能推到全部开局。A 为原路，C 取独立动作，B 与 A 反向配对，在这里不用。下面进一步要求原路从观察窗内开始，且分裂动作前已看过两次风险。这里的“可追溯”只表示满足这两项。')
    head('用分裂动作前的信息分组', '两路均成', '仅 A 失败', '仅 C 失败', '两路均败', '加权分歧率')
    for label, u in zip(('全部可追溯', '属于 L 且两次风险均低', '其余可追溯'), ac[1:4], strict=True):
        line(label, *(f'{v:,.0f}' for v in u[1:5]), f'{u[6]/u[5]:.2%}')
    print()
    print('再给原路成功的样本按其最终用时分类。以下用时只能事后得知。最后两列只在两路都成功的样本上统计。')
    head('属于 L、早期分数低、A 成功', 'A 成功数', 'C 安全失败', 'C 超时', 'C 失败率', '加权 C 失败率', '两路用时不同', '平均相差步数')
    normal = ac[4]
    slow = ac[2]-normal
    for name, z in [('正常用时', normal), ('用时偏长', slow)]:
        n = z[1]+z[3]
        line(name, f'{n:,.0f}', int(z[12]), int(z[13]), f'{z[3]/n:.2%}', f'{z[8]/z[7]:.2%}',
             f'{z[9]/z[1]:.1%}', f'{z[10]/z[1]:.2f}')
    print()
    print('已选来源中，慢成功更常伴随另一条路径失败。按 A 的终局筛选会产生选择效应，不能推断耗时本身导致失败。两路成功也可能有不同的[折扣终奖](REWARD.md)，时间差只比较两路都成功的来源。')
    print()


def report(root):
    data = read_all(root)
    b = read(root/'infoStats84.json', STATS)
    replica = inspect(root)
    joint = b['slot']['items']
    assert tuple(joint) == ITEMS
    np.testing.assert_allclose(b['slot']['critical'], replica['slot']['critical'], rtol=1.e-10)
    for key in ITEMS:
        np.testing.assert_allclose(b['ten'][key], replica['ten'][key], atol=1.e-9)
        for field in ('value', 'joint', 'se', 'loo'):
            np.testing.assert_allclose(joint[key][field], replica['slot']['items'][key][field], atol=1.e-9)
    ac, late = agree(data, read(root/'infoExtra84.json', EXTRA))
    rows = np.array(data['slot']['rows'])
    total = rows.sum(0)
    def take(k):
        return total[GROUPS.index(k)]
    n = total[0, 0]
    low_failed = take('low')-take('low_success')
    D = take('ordinary')
    print('# 哪些装配成功值得保留')
    print()
    print('**把同一状态重试后一成一败的两路都标为有信息。其余成功中，优先保留曾失败过的初态、途中预警或用时偏长的局。即使看起来很顺利，也不建议整组删掉。** 策略冻结在 72,000 轮，只用已有训练记录，未改策略，未动用测试库。')
    print()
    print(f'- 逐槽表 {n:,.0f} 个参照开局中，普通成功 {D[0]:,.0f} 局，占 {D[0]/n:.1%}，只占原始带权策略梯度平方和的 {D[4]/total[0,4]:.1%}。沿预先确定的方向仍有正贡献，{interval(joint["ordinary.raw"], 3)}。')
    print(f'- 开局时判为低风险，后来仍失败的 {low_failed[0]:,.0f} 局，占全部平方和的 {low_failed[4]/total[0,4]:.1%}。按开局标签整组降权会同时影响这些失败。')
    normal, slow = ac[4], ac[2]-ac[4]
    print(f'- 在已分裂且开局和早期风险都低的记录中，若原路正常用时成功，另一路失败率为 {normal[3]/(normal[1]+normal[3]):.2%}。若原路用时偏长仍成功，另一路失败率为 {slow[3]/(slow[1]+slow[3]):.2%}。')
    print()
    print('## 普通成功的判法')
    print()
    print('[预先确定的规则](INFORMATIVE_CN.md)把同一初态槽过去至少有两局、每局都成功，且开局风险分低于本任务第 90 百分位的初态记为 L。L 中本次成功、用时不超过第 90 百分位、早期两次均有记录且较高分也低于第 90 百分位的，记为 D。安全失败和超时均保留。')
    print()
    print('分别对五种任务设门槛。开局风险按每槽一票定分界。早期风险和用时取自十档表的原始轨迹，按开局权重定分界。两次观察时点的局龄为 0–7 和 8–15 步。风险分只用于排序。')
    head('任务', '开局分界', '早期分界', '用时上限（步）', 'D 局数', 'D 对原始投影的贡献')
    for j, q in enumerate(np.array(data['slot']['by_task'])):
        r = q[GROUPS.index('ordinary')]
        line(TITLES[j], f'{data["cuts"]["initial"][j]:.4f}', f'{data["cuts"]["early"][j]:.4f}',
             int(data['cuts']['duration'][j]), f'{r[0]:,.0f}', f'{r[6]/n:+.5f}')
    print()
    print('训练池共 262,144 个初态槽。十档表按风险档确定抽样概率，逐槽表进一步区分同档内的不同初态。末列用逐槽表全部参照开局数作分母，五项相加得到普通成功的投影，各任务分解只作描述。')
    print()
    print_retries(data, ac)
    print('## 普通成功还留下多少信号')
    print()
    print('这里另取不参与分裂的参照轨迹。对每个开局，用原训练每 32 步分段计算的优势，在标准化前乘以动作对数概率的参数梯度，再在局内求和，记为 $G$。以五任务等权、任务内初态均匀为目标，用实际抽样概率校正，得到 $wG$。平方和累计的是每局向量的模长平方，既包括方向一致的贡献，也包括会抵消的波动。')
    head('逐槽表参照开局', '局数', '加权占比', '实走步数占比', '原始平方和占比', '固定 Adam 分母后占比')
    for label in ('all', 'success', 'safety', 'timeout', 'low', 'low_success', 'missing', 'warning', 'ordinary', 'low_failed'):
        z = low_failed if label == 'low_failed' else take(label)
        line('L 中失败' if label == 'low_failed' else LABELS[label], f'{z[0]:,.0f}',
             *(f'{z[j]/total[0,j]:.2%}' for j in (2, 1, 4, 5)))
    print()
    print('表中有包含关系。L 中成功可拆为早期记录不足、有预警或用时长、普通成功三组。预警或用时长一行只统计两次记录齐全的成功局。实走步数按实际模拟计，加权占比用该组所占开局权重计算。')
    print()
    print('用另外 16 批确定平均梯度的方向，问各组沿它有多少贡献。每项是该组的投影之和除以**全体**开局数，正负贡献会互相抵消。两列使用各自尺度下的单位方向，数值不可横向比大小。固定 Adam 分母只改变尺度，未模拟实际更新。')
    head('分组', '逐槽原始投影', '逐槽固定分母投影', '十档原始投影', '十档固定分母投影')
    for k in NAMES:
        line(LABELS[k], interval(joint[k+'.raw'], 4), interval(joint[k+'.scaled'], 2),
             f'{b["ten"][k+".raw"]:+.4f}', f'{b["ten"][k+".scaled"]:+.2f}')
    print()
    j = joint['ordinary.raw']
    print(f'即使每次去掉一批，D 的原始投影仍在 {j["loo"][0]:+.4f} 至 {j["loo"][1]:+.4f}。只要有一个预定方向上的均值非零，整组平均梯度就不为零。该检验无法确定删除后向量会旋转多少，也不说明每一局都有用。')
    print()
    print('### 早期观察会漏掉什么')
    print()
    print('补查 D 在前两次之后每隔 8 步的分数，仍用原任务的早期分界。优先记下已看到的高分，未见高分时再区分记录是否覆盖到终局。')
    head('D 的后续观察', '局数', '平均局长', '占全部原始平方和', '原始投影贡献', '固定分母投影贡献')
    for name, z in zip(('后来见过高分', '检查时点全覆盖且均低', '记录提前结束且未见高分'), late, strict=True):
        line(name, f'{z[0]:,.0f}', f'{z[1]/z[0]:.2f}', f'{z[3]/total[0,4]:.2%}', f'{z[5]/n:+.5f}', f'{z[6]/n:+.3f}')
    print()
    print(f'最后一组占 D 的 {late[2,0]/D[0]:.1%}。记录到终局的局通常更短，不能拿它们代表整组，也不能把未观测部分的信号归因于后程纠偏。这里没有连续接触力记录，两个检查时点之间发生的险情也可能漏掉。')
    print()
    print('## 去掉这部分，波动和偏差如何变化')
    print()
    print('每批都以原开局数作分母。令 $X_i$ 为第 $i$ 批的投影均值，$D_i$ 为该批拟删除的贡献，保留值为 $Y_i=X_i-D_i$。以未筛选估计的期望为目标，删后减删前的单批均方误差等于方差的变化加上被删部分均值的平方。平方项用不同批次相乘，避开同批的抽样波动。负数表示误差降低。')
    head('删去的组', '尺度', '删前方差', '删后方差', '偏差平方估计', '单批均方误差变化')
    x = rows[:, 0, 6:8]/rows[:, 0, :1]
    for k in ('low', 'ordinary'):
        f = rows[:, GROUPS.index(k), 6:8]/rows[:, 0, :1]
        for j, (axis, label, places) in enumerate([('raw', '原始', 4), ('scaled', '固定分母', 1)]):
            full = x[:, j].var(ddof=1)
            deleted = (x-f)[:, j].var(ddof=1)
            bias = f[:, j].mean()**2-f[:, j].var(ddof=1)/len(x)
            z = joint['mse.'+k+'.'+axis]
            np.testing.assert_allclose(deleted-full+bias, z['value'], rtol=2.e-10)
            line(LABELS[k], label, f'{full:,.{places}f}', f'{deleted:,.{places}f}',
                 f'{bias:,.{places}f}', interval(z, places))
    print()
    print('删除 D 的确降低了这批数据的投影方差，但把偏差算进去后，两列都还分不清误差是否下降。删除 L 在原始方向上的单批误差较低，固定分母下仍不确定。若对多个独立同分布的批取平均，方差项按批数缩小，偏差不会跟着消失。实际训练中策略一直在变，不能据此预测训练曲线。')
    print()
    print(f'上述逐槽表的 10 项投影与 4 项单批误差变化共用同时 95% 区间。固定历史、分界和方向，按双卡批从 {len(rows)} 批中有放回重抽 {b["slot"]["draws"]:,} 次，种子 {b["slot"]["seed"]}，最大绝对标准化偏差的临界值 {b["slot"]["critical"]:.6f}。十档表只作描述。投影表按总局数加权，误差表给每批相同权重。')
    print()
    print('### 幅度相近时，筛选本身有没有帮助')
    print()
    print('这是看过主结果后增加的检验。如果只是想让投影波动变小，把所有局都乘相同的系数也能做到。用十档表上删后与删前的批均值之比 $c$ 定系数，冻结后在逐槽表比较删除与全保留乘 $c$。两种方法都可能有偏。这个对照没有调整学习率。')
    aux = match(np.array(data['ten']['rows']), rows)
    pairs = [('low.raw', 'L 原始', 4), ('low.scaled', 'L 固定分母', 2),
             ('ordinary.raw', 'D 原始', 4), ('ordinary.scaled', 'D 固定分母', 2)]
    head('删组与尺度', '十档系数', '逐槽原均值', '删除后均值', '统一缩小后均值', '两种方法的均值差')
    for k, label, places in pairs:
        u = aux['items'][k]
        line(label, f'{u["coef"]:.6f}', *(f'{u[f]:,.{places}f}' for f in ('full', 'kept', 'shrink')),
             interval(u['mean_gap'], places))
    head('删除减统一缩小', '方差变化', '偏差平方变化', '均方误差变化')
    for k, label, places in pairs:
        u = aux['items'][k]
        line(label, *(interval(u[f], places) for f in ('variance_gap', 'squared_bias_gap', 'mse_gap')))
    print()
    print(f'以上两表的四种比较都给出均值、方差、偏差平方和均方误差的差值，16 项另作同时 95% 区间。固定系数后整批重抽 {aux["draws"]:,} 次，种子 {aux["seed"]}，临界值 {aux["critical"]:.6f}。原始方向上，删 D 的误差比统一缩小更大，差值主要来自方差。固定分母下没有分清。这个对照只针对预先选定的方向，不宜从中选取全向量的缩放系数。')
    print()
    print('## 能否在开局时少采')
    print()
    print('保留组内抽法，把目标组和其余组的相对抽样比例乘 $k>0$，并作重要性校正。这里用 $s$ 表示目标组在当前成本中所占的比例，用 $e$ 表示它在带权梯度平方和中的比例。换表前后比较“成本乘未中心化二阶矩”，新旧比值满足')
    print()
    print('$$')
    print(r'(1-s+ks)(1-e+e/k)\ \geq\ \left(\sqrt{se}+\sqrt{(1-s)(1-e)}\right)^2.')
    print('$$')
    print()
    print('当 $ks(1-e)=(1-s)e/k$ 时取等号。下表在逐槽样本内分别用局数和模拟步数计成本，只改变两组份额。')
    head('目标组', '尺度', '现有局数占比', '等局数最优占比', '等局数降幅', '等步数最优局数占比', '等步数降幅')
    for k in ('low', 'ordinary'):
        z = take(k)
        for col, name in [(4, '原始'), (5, '固定分母')]:
            p0, g0 = price(z, total[0], col, 0)
            p1, g1 = price(z, total[0], col, 1)
            line(LABELS[k], name, f'{z[0]/n:.2%}', f'{p0:.2%}', f'{g0:.4%}', f'{p1:.2%}', f'{g1:.4%}')
    print()
    print('D 是做完后才知道的标签，最后两行是假想提前知道结局的参照。L 可提前判断，但其实际成本份额和原始平方和份额相近，重配这两组的作用很小。原记录已经花掉的模拟步数不能靠删数据省下来。这个计算没有给其他分组、完整训练方差或成功率设上限。')
    print()
    print('## 用已有记录复算')
    print()
    print('- [预先确定的判法和投影公式](INFORMATIVE_CN.md) · [与 Feng 训练方法的区别](FENG_TRAIN_CN.md) · [历史和参照记录](FAILURE_JOINT_RESULT_CN.md)')
    print('- [逐卡核对与汇总](informative_source.py) · [判定规则](informative_groups.py) · [重试与观察时点](informative_extra.py) · [统计计算](informative_stats.py) · [统一缩放对照](informative_scale.py)')
    print('- [逐批主表](infoSums84.json) · [十四项统计](infoStats84.json) · [逐批重试与后续观察](infoExtra84.json)')
    print()
    print('在本目录用 Python 3.11 或以上和 NumPy 运行下面的命令。程序核对记录摘要、分项合计、逐批统计、留一批结果和区间，再重建全文。重建分组前的原件校验另外需要训练机存档和 PyTorch。')
    print()
    print(chr(96)*3+'bash')
    print('python informative_report.py . | diff -u INFORMATIVE_RESULT_CN.md -')
    print(chr(96)*3)


if __name__ == '__main__':
    report(Path(sys.argv[1]))
