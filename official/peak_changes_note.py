"""A fixed-list and representation audit. Private features and per-slot records stay local."""
from pathlib import Path
import sys,json
import numpy as np
from peak_refresh import digest
from peak_swaps import TYPES

TASKS=['大齿轮','16 毫米销','12 毫米销','8 毫米圆杆','RJ45']
BATCHES={'primary':'训练库留出','transfer':'五库迁移'}
RULES={'base':'只学原失败','dense':'过线也算正例','joint':'共享底层看原风险','mix':'同一共享模型合并概率','aux':'只按辅助头'}
PROBES={'current':'原共享模型的两个输出','prior':'刷新前的特征','base':'只学原失败的特征',
        'dense':'过线也算正例的特征','joint':'共享底层的特征'}


def number(x):
    return f'{x:,.2f}'.rstrip('0').rstrip('.')


def diff(x):
    return f"{x['diff']:+.2f} ["+', '.join(f'{u:+.2f}' for u in x['interval'])+']' if x['interval'] is not None else number(x['diff'])


def flow(label,z):
    cols=['n','failure',*TYPES,'union']
    assert np.isclose(z['failure'],z['contact']+z['other']+z['timeout'])
    assert np.isclose(z['n'],sum(z[k] for k in TYPES))
    assert np.isclose(z['union'],z['failure']+z['peak'])
    return '| '+label+' | '+' | '.join(number(z[c]) for c in cols)+' |'


def lists(data):
    f=data['fit']
    assert [f[k] for k in ['n','failure','peak','union']]==[204800,1433,5874,7307]
    out=['# 为什么专门学力峰，反而少找出了最终失败','',
         '**模型确实学会了找更多力峰。名额固定时，它把一部分最终会成功的初态排到了最终失败的初态前面。** 在训练库的 4,096 个名额里，原失败从 78 降到 63，但“原失败或成功有峰”从 343.2 升到 395。两者可以同时成立。','',
         f"拟合区 {f['n']:,} 局，原规则判失败 {f['failure']:,} 局。每隔 1.25 毫秒看一次，如果动作中途短暂超过 50 N 也算正例，就再加 {f['peak']:,} 局最终成功的样本。扩大后的 {f['union']:,} 个正例中，{100*f['peak']/f['union']:.1f}% 最后成功。开局的打分在任何动作之前完成，策略仍只在每 40 毫秒动作结束时判超力。",'',
         '## 哪些场景换进来，哪些被移走','',
         '对照只学原成败。下表比较把力峰直接列为正例后，前一成名单的变化。原失败由末帧超力、其他安全失败、纯超时三项相加。扩大目标再加成功有峰。分数并列时按比例占名额，下文小数均由此产生。','',
         '| 样本 | 名额 | 原失败 | 末帧超力 | 其他安全失败 | 纯超时 | 成功有峰 | 成功无峰 | 扩大目标 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k,label in BATCHES.items():
        p=data[k];z=p['swaps']['dense_base'][0]
        out.append(flow(label+'全部',p['totals']))
        for tag,s in [('same','共同保留'),('leave','被移走'),('enter','新选入')]:
            out.append(flow(label+s,z[tag]))
        for tag in ['failure','peak','union']:
            np.testing.assert_allclose(z['enter'][tag]-z['leave'][tag],p['intervals']['dense_base_'+tag]['diff'])
    out+=['','训练库原失败新找到 14 局，漏掉原来能找到的 29 局。五库少覆盖 38.8 局原失败，其中末帧超力少 10 局，其他安全失败少 11.8 局，纯超时少 17 局。按任务拆开后，训练库差额主要来自大齿轮和 RJ45，五库主要来自圆杆。','',
          '| 任务 | 训练库原失败变化 | 训练库成功有峰变化 | 五库原失败变化 | 五库成功有峰变化 | 五库纯超时变化 |','|---|---:|---:|---:|---:|---:|']
    for i,s in enumerate(TASKS,1):
        row=[]
        for k in BATCHES:
            z=data[k]['swaps']['dense_base'][i]
            for a in (['failure','peak'] if k=='primary' else ['failure','peak','timeout']):
                row.append(number(z['enter'][a]-z['leave'][a]))
        out.append('| '+s+' | '+' | '.join(row)+' |')
    out+=['','## 学到什么和最后按什么排序，分别检验','',
          '共享模型从同一个开局输出两种概率。p 表示按原规则失败，h 表示最终成功的条件下出现过峰值。它的主名单只按 p 排。下表最后一行保持这个模型完全不动，改按 p + (1 − p)h 排。这是对排序方式的诊断。','',
          '| 比较 | 原失败变化 | 其中末帧超力变化 | 成功有峰变化 | 扩大目标变化 |','|---|---:|---:|---:|---:|']
    for k,label in BATCHES.items():
        for tag,t in [('dense_base','改标签减原标签'),('joint_base','共享减原标签'),('mix_joint','共享合并减只看原风险')]:
            out.append('| '+label+'，'+t+' | '+' | '.join(diff(data[k]['intervals'][tag+'_'+m]) for m in ['failure','contact','peak','union'])+' |')
    out+=['','直接改标签在两批都多找出成功有峰的场景。少找出原失败的差值在训练库的区间仍含零，五库的区间完全低于零。共享模型只看原风险时，训练库保留原名单上 78 个失败中的 75 个，另补进 1 个。五库保留 141 个中的 133 个，另补进 4 个。没有足够证据说共享学习损害原失败识别。','']
    return out

def probe(d):
    out=['## 辅助头有没有学到峰值','',
         '**原来的辅助头学得不充分。** 它从零权重起步，只随主网络更新了 100 次。我们把同一个共享网络的 256 维特征冻结，另用已知结局的训练记录拟合一个预测有峰的线性输出。只在原成功局内取前一成。训练留出找到的有峰样本从 188.7 增到 314.1，五库从 286.4 增到 552.5。输入特征里有这部分信息。这里同时换了拟合方法和正则化，不能单独归因于训练次数。','',
         '为比较不同底层特征，用完全相同的拟合程序再做四组。从刷新前、只学原失败、过线也算正例、共享模型分别取特征，单独拟合两个线性输出。找峰只用成功局，找原失败用全部局。原共享模型的两个输出保留作参照。AUC 是同库同任务内随机一正一负两条记录按分数排对的比例，并列计一半。','',
         '| 数据 | 线性输出用什么特征 | 成功局前一成有峰 | 找峰 AUC | 全部前一成原失败 | 找失败 AUC |','|---|---|---:|---:|---:|---:|']
    for k,label in BATCHES.items():
        for tag,t in PROBES.items():
            z=d[k]['rows'][tag]
            a=z['peak']; b=z['failure']
            out.append(f"| {label} | {t} | {number(a['hits'])} | {a['auc']:.3f} | {number(b['hits'])} | {b['auc']:.3f} |")
    out+=['','固定相同的拟合程序，刷新前的特征已能识别不少力峰。共享模型的特征与只学原失败的特征相比，两批找峰都没有表现出明确优势。原失败上的线性输出也没有超过原共享模型。','',
           '## 只增强找峰能力，能多找到最终失败吗','',
           '再做一次更直接的替换。把共享模型的原失败概率 p 保持不动，用拟合更充分的有峰概率 h，按 p + (1 − p)h 排序，同只看 p 比。在训练库，成功有峰多选入 43 局，而原失败从 76 到 60。五库成功有峰多选入 107.5 局，原失败从 137 到 122。后两项原失败差的区间都含零。**更会找峰，并不保证更会找最终失败。**','',
           '| 只改变一处 | 训练库变化 | 五库变化 |','|---|---:|---:|']
    for key,t in [('joint_current_peak','同样特征，重拟合后多找出多少成功有峰'),('joint_base_peak','相同拟合，改用共享特征多找出多少成功有峰'),('joint_base_failure','相同拟合，改用共享特征多找出多少原失败'),('mix_peak','固定 p 并入重拟合的 h，成功有峰变化'),('mix_failure','固定 p 并入重拟合的 h，原失败变化')]:
        out.append('| '+t+' | '+' | '.join(diff(d[k]['intervals'][key]) for k in BATCHES)+' |')
    out+=['','## 怎么用这个结果','',
          '关键度主排序继续预测原规则下的失败。力峰适合单列，用来提示曾经有碰撞但后来恢复的场景。要让它帮助主排序，值得先问在开局风险接近时，哪些历史力峰能预示下次真正失败。仅从开局估计“这次会不会出现过峰”容易优先选中能自行恢复的场景。已有的[复访记录](PEAK_HISTORY_RESULT_CN.md)和[重采样回算](PEAK_MULTIPLIER_RESULT_CN.md)回答这两个问题的一部分。','']
    return out


def main(root):
    f=root/'peakChanges126.json'
    a=json.loads(f.read_bytes())
    d=json.loads((root/'peakProbe126.json').read_bytes())
    assert digest(f)==d['source'] and a['source']==digest(root/'peakRefreshCheck125.json')
    for x,p in [(a['script'],'peak_changes.py'),(a['lib'],'peak_swaps.py'),(a['resample'],'rapid_stats.py'),
                (d['script'],'peak_probe.py'),(d['helper'],'peak_head.py')]:
        assert digest(root/p)==x
    for k,unit,n in [('primary',40960,40960),('transfer',37530,102400)]:
        assert len(a[k]['intervals'])==12 and len(d[k]['intervals'])==10
        assert a[k]['meta']['units']==d[k]['meta']['units']==unit
        assert a[k]['totals']['n']==n
        q=d[k]['rows']
        for m,z in [('official','failure'),('successful_peak','peak')]:
            x=d[k]['mix'][m]
            np.testing.assert_allclose(x['total']-a[k]['methods']['joint']['table'][z],x['enter']-x['leave'])
            np.testing.assert_allclose(x['enter']-x['leave'],d[k]['intervals']['mix_'+z]['diff'])
        for name in q:
            for u in q[name].values():
                assert 0<=u['hits']<=min(u['events'],u['places']) and 0<=u['auc']<=1
        assert a[k]['totals']['peak']==q['current']['peak']['events']
    assert all(m['error']<2.e-6 for g in d['fit'].values() for m in g.values())
    lines=lists(a)+probe(d)
    lines+=['## 复算范围','',
            '以上是看过[原覆盖结果](PEAK_REFRESH_RESULT_CN.md)后的原因排查。训练区 204,800 局用于拟合，其中成功 203,367 局。训练库留出 40,960 局，原噪声。五库 102,400 局，六成噪声，同初态先对预测值取平均。两批只能分别解读。辅助输出只在成功样本上学有无峰值，因此单独检验它时也只用成功局。实际选名单时看不到结局，使用全部初态。','',
            '冻结特征时只用训练区逐维标准化，标准差下限 0.01。两个输出分别最小化二分类交叉熵，权重平方和的系数为 0.00005，截距免罚。八次拟合的最大绝对梯度都小于 0.000002。只用于检验现有开局特征能读出多少信息，未调整已用于策略采集的关键度网络。','',
            '原名单变化每批 12 项，读出比较每批 10 项，各自按库、任务分层，固定前一成的原名单和并列比例，同一初态的对照一起重抽。用分层比率的影响量和 10,000 次随机正负号重抽求 95% 同时区间，单位为局。区间反映初态的抽样波动，未包含重新训练或重排名单的不确定性。与原四项比较的区间口径不同。没有将识别变化推算为策略收益。','',
            '[名单汇总](peakChanges126.json) · [拟合汇总](peakProbe126.json) · [名单复算](peak_changes.py) · [分组和区间](peak_swaps.py) · [特征读出](peak_probe.py) · [合成检验](test_peak_swaps.py)']
    return '\n'.join(lines)


if __name__=='__main__':
    print(main(Path(sys.argv[1])))
