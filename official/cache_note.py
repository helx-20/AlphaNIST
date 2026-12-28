"""Render paired frozen M/MR comparisons after independently verifying the archived summaries."""
from pathlib import Path
import json,sys
import numpy as np
from cache_stats import analyze


NAMES={'sweep':'整段梯度','mini':'首小批梯度','update':'20 步后策略参数增量'}


def md(a):
    n=a['paired']
    assert a['family']==20 and n==64 and a['seed']==982064
    assert len(a['items'])+len(a['missing'])==20
    s=a['items']
    def fmt(k,unit=100):
        if k not in s:
            assert k in a['missing']
            return '不可估'
        t=s[k]
        if unit==100:
            x,y,z=(t[b]*unit for b in ('point','lo','hi'))
            return f'{x:+.3f}% [{y:+.3f}, {z:+.3f}]'
        return '{:.5g} [{:.5g}, {:.5g}]'.format(*(t[b] for b in ('point','lo','hi')))
    l=[]
    def emit(*txt):
        l.extend(txt)
    def gate(k):
        h=a['gate'][k]
        if h['halves']:
            return '两项均降低过半'
        if h['improves']:
            return '两项均降低，未确认减半'
        return '未确认两项均降低'
    emit('# 从安全失败前重开，会让梯度和参数更新更稳定吗？','',
         '同一份训练初态表上，允许重开相对从头走，'+'，'.join(v+gate(k) for k,v in NAMES.items())+'。'
         '这里的两项指围绕本组均值的方差，以及相对从头走组均值的均方误差。两者相差均值偏移的平方。','',
         '固定 84,000 轮模型和一份双卡存档。M 按[加一倍混合初态](DENSE_PROBE_CN.md)的表从头采样。'
         'MR 抽到有可用存档的初态后，半数概率从上次安全失败前八步开始。'
         '比较只反映这份存档、这个策略下的数据分布，不能把它当成[实训四个点的成功率差](RETURN_RESULT_CN.md)的因果分解。','',
         '## 方差、误差与方向','',
         '方差、均方误差均报 MR 减 M，除以相应的 M 方差。负数有利。'
         '方括号是全表共同的 95% 区间，百分数列的端点也用百分数。','',
         '| 观察量 | 方差变化 | 误差变化 | 按两项上端判定 |','|---|---:|---:|---|')
    for k,v in NAMES.items():
        emit(f'| {v} | {fmt(k+"_variance")} | {fmt(k+"_error")} | {gate(k)} |')
    emit('','| 两组均值的关系 | 整段梯度 | 参数增量 |','|---|---:|---:|')
    for k,name in [('shift','偏移平方 / M 方差'),('projection','投影倍率减一'),('orthogonal','正交偏移平方 / M 方差'),
                   ('B','M 均值的平方范数 B'),('C','两均值内积 C')]:
        unit=1 if k in ('B','C') else 100
        emit('| '+name+' | '+' | '.join(fmt(j+'_'+k,unit) for j in ('sweep','update'))+' |')
    emit('','异批内积去掉了同批波动，平方量估计可出现负值。近零时一阶近似的区间需谨慎。'
         'B、C 以原单位报告。投影倍率为 C/B，只有两者的共同区间下端都为正才解释这个倍率。'
         '若 B 在全样本或任一留一结果不为正，该项和正交项均不报。','',
         '按以上条件，'+'，'.join(NAMES[k]+('可以' if a['gate'][k]['direction'] else '暂不能')+'解释投影倍率'
                                      for k in ('sweep','update'))+'。','',
         '## 波动发生在哪一步','',
         '| 来源 | M | MR | 差额占相应总方差 |','|---|---:|---:|---:|')
    for k,title,metric in [('sweep','整段梯度','sweep_variance'),('mini','首小批，逐行求和','mini_variance'),
                           ('shuffle','其中，随机取四分之一的额外波动','mini_shuffle'),
                           ('permuted','首小批，只看一次实际打乱','mini_permuted'),
                           ('update','20 步增量','update_variance'),('order','其中，排列不同','update_order'),
                           ('remainder','其中，排列以外','update_remainder')]:
        m,h=a['levels'][k]
        emit(f'| {title} | {m:.6g} | {h:.6g} | {fmt(metric)} |')
    emit('','首小批主项用整段方差加上每卡无放回抽四分之一的条件方差。'
         '每卡先单独求条件方差，两卡结果相加除以四。随机排列一项以首小批总方差为分母。'
         '实抽列为单次打乱估计，分母取实抽 M 方差。'
         '每份数据另从同一优化器状态重放两次，记录两次参数增量差的平方范数的一半 W。'
         '两次平均增量的方差加 W 的均值的一半，得到一次更新的总方差。'
         '减去 W 的均值是排列以外的分量，该差的样本估计可为负。','',
         '## 存档和重开覆盖','',
         '两卡各从空存档运行 16,384 步。每批复制固定存档，动作、抽槽和重开抽签分别重新播种。'
         '每批都从全道正常初态出发，首抽、输入与首个动作逐卡一致。各组先走 352 步，再观察 32 步。'
         '观察中的重开步按该步出动作前的状态计，结束后的下一局按其自己的起点计。','',
         '| 卡序 | 固定可用槽 | 具备存档的重置 | 选择重开 | 其中来自固定存档 | 其中来自本批 | 恢复局龄均值 | 最大回读误差 |',
         '|---|---:|---:|---:|---:|---:|---:|---:|')
    for t in a['coverage']:
        emit('| {rank} | {slots:,} | {available:,} | {count:,} | {from_warm:,} | {from_batch:,} | {clock:.2f} | {error:.2g} |'.format(**t))
    emit('','| 观察段 | 步数 | 成功 | 安全失败 | 纯超时 |','|---|---:|---:|---:|---:|')
    for k,j,title in [('M',0,'M 从头走'),('MR',0,'MR 从头走'),('MR',1,'MR 重开')]:
        t=np.sum([u[k][j] for u in a['coverage']],0)
        emit('| '+title+' | '+' | '.join(f'{x:,}' for x in t)+' |')
    emit('','上表只数观察段内发生的结局，分组有选择效应，不能直接比较两类开局的成功概率。','',
         '## 复算','',
         f'按[登记方案](CACHE_VARIANCE_CN.md)将 {n} 个双卡配对批逐批留出，统一做 10,000 次高斯乘子重抽。'
         f'20 项中 {len(s)} 项可估，共同临界倍数 {a["critical"]:.5f}。'
         '区间不含不同存档、不同训练种子或继续训练带来的不确定性。','',
         '数据包括[短测](cacheGram97pilot.json)、[正式逐批内积](cacheGram97formal.json)与[统计结果](cacheResults97.json)。'
         '从 official 目录执行以下命令可复算。','',
         '~~~bash','python cache_stats.py cacheGram97formal.json /tmp/cache97-check.json',
         'cmp /tmp/cache97-check.json cacheResults97.json','python cache_note.py .','~~~')
    return '\n'.join(l)


def report(folder):
    data=json.loads((folder/'cacheResults97.json').read_bytes())
    assert data==analyze(folder/'cacheGram97formal.json')
    pilot=json.loads((folder/'cacheGram97pilot.json').read_bytes())
    assert pilot['part']=='pilot' and len(pilot['rows'])==2
    return md(data)


if __name__=='__main__':
    print(report(Path(sys.argv[1])))
