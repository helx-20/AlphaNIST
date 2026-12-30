"""Summarize actual per-card normalization and fragment composition before PPO."""
from pathlib import Path
import json
import numpy as np
from wpick_affine import digest,POLICY
from dense_stage_note import read,heading,row


def verify(root):
    for n in (36,2000):
        a=read(root/f'wpickScale118U{n}.json')
        t=read(root/f'WpickGrowplainS80U{n}.json',a['receipt'])
        assert a['source']==digest(root/'wpick_affine.py') and t['code']==a['code']==POLICY
        assert a['ddof']==1 and a['rows_per_card']==131072 and a['n']==n
        assert a['groups']==[r['hashes'][f'groups-{j}.pt'] for j,r in enumerate(t['ranks'])]
        r=a['all']
        parts=a['windows']
        h=36 if n==36 else 500
        assert [p['start'] for p in parts]==list(range(1,n+1,h)) and [p['end'] for p in parts]==list(range(h,n+1,h))
        assert sum(y['pools'] for y in parts)==r['pools']==2*n
        assert r['failure_used']==t['total']['selected_failures'] and r['failure_all']==t['total']['failed']
        for key,z in r.items():
            if not isinstance(z,dict):
                continue
            values=[y[key] for y in parts]
            np.testing.assert_allclose(z['mean'],np.mean([u['mean'] for u in values]),rtol=1.e-12,atol=1.e-12)
            for x in [z,*values]:
                assert np.isfinite(list(x.values())).all() and x['p05']<=x['median']<=x['p95']
    return [r,*parts]


def main(root):
    records=verify(root)
    r=records[0]
    print('# 优先选取优势波动大的片段，实际送进策略损失的系数变了多少')
    print(f'\nW 组连续训练 2,000 轮。每张卡只取全池四分之一的行，却平均包含全池 {r["centered_share"]["mean"]:.2%} 的优势离差平方和。'
          f'重算标准化和总权重后，原有标准化优势前的系数平均变成 {r["slope"]["mean"]:.3f} 倍。另有均值变化带来的平移。')
    print('\n以下比较固定在同一份入选数据上。用全池均值 m、样本标准差 s，把原优势写成 U=(A−m)/s。'
          '入选行仍按原算法重算均值 m′ 和标准差 s′，两个标准差都按原代码加 10⁻⁸。'
          '全池原权重的均值记为 v，入选行校正后权重均值记为 v′。每行校正后权重记为 w′。')
    print('\n用入选数据标准化后，乘权优势可以重写成 (w′/v) × (bU + a)。其中 b=(v/v′)(s/s′)，a=(v/v′)(m−m′)/s′。'
          '本表由每段优势和与平方和按双精度复算，略去单精度舍入。只能解释优势输入，不包括后续截断、价值损失、熵项和优化器的变化。')
    print('\n## 尺度是在哪一步改变的\n')
    heading(['轮次','标准差比 s′/s','标准差倒数比 s/s′','权重比 v/v′','总倍率 b','卡池间 5%–95% 分位','平移 a'])
    for i,d in enumerate(records):
        name='全部' if i==0 else str(d['start'])+'–'+str(d['end'])
        b=d['slope']
        row([name,*[f"{d[k]['mean']:.4f}" for k in ('selected_sd_ratio','sd_multiplier','weight_multiplier','slope')],
             f"{b['p05']:.4f} 至 {b['p95']:.4f}",f"{d['shift']['mean']:+.5f}"])
    print('\n每轮两张卡各一池，先逐池相乘再平均。分位数表示各池的分散程度。两个因子的平均数相乘未必等于平均倍率。')
    print('\n## 每轮保留四分之一，留下了哪些数据\n')
    heading(['轮次','入选离差平方占比','按概率预计占比','除以四倍入选率后占比','必选片段比例','必选片段离差平方占比','保留失败终止帧比例'])
    for i,d in enumerate(records):
        name='全部' if i==0 else str(d['start'])+'–'+str(d['end'])
        row([name,*[f"{d[k]['mean']:.3%}" for k in ('centered_share','expected_share','corrected_share','ceiling','ceiling_energy')],
             f"{d['failure_used']/d['failure_all']:.3%}"])
    print('\n离差平方统一以全池原均值为中心。按入选概率校正后，其占比的条件期望恰为 25%。'
          '实际标准化仍用未加权的入选数据，入选离差越大，重算的标准差通常越大。'
          '末列为窗口内各池合并后保留的失败终止帧比例，不能当成失败率。')
    print('\n数据只来自本次训练。以上数字是过程描述，未估计不同种子间的波动，也没有用成败标签调整入选规则。'
          '是否提高成功率请看[两千轮实训](PICK_TRAIN_RESULT_CN.md)。'
          '可查[逐窗统计](wpickScale118U2000.json)、[公式核验](test_wpick_affine.py)和[复算程序](wpick_affine.py)。')


if __name__=='__main__':
    main(Path(__file__).resolve().parent)
