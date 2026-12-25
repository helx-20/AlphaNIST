"""Read the frozen table comparison as either an additive difference or a cost ratio."""
from pathlib import Path
import sys,json
from proposal_joint import run
from stream_note import match

LABELS={'uniform_0':'十档不分裂，相对均匀不分裂','uniform_32':'十档加分裂，相对均匀不分裂',
        'ten_32':'十档加分裂，相对十档不分裂','direct_32':'两表都分裂，实测差除以原表分裂成本',
        'mixed_32':'两表都分裂，混合估计差除以原表分裂成本',
        'direct_base':'两表都分裂，实测差除以原表不分裂成本',
        'mixed_base':'两表都分裂，混合估计差除以原表不分裂成本'}


def ci(x,key='joint'):
    lo,hi=x[key]
    return f"{x['value']:+.3%} [{lo:+.3%}, {hi:+.3%}]"


def render(d):
    e=d['evidence']
    rows=e['rows']
    first=rows['uniform_32']['raw']
    both=rows['direct_32']['raw']
    assert first['joint'][1]<0 and both['joint'][0]<0<both['joint'][1]
    out=['# 十档抽样再加分裂，和全库均匀相比怎样','',
         f"**以全库均匀、不分裂为参照，十档表单独省 {-rows['uniform_0']['raw']['value']:.2%}，再加分裂合计省 {-first['value']:.2%}。** 两边都分裂时，十档相对原风险表的实测差为 {both['value']:+.2%}，同时区间跨零。", '',
         '这里衡量第 72,000 轮冻结策略在相同仿真步数下的梯度方差。分裂均用新版分裂头，每次每卡最多选 32 个来源，真实数量受空道限制。均匀表用十档实采的 160,116 个参照开局反向换算。两个实采组各有 288 个双卡批。', '',
         '| 对照 | 原始梯度 | 固定 Adam 分母 |','|---|---:|---:|']
    for k,label in LABELS.items():
        r=rows[k]
        out.append(f"| {label} | {ci(r['raw'])} | {ci(r['adam'])} |")
    out+=['','## 怎样读这几个差值','',
          '每个抽样表的不分裂成本为 $J_0=CV$，分裂成本为 $J_{32}=(C+D)(V-G)$。各表都用本表的参照局估计平均步数 $C$ 和中心化二阶矩 $V$，用候选局估计分裂额外步数 $D$ 和减少的二阶矩 $G$。每次重抽重算成本和分母。','',
          '- 实测差是十档分裂成本减原表分裂成本，包含两批独立采集的波动。两批反向求导精度不同，不能把差异只归到抽样表。',
          '- 混合估计只把不分裂时的换表差替换为同批反向换算，分裂增量仍来自各自实采。它不能当作两份分裂名单在相同轨迹上的直接对比。',
          '- 两项收益用各自的分母。相对均匀的合计成本比等于十档相对均匀的成本比，乘以十档分裂相对十档不分裂的成本比。','',
          f"这是看到原结果后的补充。沿用原来分层重抽的 10,000 份索引，把两种尺度下的 7 个补充量与[原表](PROPOSAL_SPLIT_RESULT_CN.md)的 24 项一起校正，合计 38 项，95% 临界倍数 {e['critical']:.5f}。原来的 24 项结论与实训筛选条件不变。", '',
          '作为复核，若只把原表第 1 加第 10、第 11 加第 10 两行的两种尺度纳入，共 28 项，同时区间下的原始梯度分别为 '+ci(rows['direct_base']['raw'],'check28')+'、'+ci(rows['mixed_base']['raw'],'check28')+'。','',
          '所有数值只描述冻结策略上的方差，未包含训练波动。[三批均匀对照](PROPOSAL_UNIFORM_CN.md) · [汇总](joint32x76.json) · [复算](proposal_joint.py)']
    return '\n'.join(out)


if __name__=='__main__':
    folder=Path(sys.argv[1])
    d=run(folder)
    match(d,json.loads((folder/'joint32x76.json').read_bytes()))
    print(render(d))
