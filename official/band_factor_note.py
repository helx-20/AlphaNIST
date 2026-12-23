"""Summarize the training-only crossed risk/history check."""
import json
from pathlib import Path
import sys
import numpy as np
from band_factor import MODES, CELLS, REFS, PAIRS, contrast
from state_risk import digest


def read(root):
    d=json.loads((root/'bandFactor63.json').read_bytes())
    assert d['budget']==5000 and d['tail']==350 and d['half']==900*32
    assert d['bands']==32 and d['strength']==8
    assert d['cohort']==digest(root/'cohort635000flowplain.json')
    for key,sha in d['audits'].items():
        assert sha==digest(root/(key+'.json'))
    assert [z['seed'] for z in d['paired']]==[66,67]
    for i,w in enumerate(d['windows']):
        assert (w['cut'],w['end'])==[(64000,128000),(128000,160000)][i]
        assert w['last_used']==w['cut']-350
        assert w['counts'][0]==sum(v['end']-v['begin'] for v in w['bounds'])
        for pair,interval in zip(d['paired'],w['bounds'],strict=True):
            assert pair['offsets'][i]==interval['prior']<=interval['begin']<interval['end']
            assert interval['begin']==interval['first']+interval['excluded']
        for mode in MODES:
            group=w['modes'][mode]
            assert tuple(group['cells'])==CELLS and group['deltas']==contrast(group['cells'])
            assert group['fallback']==dict(fixed=0,live=0)
    assert len(d['windows'])==2
    # The previous diagnostic pooled the same final cohort across its 500-update blocks.
    blocks=json.loads((root/'uniformBudget63.json').read_bytes())['windows']['59']['methods']
    for key,method in zip(REFS,('flatplain','pooltree','flowplain'),strict=True):
        row=d['windows'][1]['controls'][key]
        for field in ('per_10k','length','step_ess'):
            np.testing.assert_allclose(row['rates'][field],blocks[method]['pooled'][field],rtol=0,atol=1.e-10)
    return d


LABELS=('固定分档','更新分档','固定分档＋本槽历史','更新分档＋本槽历史')
BASE=('全库均匀','初始连续风险表','更新后连续风险表')
DELTAS=('仅用档内先验时更新分档','加本槽历史后更新分档','固定分档时加历史','更新分档时加历史','交互项')
STAGES=('56,000 至 58,000，开熵','58,000 至 59,000，关熵')


def render(d):
    a,b=d['windows']
    print('# 逐槽历史与更新后的风险排序能否互补？\n')
    r=b['modes']['exclusive']['cells']
    print(f"在关熵段的均匀训练记录中，按更新后的分数分档，再加入本槽历史，风险最高的 10% 初态覆盖了 "
          f"**{r['live_local']['top10']:.2%}** 的失败。保留相同的历史，改用初始分数分档，覆盖率为 "
          f"**{r['fixed_local']['top10']:.2%}**。两者很接近。"
          f"在开熵段，相应的覆盖率为 {a['modes']['exclusive']['cells']['live_local']['top10']:.2%} 和 "
          f"{a['modes']['exclusive']['cells']['fixed_local']['top10']:.2%}。\n")
    print('这是训练数据上的离线估计。先用更新风险、不分裂组建表，再拿均匀 PPO 在之后的开局检验。'
          '固定了策略、局长和每局结果，没有用测试数据。估计能否找到失败，与换表后能否把策略训得更好是两个问题。\n')
    for stage,w in zip(STAGES,d['windows'],strict=True):
        n,s,t,steps=w['counts']
        print(f'## {stage}\n')
        print(f"建表前共有 {w['history']:,} 个到期的开局。均匀组用于核对的后续开局为 {n:,} 个，"
              f"其中安全失败 {s:,} 局、纯超时 {t:,} 局，共执行 {steps:,} 步。\n")
        print('| 全库抽样 | 前 1% 覆盖 | 前 10% 覆盖 | 每万步失败 | 每万步有效失败 | 失败概率均方误差 |')
        print('|---|---:|---:|---:|---:|---:|')
        for keys,labels,values in ((REFS,BASE,w['controls']),(CELLS,LABELS,w['modes']['exclusive']['cells'])):
            for key,label in zip(keys,labels,strict=True):
                v=values[key]
                stats=v['rates']['per_10k']
                loss=f"{v['brier']:.6f}" if 'brier' in v else '—'
                print(f"| {label} | {v['top1']:.2%} | {v['top10']:.2%} | {stats[0]:.4f} | {stats[3]:.4f} | {loss} |")
        print()
    print('## 两种信息的增量\n')
    print('以下每列都是改变一项后的差值。交互项为第二行减第一行，也等于第四行减第三行。覆盖率差单位为百分点。\n')
    print('| 改动 | 开熵段前 10% 覆盖差 | 关熵段前 10% 覆盖差 | 开熵每万步有效失败差 | 关熵每万步有效失败差 |')
    print('|---|---:|---:|---:|---:|')
    for key,label in zip(PAIRS,DELTAS,strict=True):
        x,y=(v['modes']['exclusive']['deltas'][key] for v in d['windows'])
        print(f"| {label} | {100*x['top10']:+.3f} | {100*y['top10']:+.3f} | {x['ess']:+.4f} | {y['ess']:+.4f} |")
    print('\n## 同档同分的核对\n')
    print('主表的先验按同一档内的其他初态计算。排除本槽会让同档出现微小分差，曾失败的槽可能被排到同档后面。'
          '例如风险前 1% 只够取进最高档的一部分，排序对这种分差很敏感。下表改为计算先验时保留本槽，同档先验完全相同，'
          '重算后再按本槽记录修正后两行。\n')
    print('| 方法 | 开熵段前 1% 覆盖 | 关熵段前 1% 覆盖 | 开熵段前 10% 覆盖 | 关熵段前 10% 覆盖 | 开熵每万步有效失败 | 关熵每万步有效失败 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for key,label in zip(CELLS,LABELS,strict=True):
        x,y=(v['modes']['inclusive']['cells'][key] for v in d['windows'])
        print(f"| {label} | {x['top1']:.2%} | {y['top1']:.2%} | {x['top10']:.2%} | {y['top10']:.2%} | "
              f"{x['rates']['per_10k'][3]:.4f} | {y['rates']['per_10k'][3]:.4f} |")
    print('\n## 方法与限制\n')
    print('1. 每次取不分裂组当时的连续首帧风险排序，或固定最初的排序，全部任务混合为 32 档，同分同档。'
          '两者共用同一批已经到期的历史。每次更新只加入新到期的开局，原有历史按 900 轮半衰期衰减，采用[原逐槽历史的时间表](CATALOG_CN.md)。'
          '每次统计都给末尾的开局留足 350 步。')
    print('2. 令档内其他槽按出生时 1/(Nq) 还原后的失败率为 b。若没有其他样本，回退到全库其余初态，实际没有触发。'
          '仅用先验时取 r=b。加本槽历史时，若该槽有 n 次开局、f 次失败，取 r=(f+8b)/(n+8)。本槽的 n 和 f 已做时间衰减。')
    print('3. 四格均以一半全库均匀、一半按风险平方根成比例抽取。连续风险参照保留原先一半均匀、一半按风险本身成比例的规则，'
          '只作参照。覆盖率按五任务等权、任务内均匀取目标质量，边界同分平摊。有效失败数为失败权重和的平方除以权重平方和，再按预期总步数折算。')
    print('4. 同一步换表之前抽到的初态仍属旧表。每张卡额外排除建表时已用过的抽签序号。两段分别固定一张表评估，'
          '关熵段的三条参照与[均匀训练记录](uniformBudget63.json)合并后再折算的值一致。'
          '同一初态可被反复抽中，逐槽历史不能直接迁移到从未出现的初态。\n')
    print('[完整四格和两卡边界](bandFactor63.json) · [计算](band_factor.py) · [反例测试](test_band_factor.py) · '
          '[真实训练的失败量和成功率](CATALOG_YIELD_CN.md) · [逐段更新历史的另一项检查](DURATION_CN.md)')


if __name__=='__main__':
    render(read(Path(sys.argv[1])))
