"""Regenerate the exploratory envelope note, preserving the finite-archive scope."""
import json,sys
from pathlib import Path
import math
from slot_limit import HASHES,CACHE,PIN,FIRST

NAMES=('原始梯度','固定 Adam 分母')


def inspect(root):
    d=json.loads((root/'slotLimit95.json').read_bytes())
    assert d['data']==PIN and d['first3']==CACHE and d['inputs']==HASHES
    assert tuple(d['metric'])==('raw','adam')
    assert [a['source'] for a in d['files']]==list(HASHES)
    assert [a['first'] for a in d['files']]==list(FIRST)
    out=list(d['metric'].values())
    for m in out:
        assert m['episodes']==sum(r['episodes'] for r in d['files'])
        assert m['slots']<=262144 and m['steps']==sum(r['steps'] for r in d['files'])
        assert len(m['without'])==7 and 0<m['one']<m['slots'] and 0<m['one_value']<1.
        assert m['by_path']<=m['by_file']<=m['ratio']<=1.
        for k,v in dict(ratio=m['root_mass']**2/m['current'],uniform=m['root_mass']**2/m['uniform_cost'],
                        by_file=m['source_peak']**2/m['current'],root_mass=m['source_peak']+m['root_gap']).items():
            assert math.isclose(m[k],v,rel_tol=1.e-11)
    assert all(out[0][k]==out[1][k] for k in ('episodes','slots','one','distinct_sources','steps'))
    return d,out


def report(root):
    d,ms=inspect(root)
    r,a=ms
    print('# 只改开局抽样，现有记录上能把梯度方差减半吗？\n')
    print(f'允许事后看过每局结果，再给每个开局槽自由设定正倍率，原始梯度最多省 **{1-r["ratio"]:.2%}**，固定 Adam 分母下最多省 **{1-a["ratio"]:.2%}**。两列各自求最优，参照为现行风险重采样。')
    print(f'\n这是冻结 72,000 轮策略后，{r["episodes"]:,} 个不分裂开局上的经验极限。它回答同一批数据上单独换开局表的空间。**不能外推到总体，不能作为可部署的降幅。** 允许改变动作分布、回报估计、分裂或联合优化时需要另算。\n')
    print('## 自由度越多，事后成绩越乐观\n')
    print('表中为同仿真步数下剩余的方差成本，越小越好。前三行以全部记录的现行开局表为 100%，最后一行换分母。\n')
    print('| 允许怎样选倍率 | 原始梯度 | 固定 Adam 分母 |')
    print('|---|---:|---:|')
    for k,n in [('by_path','每局知道结局后各自选'),('by_file','同一份记录内，同槽共用'),('ratio','七份合并，同槽共用'),('uniform','七份同槽共用，相对均匀重采样')]:
        print(f'| {n} | {r[k]:.3%} | {a[k]:.3%} |')
    print(f'\n训练库共有 262,144 个槽。本次覆盖 {r["slots"]:,} 个，其中 {r["distinct_sources"]:,} 个在多份记录中出现，{r["one"]:,} 个只出现一局。后一类占 {r["one_cost"]:.2%} 的步数，原始和固定分母二阶矩各占 {r["one_value"]:.2%}、{a["one_value"]:.2%}。它们在逐槽计算时仍相当于预知了这一局结局。未见槽在这笔账上不占质量。\n')
    print('## 只改变开局概率时的下界\n')
    print('对每个槽 s，将已观测步数相加为 Cₛ，将已乘开局权重平方、用两份固定中心计算的整局梯度内积相加为 Vₛ。此次每局内积均为正。把抽样概率乘 rₛ 后，对应的重要性权重除以 rₛ，整体归一化常数在两因子间相消。按原分布上的记录重算，记账公式为\n')
    print('**J(r) = (Σ rₛ Cₛ)(Σ Vₛ/rₛ) ≥ (Σ √(Cₛ Vₛ))²。**\n')
    print('柯西不等式在 rₛ 与 √(Vₛ/Cₛ) 成比例时取等。这里甚至没有要求均匀抽样保底。原始量可整体除以开局数平方，各比值不变。均匀开局以 1/qₛ 为倍率，qₛ 为现行抽样概率。每份内部先选、最后再合并的行对每个“记录来源和槽”的组合各给一个倍率。\n')
    print('## 同一个槽多见到几局，极限怎样变化？\n')
    print('前六份每卡各有 256 个独立参照道，第七份每卡 128 个。先枚举前六份的所有非空组合，每个组合单独归一，列剩余比例的算术平均和范围。行间有共同数据，范围描述组合差异。\n')
    print('| 份数 | 组合 | 原始梯度 | 固定 Adam 分母 |')
    print('|---:|---:|---:|---:|')
    for i in range(1,7):
        z=[m['subsets'][str(i)] for m in ms]
        assert all(t['subsets']==math.comb(6,i) for t in z)
        print(f'| {i} | {z[0]["subsets"]} | '+' | '.join(f'{t["avg"]:.2%} [{t["min"]:.2%}, {t["max"]:.2%}]' for t in z)+' |')
    print('\n每次从七份中留掉一份，原始梯度的剩余比例范围为 '+f'{min(r["without"]):.2%}–{max(r["without"]):.2%}，固定分母为 {min(a["without"]):.2%}–{max(a["without"]):.2%}。\n')
    print('## 来源与局限\n')
    print('在看过前三份数据后扩大到七份，属于探索。只纳入同一策略、同一开局表、同一组中心、第 352 至 415 步出生并跟到首次终止的参照局。每份 288 个双卡批，逐批核回原开局数、步数和两列二阶矩，跨批核对随机流和初态摘要。没有使用分裂名单或测试库。\n')
    print('| 记录 | 双卡批起号 | 开局数 | 不同槽 |')
    print('|---|---:|---:|---:|')
    for f in d['files']:
        print(f'| [{f["source"]}]({f["source"]}) | {f["first"]:,} | {f["episodes"]:,} | {f["slots"]:,} |')
    print('\n[原始记录汇总](slot_limit_read.py) · [逐槽计算和合并恒等式](slot_limit.py) · [结果和源文件摘要](slotLimit95.json) · [实际拟合的逐槽方案](SLOT_RESULT_CN.md)')


if __name__=='__main__':
    report(Path(sys.argv[1]))
