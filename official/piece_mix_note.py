"""Read-only audit of terminal counts and centered advantages in matched offline pools."""
import json,sys
from pathlib import Path


def run(root):
    a=json.loads((root/'piecePools97.json').read_bytes())
    order=a['order']
    rows=[]
    for arm,res in a['results'].items():
        assert len(res['files'])==2
        for window,group in res['windows'].items():
            for d,z in group.items():
                assert z['n']==512 and len(z['mean'])==len(order)==30 and z['better'][0]==512
                rows.append((arm[4:].upper(),window,int(d),dict(zip(order,z['mean']))))
    assert len(rows)==12
    mix=[v for arm,w,d,v in rows if d==8]
    def fmt(k):
        q=[v[k] for v in mix]
        return f'{min(q):.1%} 至 {max(q):.1%}'
    def gap(k):
        q=[100*(v[k+'_10']-v[k+'_0']) for v in mix]
        return f'{min(q):+.2f} 至 {max(q):+.2f}'
    print('# 按 32 步分配重抽次数，失败信号能多保留多少？')
    print()
    print(f"沿用双池每批取八分之一的比例，按片段内优势平方和分配次数，小批中平均优势的方差降到随机抽取的 **{fmt('scalar_0')}**，失败终止行占比的方差降到 **{fmt('event_0')}**。把打分中 10% 的份额给失败终止行，后者进一步降到 **{fmt('event_10')}**，前者相对随机基准增加 {gap('scalar')} 个百分点。")
    print()
    print("这两列来自同一池已有的标量。它们能验证抽入数据的组成是否稳定，不能推断策略梯度的降幅或成功率。表内的 10% 是本次探索用的候选，没有搜索最佳比例。")
    print()
    print('## 每列相对同池均匀抽样的方差')
    print()
    print('按每池比值再平均。数字越小，给定这份数据、只换小批排法时波动越小。每格按「平均优势 / 失败终止行占比」排列。')
    print()
    print('| 轨迹 | 轮次 | 每批抽取 | 只按优势 | 混入一成失败 | 只按失败 |')
    print('| --- | --- | ---: | ---: | ---: | ---: |')
    for arm,w,d,v in rows:
        def col(t):
            return f"{v['scalar_'+t]:.2%} / {v['event_'+t]:.2%}"
        print(f"| {arm} | {w} | 1/{d} | {col('0')} | {col('10')} | {col('100')} |")
    print()
    print('## 双池比例下，哪些片段能多用几次')
    print()
    print('| 轨迹 | 轮次 | 打分 | 多用的片段占比 | 多用片段覆盖的优势平方 | 覆盖失败 | 每批都出现的失败 |')
    print('| --- | --- | --- | ---: | ---: | ---: | ---: |')
    for arm,w,d,v in rows:
        if d!=8:
            continue
        for t,l in [('0','优势'),('10','混合'),('100','失败')]:
            m=[f'{v[k+"_"+t]:.2%}' for k in ['rows_gt1','energy_gt1','failed_gt1','failed_full']]
            print(f"| {arm} | {w} | {l} | "+' | '.join(m)+' |')
    print()
    print("多用指 20 批内出现至少两次。每批都出现指该行的次数为 20，每批恰有一份。失败终止行包括超时和安全失败，按终止所在的片段计。一段可能跨局，可能包含多次失败。所有比例都按行或事件计，没有把副本视为新的独立试验。")
    print()
    print('## 数据与计算')
    print()
    print("取历史 W（侧重高优势片段）和 R（均匀挑片段）两条训练轨迹，各用 113,001–113,064 与 113,937–114,000 轮的**挑选前**全池。每条轨迹每个窗口有 64 轮 × 2 卡 × 4 个连续块，共 512 个单卡池。每池 4,096 道，每道 32 行。两条轨迹共 2,048 池、268,435,456 行。各列使用相同的数据，每个比例在单卡池内单独计算。相邻池可能相关，结果是描述性统计。")
    print()
    print("每池把原优势减去池均值。每列有 32 行，共用一个出现次数 n，按本列优势平方和占比与失败终止行占比的加权和 v 分配。先给每列一次，后续每次给 v/[n(n+1)] 最大者，直到每列平均 20/d 次，d 为整池与小批大小之比。次数上限 20，零分列分摊剩余额度。该分配使 Σv/n 最小。分配时只要求同列行的次数相同，进入小批时各行分开排。")
    print()
    print("将次数同为 g 的行打乱，每行连续写 g 份，按顺序循环发到 20 个小批，再均匀随机选循环起点。任意一批中单行出现概率为 g/20，入选后权重 20/(dg)，因此固定数据、固定参数、固定标准化时，按行取均值的期望等于原池均值。实际训练参数会在批间改变。")
    print()
    print("计算时枚举全部 20 个起点。同一频次的 f 行里抽到 m 行，记原行值之和 S，平方和 V，这组对加权总和的条件均值是 (20/g)mS/f，条件方差是 (20/g)²m(f−m)(V−S²/f)/[f(f−1)]。单行组贡献的条件方差为零。各组独立打乱，先加各组方差，再加总均值在起点间的方差，最后除以整池行数的平方。基准抽同样多的行且不放回。每个池都用精确公式，无需反复抽签。")
    print()
    print('历史轨迹含原有开局权重。这里拿未补权的两个标量模拟均匀目标，未重建当时带权的梯度。当前逐行梯度组继续按原登记运行。若要把本次方案用于训练，先在同一新池比较真实梯度、失败与成功样本贡献和仿真成本。')


if __name__=='__main__':
    run(Path(sys.argv[1]))
