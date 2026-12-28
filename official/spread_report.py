"""Summarize separately the prevalence and concentration of trajectory disagreement."""
from hashlib import sha256
from pathlib import Path
import sys,json,math
from statistics import mean

TASKS=('大齿轮','16 毫米销','12 毫米销','8 毫米杆','RJ45')
PIN='74dd99c4be59a9b364e4cc2575b8af56e2c6e87113098e4f7cee8fc973346e46'


def metrics(rows,m):
    def one(k):
        z=[r[k]['value'][m] for r in rows]
        terms=[0. if a==0 else a*a/r[k]['equiv'][m] for a,r in zip(z,rows,strict=True)]
        return sum(z),sum(terms)
    u,a=one('by88')
    v,b=one('by92')
    c=sum(r['by88']['value'][m]*r['by92']['value'][m]/r['cross'][m]
          for r in rows if r['cross'][m] is not None)
    assert a>0 and b>0 and 0<=c<=(1+1.e-12)*math.sqrt(a*b)
    return u*u/a,v*v/b,u*v/c if c>0 else None,c/math.sqrt(a*b)


def main(home):
    raw=(Path(home)/'spreadProfile97.json').read_bytes()
    assert sha256(raw).hexdigest()==PIN
    q=json.loads(raw)
    assert q['arms']==['P','M','E','W','EW'] and q['measures']==['all','first8','next24','after32','timeout','failure']
    assert min(q['minima'])>=2 and q['minima'][-2:]==[14,15]
    p=q['profiles']
    print("""# 把一半加份留给前八步的失败，会集中在哪些初态？

**给早败多分名额后，练习更集中在少数初态。** 在原库 88–92 千轮的训练记录上，若先把一半额外名额专门按前八步的成败分歧分配，前八步的「先败后成」频率由 0.618% 增至 1.115%，但这些贡献只相当于 1,831 个等量初态，原来为 3,056 个。若同时把两种分数都开平方再分，频率为 0.678%，等效初态数增至 4,270 个。代价是第九步以后的分歧和超时分歧都少了。

[方案](SPREAD_PLAN_CN.md)只读原库的训练记录。每个训练槽在 84–88 和 88–92 千轮至少完成 14、15 局。两个时窗都用 76–84 千轮制成的同一批表。以下是对原库记录换算目标份额，不能当作实际训练曲线。

## 同一初态抽两局，先失败后成功的概率

P 每个初态一份。另四张表都保留原份，再加一倍。M 用全部分歧，E 把一半加份单独按前八步分歧分配。W、EW 分别把 M 和 E 用到的分数开平方后再分配。第一局和第二局从同槽不放回抽取，次序由抽签决定。表中前四项相加为总分歧率，按任务各占两成。末列只看第一局失败，不要求另一局成功。

| 千轮 | 表 | 安全失败 1–8 步 | 9–32 步 | 33–350 步 | 纯超时 | 总分歧率 | 第一局失败率 |
|---|---|---:|---:|---:|---:|---:|---:|""")
    for stage,label in [('by88','84–88'),('by92','88–92')]:
        for k in q['arms']:
            values=[mean(r[stage]['value'][i] for r in p[k]) for i in [1,2,3,4,0,5]]
            assert math.isclose(sum(values[:4]),values[4])
            print('|',label,'|',k,'|',' | '.join(f'{100*a:.3f}%' for a in values),'|')
    print(r"""
## 覆盖和集中程度

覆盖率只计获得额外份数的初态，其各槽分歧率之和占该任务全库的比例，五任务等权。每格先列 84–88 千轮，后列 88–92 千轮。等效槽数先按任务分配总量的 1/5，再合并全部初态的贡献 $x_i=p_i d_i$，算 $(\sum x_i)^2/\sum x_i^2$。早败用 $d_8$。数越大表示贡献分散在更多槽。它与[实际训练中按失败权重合并](EXPOSURE_DENSE_CN.md)的分母和样本都不同。

| 表 | 额外加份槽数 | 单槽最多总份数 | 总分歧覆盖 | 早败分歧覆盖 | 总分歧等效槽 | 早败分歧等效槽 |
|---|---:|---:|---:|---:|---:|---:|""")
    for k in q['arms']:
        rows=p[k]
        f=sum(r['extra_slots'] for r in rows)
        mm=max(r['max_copies'] for r in rows)
        overlap=[' / '.join(f"{mean(r[t]['coverage'][i] for r in rows):.1%}" for t in ('by88','by92'))
                 for i in (0,1)]
        eff=[' / '.join(f'{x:,.0f}' for x in metrics(rows,i)[:2]) for i in (0,1)]
        print(f'| {k} | {f:,} | {mm} |',' | '.join(overlap+eff),'|')
    print(r"""
## 两窗的分歧是否集中在相同初态

下表每项依次为两窗等效槽数 $K_1$、$K_2$，跨窗比值 $K_{12}$ 和贡献向量的余弦。$K_{12}$ 的分子为两窗贡献总量的乘积，分母为相同初态贡献的乘积之和。余弦 $\sqrt{K_1K_2}/K_{12}$ 越接近 1，表示集中在越相似的槽上。无交集且两边都有贡献时记 0。两窗都沿用同一份开局表，持续的高权重本身也会提高余弦。两段来自同一条训练曲线。

| 表 | 任务 | 总分歧 K₁ / K₂ / K₁₂ / 余弦 | 早败分歧 K₁ / K₂ / K₁₂ / 余弦 |
|---|---|---:|---:|""")
    for k in q['arms']:
        for j,t in enumerate((*TASKS,'五项合并')):
            rows=p[k] if j==5 else [p[k][j]]
            fmt=[]
            for m in (0,1):
                a,b,c,r=metrics(rows,m)
                val='无交集' if c is None else f'{c:,.0f}'
                fmt.append(f'{a:,.0f} / {b:,.0f} / {val} / {r:.3f}')
            print('|',k,'|',t,'|',' | '.join(fmt),'|')
    print("""
四张表都在总分歧、早败和覆盖之间做了取舍。只看早败频率会偏向少数反复出错的槽，只看覆盖又会忽略每次练习时遇到分歧的概率。实际抽样还叠加风险刷新。这里没有把某次成败差归因给具体动作，也没有估计换表的成功率或梯度方差。

[逐任务汇总](spreadProfile97.json) · [取数与计算](spread_bag.py) · [小样本穷举](test_spread_bag.py)""")

if __name__=='__main__':
    main(sys.argv[1])
