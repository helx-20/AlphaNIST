"""Display root-level concentration without treating leaf weights as independent samples."""
import json,sys
from pathlib import Path
from root_failure import METHODS,NAMES,run

TITLE=('动态，不分裂','动态，独立二分','固定，不分裂','固定，独立二分')


def render(d):
    rows=[d['arms'][k] for k in METHODS]
    a,b,c,e=[x['total'] for x in rows]
    out=['# 失败权重更接近，是否能在每万步里看到更多有效失败','',
         f'**固定表分裂时，按权重算的有效数已达失败开局数的 {100*e["fraction"]:.1f}%，动态表为 {100*b["fraction"]:.1f}%。** '
         f'动态表遇到更多失败，按每万步比较，固定表为 {e["per10k"]:.3f}，动态表为 {b["per10k"]:.3f}。'
         '一张表的权重更接近，另一张表每个失败开局的平均权重更小。两项要放在一起看。','',
         '四条线从同一个 72,000 轮模型出发，各续训 8,000 轮。动态表按风险重采初态，固定表按初态估算梯度二阶矩和局长。'
         '两张表均比较同表不分裂和新版独立二分。两段各去掉末尾不足 350 步观察的开局。失败包括安全失败和纯超时。','',
         '## 先把同一开局的失败合起来','',
         '用 $w=p/q$ 表示该次开局的目标概率除以抽中概率。令 $Y$ 为这次开局的失败路径权重之和。不分裂时成功为 0，失败为 $w$。'
         '二分后两路都成功为 0，一成一败为 $w/2$，两路都失败仍为 $w$。每次真正行动的开局记一次，重复抽到同一初态仍是另一次开局。','',
         r'令 $F$ 为 $Y>0$ 的开局数，$S=\sum Y$，$Q=\sum Y^2$。按权重计算的有效失败数为 $S^2/Q$。除以 $F$ 后得到 $1/(1+\mathrm{CV}_{+}^2)$，其中 $\mathrm{CV}_{+}$ 是正权重的标准差除以均值。这个比例以等权为 100%，无法衡量梯度方向、轨迹相关性或训练收益。','',
         '|设置|完整开局|失败开局|失败路径|失败开局平均权重|权重变异系数|有效数占比|每万步失败开局|每万步有效失败|',
         '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name,g in zip(TITLE,rows,strict=True):
        v=g['total']
        out.append(f'|{name}|{v["roots"]:,}|{v["fail_roots"]:,}|{v["raw"]:,}|{v["positive_mean"]:.4f}|{v["cv"]:.4f}|{v["fraction"]:.2%}|{v["observed10k"]:.4f}|{v["per10k"]:.4f}|')
    out+=['','步数包括共同前缀一次和二分后两路的实际步数。原账中的 base 已包含两路剩余步数的均值，再加 extra 的同一均值才是总步数。每行先合并两卡、两段、五任务的加总量，再计算比值。','',
          '## 分裂改变了哪一项','',
          '每万步有效数是每万步失败开局数乘以有效数占比。依次替换两项并对两种顺序取平均，得到以下两项贡献，单位为每万仿真步的有效失败数。','',
          '|比较|遇到失败的频率贡献|权重集中程度贡献|合计变化|','|---|---:|---:|---:|']
    for name,x in zip(('动态表分裂减不分裂','固定表分裂减不分裂','不分裂时固定减动态','分裂时固定减动态'),d['contrasts'].values(),strict=True):
        out.append(f'|{name}|{x["frequency"]:+.5f}|{x["concentration"]:+.5f}|{x["difference"]:+.5f}|')
    out+=['','## 如何同时考虑小权重和等权','',
          r'令 $r=P(Y>0)$，正权重的均值和方差为 $m,s^2$。则 $\mu=E[Y]=rm$。在同一策略、目标分布不变且正确修正抽样概率时，$\mu$ 不随采样方案变化。设每个原开局的平均总步数为 $C$。','',
          r'$$ C E[Y^2]=C r(m^2+s^2)=C\mu m(1+\mathrm{CV}_{+}^2),\qquad \mathrm{ESS}_{10000}=\frac{10000\mu^2}{C E[Y^2]}. $$','',
          '固定目标时，优先让失败权重小且接近，同时控制花费。直接事后改权重会改变估计目标。'
          '在独立开局、按平均时长换算总步数的近似下，失败率估计的方差系数还要减去 $C\\mu^2$。','',
          r'$$ C\mathrm{Var}(Y)=\underbrace{Crs^2}_{\mathrm{spread}}+\underbrace{Cr(1-r)m^2}_{\mathrm{occurrence}}. $$','',
          '|设置|每开局步数 C|加权失败率|C × 二阶矩|C × 方差|权重分散项|出现与否项|分散项占方差|',
          '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,g in zip(TITLE,rows,strict=True):
        v=g['total']
        out.append(f'|{name}|{v["C"]:.3f}|{v["mu"]:.4%}|{v["moment"]:.5f}|{v["variance"]:.5f}|{v["dispersion"]:.5f}|{v["occurrence"]:.5f}|{v["share"]:.2%}|')
    out+=['',f'固定表分裂后，按权重算的每万步有效数略有增加，但加权失败率也从 {c["mu"]:.4%} 变为 {e["mu"]:.4%}。'
          f'相应二阶矩指标从 {c["moment"]:.5f} 升到 {e["moment"]:.5f}。四次实训的策略随时间分别变化，所以这里只能描述各自经历的轨迹，不能把这些差异当作固定策略下的因果效果。','',
          '## 哪些任务的权重分散','',
          '表中使用各任务自身的失败开局数作分母。即使每项任务内部都等权，任务间的均值不同也会使合计比例低于 100%。','',
          '|任务|'+'|'.join(TITLE)+'|','|---|---:|---:|---:|---:|']
    for j,t in enumerate(NAMES):
        out.append('|'+t+'|'+''.join(f'{v["tasks"][j]["fraction"]:.2%}|' for v in rows))
    out+=['','完整汇总还包含逐千轮统计。任务和时间分别分解，未将两者的贡献相加。每组只有一条训练曲线。'
          '以上公式针对失败指示量，成功局的策略梯度并未假设为零。要检验这一近似，还需要按成败分开计算梯度二阶矩。','',
          '[四组用量](FIXED_CROSS_RESULT_CN.md) · [计数与失败权重](rootFailure81.json) · [复算](root_failure.py) · [边界测试](test_root_failure.py) · [原始记账](renew_binary.py)']
    return '\n'.join(out)


if __name__=='__main__':
    folder=Path(sys.argv[1])
    d=run(folder)
    assert d==json.loads((folder/'rootFailure81.json').read_bytes())
    print(render(d))
