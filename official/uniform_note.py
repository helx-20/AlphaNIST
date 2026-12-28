"""Render the uniform-start comparisons and their paired reference checks."""
from pathlib import Path
import json,sys
from uniform_cost import read,inputs,ARMS,CONTROL,SEEDS
import numpy as np

NAMES=('不分裂','按动作选','按风险选','按净节省选')


def interval(m):
    return f"{m['value']*100:+.3f}% [{m['lower']*100:+.3f}, {m['upper']*100:+.3f}]"


def render(root):
    stamp,h=read(root/'uniformReview94.json')
    x,u,sig,moved,limits=inputs(root,'formal')
    y,cv=read(root/'hermite95formal.json')
    assert stamp['version']==1 and (stamp['reference'],stamp['move'],stamp['hermite'])==(sig,moved,cv)
    assert y['reference']==sig and stamp['limits']==limits
    print('# 合计开局抽样、分裂和逐步校正的代价')
    print()
    print('共同参照为全库均匀抽槽、不分裂、不加校正。各组都估同一个五任务等权目标。表中为同样仿真步数下梯度方差迹相对共同参照的变化，负数表示节省。方括号内为各表内同时 95% 区间，单位为 %。')
    print()
    print('## 与均匀开局的差距')
    print()
    raw=stamp['full']['scales']['raw']
    test=stamp['test']['scales']['raw']
    print('只改变开局分布时，原风险表相对均匀开局的原始梯度变化为 '+interval(raw['none'])+'。')
    for rows,names,desc in [(raw,ARMS[1:],'只加分裂的三种设置'),(test,CONTROL,'加入逐步校正的四种设置')]:
        passing=[NAMES[(ARMS+CONTROL).index(k)%4] for k in names if rows[k]['upper']<0.]
        print(desc+'中，'+('可确认总方差低于均匀开局的有'+ '、'.join(passing)+'。' if passing else '尚无一项可确认总方差低于均匀开局。'))
    for axis,label in [('raw','原始梯度'),('adam','固定 Adam 分母')]:
        halves=[]
        for k,s in zip(('full','test'),('全部','留出')):
            for n,v in stamp[k]['scales'][axis].items():
                if v['upper']<-.5:
                    halves.append(s+'批次的'+('校正加' if n in CONTROL else '')+NAMES[(ARMS+CONTROL).index(n)%4])
        print(label+'下，'+('支持方差至少减半的有'+'、'.join(halves)+'。' if halves else '没有确认总方差减半。'))
    for idx,key in enumerate(('full','test')):
        r=stamp[key]
        order=ARMS if idx==0 else ARMS+CONTROL
        assert r['family']==2*len(order) and r['reps']==10000 and r['seed']==SEEDS[idx]
        d=r['diagnostics']
        n=int(x[96*idx:,0].sum())
        assert d['n']==n
        uni=u[96*idx:].sum(0)
        np.testing.assert_allclose(d['uniform'],uni[:3]/n,rtol=1.e-12)
        np.testing.assert_allclose(d['J_uniform'],uni[0]*uni[1:3]/n**2,rtol=1.e-12)
        print()
        print(('## 全部 288 个双卡批' if idx==0 else '## 校正模型锁定后留出的 192 个双卡批'))
        print()
        print('| 现行风险抽样上的处理 | 原始梯度 | 固定 Adam 分母 |')
        print('|---|---:|---:|')
        for j,name in enumerate(order):
            title=('加校正，' if j>=4 else '')+NAMES[j%4]
            print('| '+title+' | '+interval(r['scales']['raw'][name])+' | '+interval(r['scales']['adam'][name])+' |')
        print()
        print(f"参照开局 {n:,} 局。均匀表与原表的抽样概率比 u 均值 {d['mean']:.5f}，按 u 计算的有效样本比例 {d['ess_fraction']*100:.2f}%。换算后均匀开局平均 {d['uniform'][0]:.3f} 步。{r['family']} 项同时临界倍数 {r['critical']:.5f}。")
    print()
    print('## 适用范围')
    print()
    print('分裂组的节省量与参照组的波动分别估计，单批相减可能为负。保留每一批，先合计各项，再对全样本和每一次重抽检查净值为正，并与相应的均匀开局估计比较。')
    print()
    print(f"参照局的 u 范围为 [{limits[0]:.6f}, {limits[1]:.6f}]。在原始记录里，步数乘 u，已含重要性权重平方的二阶项除以 u。两项分别除以总开局数后相乘。两张表中重叠的 192 批只采集过一次。")
    print()
    print('这是冻结第 72,000 轮策略的估计。独立开局近似未计多次优化、跨开局协方差或训练后分布变化。均匀开局是从同一批参照局换算，不能据此推断均匀开局下怎样分裂，也不能把方差节省直接解释成测试成功率提升。')
    print()
    print('[补充设计](UNIFORM_COST_CN.md) · [同表分裂](FOCUS_VARIANCE_RESULT_CN.md) · [逐步校正](HERMITE_RESULT_CN.md) · [换算记录](uniform94formal.json) · [两组区间](uniformReview94.json)')


if __name__=='__main__':
    render(Path(sys.argv[1]))
