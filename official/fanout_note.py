"""Reproduce the stratified calibration and held-out rules from paired block summaries."""
from pathlib import Path
from hashlib import sha256
import sys,json
import numpy as np
from fanout_bound import analyze,relaxation,point


def verify(folder):
    a=folder/'fanout76.json'
    q=json.loads(a.read_bytes())
    r=json.loads((folder/'fanoutGroup76.json').read_bytes())
    assert r['parent']==sha256(a.read_bytes()).hexdigest()
    for name,pin in q['sources'].items():
        assert sha256((folder/(name+'76formal.json')).read_bytes()).hexdigest()==pin
    parts={int(k):[np.asarray(g) for g in v] for k,v in q['blocks'].items()}
    assert sum(len(b) for a in parts.values() for b in a)==640
    out=analyze(parts)
    def match(a,b):
        if isinstance(a,dict):
            assert set(a)==set(b)
            for k in a:
                match(a[k],b[k])
        elif isinstance(a,list):
            assert len(a)==len(b)
            for x,y in zip(a,b,strict=True):
                match(x,y)
        elif a is None or isinstance(a,(str,bool)):
            assert a==b
        else:
            np.testing.assert_allclose(a,b,rtol=1.e-8,atol=1.e-11)
    for k in ('family','critical','seed','reps','contrasts'):
        match(out[k],q[k])
    for k,m in out['ages'].items():
        z=q['ages'][k]
        match(m,{u:z[u] for u in m})
        assert z['labels']==48*sum(m['batches']) and z['openings']==7680*sum(m['batches'])
        b=r['bands'][k]
        n,d,u=np.asarray(b['bins']).T
        np.testing.assert_allclose(n.sum(),z['alive'])
        y=relaxation(m['cost'],m['variance'],d,u,n)
        match(y,{i:b[i] for i in y})
        p=z['predicted']
        np.testing.assert_allclose([p['cost'],p['variable']],[b['cost'],b['variable']])
        if p['feasible']:
            assert p['best']['net']>=b['best']['net']-1.e-9
            np.testing.assert_allclose(p['best']['net'],1.-(1.+p['best']['cost'])*(1.-p['best']['saved']))
    return q,r['bands']


def percent(x):
    return f'{100.*x:+.2f}%'


def bound(a):
    return f"{100*a['best']['net']:.2f}%" if a['feasible'] else '无效'


def ci(a,kind='joint'):
    if a[kind] is None:
        return '同一配置'
    x,y=a[kind]
    return f"{percent(a['net'])} [{percent(x)}, {percent(y)}]"


def render(q,bands):
    ages=q['ages']
    a=ages['32']
    f=a['predicted']
    assert [int(x) for x in ages]==[8,16,24,32,64,96,128]
    assert q['family']==21 and sum(v['joint'] is not None for v in q['contrasts'].values())==16
    print('# 放开分裂路数，现有打分能带来多大收益？')
    print()
    print('**没有证据支持直接把二分普遍改成四分。** 第 32 步，按旧打分器的预测给每个状态自由分配路数，模型内的乐观降幅为 '
          +bound(f)+'。把预测分成五档后为 '+bound(bands['32'])+'。用不看分数抽出的双路样本重新估计各档收益和时长后，'
          '同样五档的乐观降幅为 '+bound(a['grouped'])+'。后一个数是按有噪声的样本均值拟合的连续解，不能当成实训上限。')
    print()
    print('分开拟合和评价后，第 32 步允许最多四路相对最多两路，在留出批上的额外净降幅为 '
          +ci(q['contrasts']['32_gain'])+'。区间含零。第 8 步估计最不稳定，连条件方差总量也超过参考总方差，不能据此承诺两位数收益。')
    print()
    print('## 理想分配的空间')
    print()
    print('正数表示同仿真步数的独立开局策略梯度方差下降。每行只在该时点分一次。每次用两张卡，'
          '共 640 个双卡批次、4,915,200 个候选开局、30,720 对随机双路观测。'
          '“条件占比”是所有活跃首局条件方差折到全部开局后占参照方差的比例。超过 100% 时没有合法的连续界。'
          '中间一列五档预测是补充核对，用来分开分档和重新估计的影响。')
    print()
    print('| 步 | 随机对 | 预测条件占比 | 随机估计占比 | 逐状态预测界 | 五档预测界 | 五档校准界 | 所有活跃局二分，逐项 95% 区间 |')
    print('|---:|---:|---:|---:|---:|---:|---:|---:|')
    for k,z in ages.items():
        p,g=z['predicted'],z['grouped']
        print(f"| {k} | {z['labels']:,} | {p['variable']:.2%} | {g['variable']:.2%} | "
              f"{bound(p)} | {bound(bands[k])} | {bound(g)} | {ci(z['all_two'],'single')} |")
    print()
    print(f"第 32 步逐状态预测解平均每个开局另加 {f['extra']:.2f} 份，预计多用 {f['best']['cost']:.2%} 的仿真步数。"
          f"不计成本时模型认为能省 {f['best']['saved']:.2%}。其条件方差占比为 {f['variable']:.2%}，"
          f"随机估计为 {a['grouped']['variable']:.2%}。前者预测的是后缀，此处恰在 32 步段首。"
          "第 8、16、24 步还涉及外推与共同前缀，不能照搬这里的解释。")
    print()
    print('## 留出批上的整数路数')
    print()
    print('按每步预计方差节省量从高到低，五档分别占 1%、4%、15%、30%、50%。路数含原道。各采集组较早一半批次'
          '决定路数，其余批次只做评价。下表区间为全部 21 个对比中 16 个非恒定差值的同时 95% 区间。'
          '五个恒定差值来自相同的分配或全部不分。最后一列直接按同次重抽相减。')
    print()
    print('| 步 | 至多两路 | 至多四路 | 两路方案净降幅 | 四路方案净降幅 | 四路减两路 |')
    print('|---:|---|---|---:|---:|---:|')
    for k,z in ages.items():
        plans=['/'.join(map(str,z[j]['lanes'])) for j in ('two','four')]
        values=[ci(q['contrasts'][k+'_'+m]) for m in ('two','four','gain')]
        print('| '+' | '.join([k,*plans,*values])+' |')
    print()
    print('## 适用范围')
    print()
    print('按每卡实际存活数除以 24 扩回随机双路样本。独立参照道估计成本和梯度方差。第 32 步合并三次采集，'
          '分层重抽时保留各采集、各年龄和前后半段。时点、样本量和估计的分母都会影响精度。'
          '旧模型的初态风险特征、打分器与归一化固定，五个测试库没有参加计算。')
    print()
    print('每个状态只测了两路。三、四路依赖条件独立且同分布的外推。上限允许分数路数，也不要求有足够的自然重置道。'
          '五档校准只约束每档统一路数的近似模型。对同档中的不同状态进一步区分可能改变结果。'
          '这里没有扣除打分时间，也没有实测 PPO 的多次优化。')
    print()
    print('[推导和方案](FORK_FRONTIER_CN.md) · [随机测量和重抽结果](fanout76.json) · [五档预测](fanoutGroup76.json) · '
          '[连续与整数解](fanout_bound.py) · [读取来源](fanout_measure.py)')


if __name__=='__main__':
    render(*verify(Path(sys.argv[1])))
