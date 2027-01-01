"""Rebuild the proxy-cost comparison without access to the training machine."""
from pathlib import Path
from hashlib import sha256
import sys,json
import numpy as np


def main(root):
    f=root/'devcapPools97.json'
    assert sha256(f.read_bytes()).hexdigest()=='5bb4ed6d00daa5a59c47e8c14e3640e7b60fe384698f5e18084c84236f488187'
    d=json.loads(f.read_bytes())
    for k,n in [('solver','devcap_cap.py'),('check','devcap_audit.py'),('program','devcap_pools.py'),
                ('selector','pick_select.py'),('gram','pickGram116formal.json')]:
        assert d[k]==sha256((root/n).read_bytes()).hexdigest()
    assert [(r['index'],r['rank']) for r in d['rows']]==[(i,j) for i in range(1161000,1161096) for j in range(2)]
    def take(k,n):
        return np.array([r['values'][k][n] for r in d['rows']])
    cost=lambda k:take(k,'cost')
    shrink=lambda k:100*(1-cost(k).mean())
    for k,v in zip('RLHW',(.25,.375,.50,1.)):
        assert np.max(take(k,'share'))<=v+1.e-10
        assert max(abs(take(k,'gap')))<1.e-10
        assert (cost(k)<=take(k,'blend')+1.e-10).all()
    for a,b in zip('RLH','LHW'):
        assert (cost(a)>=cost(b)-1.e-10).all()
    print('# 限制高优势离差片段的入选份额，还能保留多少选样收益')
    print()
    print(f"每卡从 16,384 段选出 4,096 段。让入选片段预计带走全池离差平方的一半，选样代价比随机低 {shrink('H'):.2f}%。"
          f"入选后重新标准化，原优势前的平均倍率从 {take('W','gain').mean():.3f} 回升到 {take('H','gain').mean():.3f}。"
          '这是抽样前的代价和入选数据统计。梯度方差与实训成功率需要分别验证。')
    print()
    print('## 同一批数据比较四种取法')
    print()
    print('复用 8.4 万轮策略的 96 个双卡候选池，每段连续 32 步，192 份卡池等权。离差是某一步的优势减去本卡全池均值。'
          '每种取法用相同的候选顺序和随机偏移，每次精确选四分之一。失败帧只参与事后统计。')
    print()
    print('| 取法 | 预计离差平方占比 | 预计保留失败帧 | 实际保留失败帧 | 选样代价降幅 | 简单混合降幅 | 标准化倍率 | 平移量 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for k,label in [('R','随机'),('L','上限 37.5%'),('H','上限 50%'),('W','原按优势选')]:
        pct=[f'{100*take(k,n).mean():.2f}%' for n in ('share','keep','actual')]
        print('| '+' | '.join([label,*pct,f'{shrink(k):.2f}%',f"{100*(1-take(k,'blend').mean()):.2f}%",
                               f"{take(k,'gain').mean():.4f}",f"{take(k,'shift').mean():+.4f}"])+' |')
    print()
    print('简单混合指按同样的离差平方上限，在随机和原优先概率之间做线性插值。倍率等于全池样本标准差除以入选样本标准差，两者都加原程序的 10⁻⁸。'
          '平移量等于全池均值减入选均值，再除以加过小量的入选标准差。两项均在入选后逐池实算。')
    print()
    print('## 怎样求入选概率')
    print()
    print('对片段 i，记 eᵢ 为 32 步优势离差的平方和，bᵢ 为段内原权重均值乘 √eᵢ。'
          '用 xᵢ 表示 bᵢ² 除以所有片段 b² 的平均值，fᵢ 表示 eᵢ 除以所有片段 e 的平均值。')
    print()
    print('选样代价为平均 xᵢ/πᵢ 再除以 4，随机取样时为 1。要求入选概率 π 的平均值为 1/4，平均 πᵢfᵢ 不超过 h。'
          '上限取 1，下限取 1/8 和段内最大原权重除以 11.16 中较大者。两个 h 分别为 3/8 和 1/2。')
    print()
    print('固定乘子 a 和 b≥0 后，逐段最小化 xᵢ/πᵢ + (a+b fᵢ)πᵢ。系数为正时取 √[xᵢ/(a+b fᵢ)] 再截到上下限，非正时取上限。'
          '先解使概率和正确的 a，再调 b。增加 b 会使最优解的离差平方占比不升，将两次最优性不等式相加即可验证。若原优先取法已符合上限就沿用。')
    print()
    print('搜索 b 的上端可取 4/(h−1/4)。因为全体概率 1/4 可行，带惩罚目标不高于 4+b/4，而未加惩罚的代价非负，所以平均 πᵢfᵢ 不超过 1/4+4/b。'
          '逐段最小值的平均减 a/4 和 bh，再除以 4，是原问题的下界。程序从最终概率独立反求乘子，192 份卡池两档解与下界差的绝对值都小于 10⁻¹⁰。')
    print()
    print('限制的是抽签前的期望。单次名单可以超出，未根据结果重抽。入选片段按 1/(4πᵢ) 校正原权重，固定逐行贡献时可恢复原均值。'
          '入选后仍会重算优势标准化、截断和优化器状态，不能由此断言整轮更新无偏。')
    print()
    print('[求解](devcap_cap.py) · [独立校验](devcap_audit.py) · [逐池数据](devcapPools97.json) · [复算](devcap_pools.py) · [测试](test_devcap.py)')


if __name__=='__main__':
    main(Path(sys.argv[1]))
