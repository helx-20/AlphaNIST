"""Recompute held-out contrasts entirely from the saved batch sums."""
import sys
from pathlib import Path
from hashlib import sha256
import json
import numpy as np

from single_fit import weights,block_sample,comparisons
from single_data import MODES
from single_check import analyze
from single_post import calc
from path_retreat_check import family,METHODS
from action_probe_note import CN,fmt,show


def take(root,file,src):
    data=json.loads((root/file).read_bytes())
    assert data['source']==sha256((root/src).read_bytes()).hexdigest()
    return data


def load(root):
    a,b,c=[take(root,name,'probeSamples85.json') for name in
           ('singleScore85.json','pathWindow86.json','pathRetreatWindow86.json')]
    for v in (a,b,c):
        assert tuple(v['modes'])==MODES and v['actor']==a['actor'] and v['table']==a['table']
    h=a['head']
    g=a['geometry']
    result=analyze(h['selection'],np.asarray(h['projection']),np.asarray(g['bins']),np.asarray(h['bins']))
    assert result['head']==h and result['geometry']==g
    raw=[np.asarray(y['bins']) for y in (g,b,c)]
    assert family(raw[2],8645)==c['retreat']
    for i in (1,2):
        assert np.array_equal(raw[i].sum(2),raw[0].sum(2))
    from single_fit import difference
    from single_check import labels
    rng=np.random.default_rng(8644)
    draws=np.stack([difference(block_sample(weights(rng),v)) for v in raw[1]],1)
    expected=comparisons(labels(MODES),difference(raw[1].sum(1)),draws)
    assert all(b[k]==v for k,v in expected.items())
    x=np.stack(raw,axis=2)
    guard=family(x,8646)
    assert guard==c['joint']
    assert guard['n']==46 and all(t['interval'][0]<=0<=t['interval'][1]
        for d in (guard,h) for t in d['comparisons'].values() if t and t['interval'] is not None)
    return h,x,guard,(g,b,c['retreat'])


def display(v,m):
    if v is None: return '分母不足'
    return show(v,m)


def render(root):
    h,x,guard,sep=load(root)
    sizes=h['selection']['fit']
    meta=h['selection']
    fit=meta['all'][meta['selected']]
    print('# 分裂头的学习目标与单条轨迹的几何规则')
    print()
    print(f"""同一条轨迹不能告诉我们换动作后一定会怎样。这里分两项检查。分裂头学的是首步动作对成功概率的可预测影响。几何规则只用本局的位姿序列。打分不需要追加仿真，检验使用同一批已经在做的[动作干预](ACTION_PROBE_RESULT_CN.md)。

**这批数据还不支持用这些分数筛除低分轨迹。** 四种选源下的线性首动作预测都没有给出正的方差下界。三种几何规则合计 48 项，其中 46 项能给区间，全部含零。整局回退可以区分从同一初态出发的不同过程，但干预前五帧的回退还不能定位哪一步最能改变结果。全程共用动作噪声也有结局差异，限制了检验的分辨能力。

## 第一项，首步的可预测效果

[单路拟合方案](SINGLE_PATH_CN.md)只用原道实际执行前抽到的首步标准高斯噪声及最终成败。第一份 {sizes[0]:,} 条用于拟合，第二份 {sizes[1]:,} 条选择特征和岭系数。选中{'扩展' if fit['rich'] else '基础'}特征，系数 {fit['ridge']:g}，再合并重拟合。其他路的结局不送入拟合，后两份按双卡批整体留出。

动作前用首步效应向量的平方长度打分。给定已经抽到的动作，乘以标准噪声得到有符号预测 h。表中 Δh 是两路线性增量之差，ΔY 为最终成败差。理想条件下 E[Δh·ΔY−(Δh)²/2] 是可解释方差的下界。大于零才是预测确实有用的证据，负值也可能来自拟合不准。首步效应统计合并非零干预宽度。下表除对数外均乘 1,000。

| 选源 | 配对数 | 方向项 E[Δh·ΔY] | 幅度代价 E[(Δh)²]/2 | 差值和同时区间 |
|---|---:|---:|---:|---:|""")
    for m,(n,g,q,f) in zip(MODES,np.asarray(h['projection']).sum(1),strict=True):
        print(f"| {CN[m]} | {fmt(n)} | {1000*g/n:.4f} | {1000*q/n:.4f} | {display(h['comparisons'][m+'_bound'],1000)} |")
    print()
    print(f"""分档只用动作前的信息，随机来源的分界取拟合期各自第 80 百分位，p(1−p) 为 {meta['cut'][0]:.6g}，效应向量平方长度为 {meta['cut'][1]:.6g}，严格大于时为高档。下表是高档减低档的差，各档先扣除同档零步结果。

| 动作前评分 | 换几步 | 高档 / 低档 | 翻转率差，百分点 | 解释方差差 × 1,000 |
|---|---:|---:|---:|---:|""")
    for j,(key,cn) in enumerate([('risk','p(1−p)'),('learned','首步效应')]):
        for k,d in enumerate((1,8),1):
            lo,hi=np.asarray(h['bins']).sum(0)[j,:,k,0]
            a,b=(h['comparisons'][f'{key}_{d}_{t}'] for t in ('flip','variance'))
            print(f"| {cn} | {d} | {fmt(hi)} / {fmt(lo)} | {display(a,100)} | {display(b,1000)} |")
    print(f"""
两张表合用 {h['requested']} 项同时 95% 区间，种子 8542，临界倍数 {h['critical']:.5f}。留出区间不含重新拟合的变化。预测的奖励只是最终干净成功，不奖励更快完成。

## 第二项，完全不看分数的几何规则

[整局记录](PATH_RESULT_CN.md)与下表的区别是，这里只读干预前的五帧。整局已经开始多久、起点是否高于入口、这之前是否曾失误，都不会由这五帧自动补齐。标记发生在动作前，不以动作后的结局反选。第一项规则只用临界对准和失去对准或抬高，未使用失败补记。第三项用到装配底部的距离回退 2.5 毫米且持续两帧。

下表同样先扣除零步，再按标记减未标记。三种规则共同重抽，同批三路不拆开。种子 8646，原计划 48 项，其中可计算 {guard['n']} 项，最大绝对标准化偏差 95% 分位为 {guard['critical']:.5f}。若某个组在原样本或任一次重抽中没有分母就不报区间，若结果没有可识别波动也不宣称有差。各规则独立计算的 16 项另保留在汇总文件，临界倍数依次为 {', '.join(format(r['critical'],'.5f') for r in sep)}。

| 选源 | 规则 | 换几步 | 标记 / 未标记 | 翻转率差，百分点 | 解释方差差 × 1,000 |
|---|---|---:|---:|---:|---:|""")
    for m in ('random','middle','risk','learned'):
        i=MODES.index(m)
        for j,(method,label) in enumerate(zip(METHODS,('临界对准等','偏着接近','距离回退'),strict=True)):
            for k,d in enumerate((1,8),1):
                n,y=x[i,:,j,:,k,0].sum(0)
                a,b=(guard['comparisons'][f'{m}_{method}_{d}_{v}'] for v in ('flip','variance'))
                print(f"| {CN[m]} | {label} | {d} | {fmt(y)} / {fmt(n)} | {display(a,100)} | {display(b,1000)} |")
    print()
    print('翻转高说明这些动作更容易左右这一次的结果。只有同一状态下换动作还能稳定改变后续成功概率，才更有理由将其用作分裂目标。窗口筛选、成败归因及实际训练是三项不同的检查。')
    print()
    print('[原道拟合](single_fit.py) · [留出批](singleScore85.json) · [偏着接近](pathWindow86.json) · [回退与三规则联合](pathRetreatWindow86.json)')


def post(root):
    z=take(root,'singlePost85.json','bootSamples85.json')
    samples=np.array(z['samples'])
    result=comparisons(('all','clean','failed','open'),calc(samples.sum(0)),
                       calc(block_sample(weights(np.random.default_rng(8543)),samples)))
    assert all(z[k]==v for k,v in result.items())
    print('# 单条轨迹中风险变化与同噪声翻转')
    print()
    print(f"""这一项校验网络打分，和[场景内的纯几何规则](PATH_RESULT_CN.md)分开。使用预先安排的段末校验中正好还有八步的样本。只看原道 A 的起点风险分与八步后风险分的绝对变化。若已结束就用实际是否失败。前 48 个双卡批的 {z['n_first']:,} 个时刻定分界，严格超过 {z['cut']:.6f} 时为高档。后 48 批用于检验。

| 口径 | 高档翻转 / 时刻数 | 低档翻转 / 时刻数 | 高减低，百分点，同时 95% 区间 |
|---|---:|---:|---:|""")
    for k,t,r in zip(('all','clean','failed','open'),('全部','A 最终成功','A 最终失败','A 在第八步仍未结束'),samples.sum(0),strict=True):
        (n,l),(m,h)=r
        print(f"| {t} | {h:,} / {m:,} | {l:,} / {n:,} | {display(z['comparisons'][k],100)} |")
    print(f"""
合起来看，高档翻转率高于低档，但限制在成功轨迹或第八步仍未结束的轨迹时均未分清。在失败轨迹内，高档翻转率反而低。不能用这条线统一筛掉风险分变化不大的样本。

整批重抽 10,000 次，种子 8543，四项同时临界倍数 {z['critical']:.5f}。只覆盖风险居中排序入选时刻。分档已经包含动作后的信息，不能把该表解释成成功概率方差、因果贡献或训练收益。

[分数计算](single_post.py) · [留出批](singlePost85.json)""")


if __name__=='__main__':
    assert len(sys.argv)==3 and sys.argv[2] in ('probe','boot')
    (render if sys.argv[2]=='probe' else post)(Path(sys.argv[1]))
