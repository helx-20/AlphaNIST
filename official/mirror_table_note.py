"""Rebuild all 48 simultaneous intervals before rendering the mirror/reset law comparison."""
from pathlib import Path
import sys,json
from hashlib import sha256
import numpy as np
from mirror_table_joint import NAMES,read,STAGES
from mirror_table_stats import TABLES,PAIRS,WITHIN,AXES,CROSS
LABEL=dict(risk='原风险',ten='十档',slot='逐槽')
TITLES={'N-U':'不分裂相对均匀','I-U':'独立相对均匀','M-U':'反向相对均匀',
        'I-N':'独立减不分裂','M-N':'反向减不分裂','M-I':'反向减独立'}


def verify(folder):
    keys=[]
    for stage in STAGES:
        for name in (*NAMES,'forkTotal'):
            keys.append(sha256((folder/f'{name}76{stage}.json').read_bytes()).hexdigest())
        out=json.loads((folder/f'mirrorTables76{stage}.json').read_bytes())
        assert read(folder,stage,keys)==out
    return out


def show(r):
    x=r['value']
    lo,hi=r['joint']
    return f'{100*x:+.3f} [{100*lo:+.3f}, {100*hi:+.3f}]'


def grade(x):
    if x['combined']:
        return '反向有额外收益，组合也优于均匀不分裂'
    if x['additional']:
        return '反向有额外收益，组合对均匀不分裂未达判据'
    return '反向的额外收益未达判据'


def render(x):
    s=x['metrics']
    assert s['family']==s['defined']==48 and x['initial']==1752
    yield '# 换开局分布后，分裂时用相反的动作噪声是否还有帮助'
    yield ''
    yield '冻结 72,000 轮策略。同一批开局分别核算不分裂、独立噪声二分、反向噪声二分。下表按[登记方案](MIRROR_TABLES_CN.md)逐表判断。负数表示在相同仿真步数下估计的梯度方差更小。'
    yield ''
    yield '| 开局分布 | 反向比独立多出的变化 | 反向比均匀不分裂的总变化 | 判断 |'
    yield '|---|---:|---:|---|'
    for k in TABLES:
        m=s['values'][k+':M-I']['raw']
        z=s['values'][k+':M-U']['raw']
        yield f"| {LABEL[k]} | {show(m)} | {show(z)} | {grade(s['gate'][k])} |"
    yield ''
    yield '前两列为原始策略梯度。每行两项都除以该行同批换算的均匀不分裂代价，单位为百分比。判断同时参考下文的固定 Adam 分母结果。各表的成本、名额竞争和每步权重一起变化，不能将不同分母下的降幅相加。'
    yield ''
    yield '## 同一张表内'
    yield ''
    yield '每个被选中的状态都实测三路。A、B 在两路都存活时用相同标准噪声的相反数，C 独立。反向用 AB，独立用 AC 和 BC 两对的平均。每对额外成本取两路剩余长度的均值。按两套独立中心计算梯度差的交叉内积，乘开局权重平方再除以四，得到节省量。先合并步数与节省量，再算二分后的代价。'
    yield ''
    yield '| 开局分布 | 比较 | 原始梯度（%） | 固定 Adam 分母（%） | 有利 |'
    yield '|---|---|---:|---:|:---:|'
    def row(name,txt,k):
        r=s['values'][k]
        mark='是' if s['checks'][k] else '未达到'
        return f"| {name} | {txt} | {show(r['raw'])} | {show(r['adam'])} | {mark} |"
    for k in TABLES:
        for arm in WITHIN:
            yield row(LABEL[k],TITLES[arm],k+':'+arm)
    yield ''
    yield '## 换表后差值的变化'
    yield ''
    yield '两张表各用自己的均匀参照，再以左表减右表。总变化衡量整个方案，额外变化衡量反向比独立多省了多少。后者为负表示反向的好处在左表更大。'
    yield ''
    yield '| 开局表比较 | 变化 | 原始梯度（%） | 固定 Adam 分母（%） | 有利 |'
    yield '|---|---|---:|---:|:---:|'
    for left,right in PAIRS:
        for arm in CROSS:
            yield row(LABEL[left]+'减'+LABEL[right],TITLES[arm],left+'-'+right+':'+arm)
    yield ''
    yield '## 以每张表自身不分裂为基准'
    yield ''
    yield '这里单独换分母，仅列描述值。用同一张开局表的两种分裂代价减去该表不分裂代价，再除以该表不分裂代价。'
    yield ''
    yield '| 开局分布 | 梯度 | 独立 | 反向 | 反向减独立 |'
    yield '|---|---|---:|---:|---:|'
    for k in TABLES:
        r=np.array(s['details'][k]['within'])
        for j,desc in enumerate(('原始','固定 Adam 分母')):
            a,b=r[1:,j]*100
            yield f'| {LABEL[k]} | {desc} | {a:+.3f}% | {b:+.3f}% | {b-a:+.3f} 个百分点 |'
    yield ''
    yield '## 成本、覆盖与不确定性'
    yield ''
    yield '| 开局分布 | 参照局 | 均匀换算有效局数 | 候选新开局 | 实际分裂 | 每局原步数 | 独立多用步数/开局 | 反向多用步数/开局 |'
    yield '|---|---:|---:|---:|---:|---:|---:|---:|'
    for k in TABLES:
        t=s['details'][k]
        b=x['receipts'][k]
        yield (f"| {LABEL[k]} | {t['reference']:,} | {t['ess']:,.0f} | {t['candidate']:,} | {b['union']:,} | "
               f"{t['duration']:.3f} | {t['independent'][0]:.4f} | {t['opposite'][0]:.4f} |")
    yield ''
    yield '候选均从混合库按当时的开局概率抽取。352–415 步每 8 步检查一次，每卡最多 32 份，最多借一半重置道。入选时局龄为 8–128 步。每局最多一次二分。原步数取自独立参照局，额外步数除以所有候选新开局。有效局数只针对均匀换算的开局权重。'
    yield ''
    yield (f"每表 288 个双卡批，三段各 96 批。共 1,728 个正式单卡记录，另有 24 个短测记录，初始随机状态互不重复。"
           f"三表分别在段内按双卡批有放回重抽 {s['draws']:,} 次，批内的三路同抽。48 项共用 95% 同时区间，临界倍数 {s['critical']:.5f}。")
    yield ''
    yield '原始梯度区间上端严格小于零且固定 Adam 分母区间下端不高于零时，标为有利。反向需同时优于独立和同表不分裂，组合还需优于均匀不分裂。均匀换算假定给定初态的条件分布不随开局概率变化。这里没有测量跨局协方差、真实优化器多步更新、借道对后续开局的影响或训练成功率。'
    yield ''
    yield '[复算汇总](mirrorTables76formal.json) · [原表](mirror76formal.json) · [原表均匀换算](forkTotal76formal.json) · [十档](mirrorten76formal.json) · [逐槽](mirrorslot76formal.json)'


if __name__=='__main__':
    print('\n'.join(render(verify(Path(sys.argv[1])))))
