"""Describe the predeclared family without selecting coefficient, age or arm."""
import json,sys,math
from pathlib import Path
from whole_stats import ARMS,PAIRS,STAT
from whole_audit import PIN,CODE,POLICY,LAW,NETS,RISK,CENTER,FIT,summary

NAME=dict(duration='时长校正',head='学习打分',weighted='加权失败方差',control='不分裂')
WHAT=dict(control='不分裂',fixed='互减后固定标准化',updated='互减后重新标准化',original='原版')


def check(root):
    data=json.loads((root/'whole76formal.json').read_bytes())
    assert data['mode']=='formal' and data['source']==PIN and data['version']==CODE
    assert [data[s] for s in ('actor','law','nets','risk','center','fit')]==[POLICY,LAW,NETS,RISK,CENTER,FIT]
    assert data['repetitions']==128
    for k in NAME:
        raw=data['files'][k]
        assert [r['index'] for r in raw]==list(range(6000,6128))
        assert all([v['rank'] for v in r['workers']]==[0,1] for r in raw)
        assert summary(raw)==data['traffic'][k]
    v=data['study']
    assert (v['per_pair'],v['family'],v['seed'],v['replicates'])==(64,45,765813,10000)
    for k in ARMS:
        g=v['arms'][k]
        z=g['unstandardized']
        same=lambda a,b:math.isclose(a,b,abs_tol=1.e-12)
        assert same(z['raw_change'],z['first_change']+z['rest_covariance_change'])
        assert same(z['first']+z['rest']+z['twice_cross'],1.)
        assert len(g['pairs'])==5
        for a,b in PAIRS:
            q=g['pairs'][a+'_minus_'+b]
            y=q['metrics']
            assert same(y['variance']['value'],q['candidate']/q['control']-1)
            assert same(y['shift']['value'],q['norm2']/q['control'])
            assert same(y['error']['value'],y['variance']['value']+y['shift']['value'])
            for m in STAT:
                r=y[m]
                for lim,s in zip(r['joint'],[-1,1],strict=True):
                    assert same(lim,r['value']+s*v['multiplier']*r['se'])
        assert g['improved']==(g['pairs']['updated_minus_original']['metrics']['error']['joint'][1]<0)
    return data


def val(y):
    a,b=y['joint']
    return f"{y['value']:+.5%} [{a:+.5%}, {b:+.5%}]"


def table(arms,pairs):
    print('\n| 选源 | 改动减参照 | 方差变化 | 均值偏移平方 | 误差变化 |')
    print('|---|---|---:|---:|---:|')
    for m in ARMS:
        for a,b in pairs:
            r=arms[m]['pairs'][a+'_minus_'+b]['metrics']
            print('| '+NAME[m]+' | '+WHAT[a]+' − '+WHAT[b]+' | '+' | '.join(val(r[k]) for k in STAT)+' |')


def render(root):
    data=check(root)
    v=data['study']
    a=v['arms']
    positive=[NAME[k] for k in ARMS if a[k]['improved']]
    print('# 分裂首步互减优势对整批 PPO 策略梯度的影响\n')
    if positive:
        print('在各自采集的相同轨迹上，'+ '、'.join(positive)+'的互减版比原版有整批误差收益，达到[事先登记](WHOLE_DESIGN_CN.md)的标准。')
    else:
        print('三种选源都没有达到[事先登记](WHOLE_DESIGN_CN.md)的整批误差改善标准。区间包含零时，这批数据仍无法分辨改善与恶化。')
    print('\n冻结第 72,000 轮策略。每组单独收集 128 批，按相同的重置及动作随机数起点配对，保留双卡分层。每批预跑 352 步后，计两卡各 4,096 道的 32 步。每组共计入 33,554,432 个仿真步。这里只测更新前的 1,749,136 维策略梯度，没有训练新策略。')
    print('\n## 首要比较\n')
    print('本段每个新分裂的首步用 A−B/2、B−A/2 代替两路原优势，再对整张卡的优势重新标准化。价值目标和前缀回传保持原样。方差指协方差矩阵的迹，误差变化等于方差变化加上相对参照的均值偏移平方。三列都除以本行参照的方差，负值表示下降。方括号给出全部 45 项的同时 95% 区间。')
    table(a,PAIRS[:1])
    print('\n偏移平方按不同批次间的差向量内积平均估计。样本估计可为负。跨零不能证明没有均值偏移。')
    print('\n## 与不做中途分裂的差别\n')
    print('每一行都以不分裂组为参照。不同选源的模拟状态在预跑期间即可分开。首步互减在本组有效，也仍需抵消分裂本身的成本。')
    table(a,PAIRS[3:])
    print('\n## 标准化会影响哪些步\n')
    print('固定标准化沿用互减前的均值和标准差，只有首步系数受影响。重新标准化版还会改变其他步。不同参照下的偏移平方不能相加。')
    table(a,PAIRS[1:3])
    print('\n## 未标准化梯度的分解\n')
    print('这里用未标准化的优势和未缩放的路径权重，去掉熵项。F 是本段新分裂的首步贡献，R 是其余步，H 是交换两路优势后的首步贡献。分母统一为原来的 V(F+R)。前三列相加为 100%，后两列之和为最终变化。')
    print('\n| 选源 | V(F) | V(R) | 2C(F,R) | 首步自身变化 | 首步与其余步的交叉项变化 | 整批变化 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for m in ARMS:
        y=a[m]['unstandardized']
        print('| '+NAME[m]+' | '+' | '.join(f'{y[k]:+.5%}' for k in (
              'first','rest','twice_cross','first_change','rest_covariance_change','raw_change'))+' |')
    print('\n互减后 F 变为 F−H/2。首步自身方差增加量为 V(H)/4−C(F,H)，交叉项增加量为 −C(R,H)。因此单独观察首步省下的比例无法推出整批变化。')
    print('\n## 实际使用的副本步数\n')
    print('每个新副本的占用从复制当步开始，至首个终止步或本段末步为止。末次重置中尚未执行动作的开局不计。两路占用包括原道和副本，跨入本段一列只统计之前已分裂的两路。')
    print('\n| 选源 | 实际开局 | 新二分 | 副本步数 | 原道后缀步数 | 跨入本段 | 两路占用比例 | 首步固定标准化变动数 | 重算后其余步变动数 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for k in ('control',*ARMS):
        y=data['traffic'][k]
        print(f"| {NAME[k]} | {y['fresh']:,} | {y['forks']:,} | {y['children_steps']:,} | {y['source_steps']:,} | {y['carried']:,} | {y['active']/y['steps']:.3%} | {y['changed']:,} | {y['other_changed']:,} |")
    print('\n| 选源 | 分裂在段内的步号（从零起） | 分裂数 | 计入的副本步数 | 平均计入步数 |')
    print('|---|---:|---:|---:|---:|')
    for m in ARMS:
        for i,(n,src,dst) in enumerate(data['traffic'][m]['costs']):
            avg=f'{dst/n:.2f}' if n else '—'
            print(f'| {NAME[m]} | {8*i} | {n:,} | {dst:,} | {avg} |')
    print('\n从两个卡组各自的 64 个批次配对重抽，所有规则和比较共用 10,000 份抽样。每层估计同一版本的梯度方差和各版本间的偏移平方，先分别在两层等权平均，再取相对变化。方差项的重抽误差按经验分布方差居中，偏移项按经验均值平方居中。')
    print(f"\n同时区间把每项的重抽偏差除以各自的重抽标准误，每次取 45 项的最大绝对值。其 95% 分位数为 {v['multiplier']:.3f}。结论限于这一份冻结策略、已有归一化统计和当前动作采样。实际 PPO 还会重排小批次、裁剪梯度、反复更新并调整学习率，实际成功率需单独检验。")
    print('\n[汇总与证据摘要](whole76formal.json) · [整批梯度](whole_gradient.py) · [分层统计](whole_stats.py) · [采集复核](whole_audit.py) · [独立数值检验](test_whole_stats.py)')


if __name__=='__main__':
    render(Path(sys.argv[1]))
