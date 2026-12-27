"""Generate the public comparison from frozen choices and per-card receipts."""
from pathlib import Path
import json,sys
from sensitivity_read import digest
from sensitivity_select import CHOICE,slopes
from sensitivity_stats import KEYS,PARTS,read,joint,decision,batch_index,checking

LABELS=('全局，交叉拟合状态预测','全局，冻结风险预测','全库均匀加权，交叉拟合',
        '第 0–7 步','第 8–135 步','第 136 步起','按动作排序，入选后至多八步',
        '动作减风险，同上','动作减随机，同上','动作减风险，每千实际余步',
        '直接比较八步合计预测','直接比较，动作减风险')
HOW={'outcome':'最终成败','one':'一步后预测','eight':'八步后预测'}
NAMES={'action':'动作敏感度','risk':'原风险','random':'随机'}
WHO={'hold':'八卡机留出','check':'原机复核'}


def head(name):
    return next(label+f'，{name[len(tag):]} 维' for tag,label in HOW.items() if name.startswith(tag))


def checked(w):
    doc=json.loads((w/CHOICE).read_bytes())
    result=json.loads((w/'sensitivityResult88.json').read_bytes())
    assert digest(w/CHOICE)==result['seal']
    assert result['choice']==doc['choice']==slopes(doc['validation'])
    assert result['analysis']==digest(w/'sensitivity_stats.py')
    assert digest(w/'sensitivityScale88.json')==doc['scale']
    ix={};stamp={}
    for key in ('first','second','select',*PARTS):
        ix[key],stamp[key]=batch_index(w,key)
        if key not in PARTS:
            assert stamp[key]==doc['indices'][key]
    checking(ix,stamp)
    assert stamp==result['index']
    mats={}
    for key in PARTS:
        mats[key],info,sha=read(w,key,ix[key],stamp[key],result['seal'],doc)
        assert info==result['detail'][key] and sha==result['files'][key]
    check=joint(mats)
    assert check==result['joint'] and decision(check)==result['decision']
    return result,doc,ix


def show(rec,scale=1.,digits=3):
    val=lambda x:f'{x*scale:+.{digits}f}'
    ci='不可估' if rec['lo'] is None else f"[{val(rec['lo'])}, {val(rec['hi'])}]"
    return f"{val(rec['estimate'])} {ci}"


def report(w):
    result,doc,ix=checked(w)
    chosen=result['choice']
    d=result['decision']
    j=result['joint']
    n=sum(a['n'] for a in ix.values())
    steps=sum(a['rows'] for a in ix.values())
    signal='两份留出都检出了动作信息' if d['replicated'] else '动作信息未达到双机复现条件'
    advance='选源达到实训条件' if d['advance'] else '选源未达到实训条件'
    print('# 单条轨迹里，实际动作能否帮助预测最终成败？')
    print(f"\n**{signal}。{advance}。** 固定第 72,000 轮的同一策略，抽取 {n:,} 个开局、记录 {steps:,} 个有效步。每局只走一次，计入安全失败、纯超时和干净成功。")
    print('\n动作信息指知道本步实际抽到的动作后，对最终成败预测误差的改善。状态本身有多危险，和动作能影响多少结果，是两个不同问题。两份留出各 524,288 局，开局均来自同一训练分布。没有用五库测试结果选模型。')
    print('\n## 预先指定的两项判断')
    print('\n1. 两机全局第一项下界都大于零，才说可检出。该比例用全部有效步的误差改善之和除以整局成败的方差总量。它是当前模型能捕捉到的部分，不能解读为翻转率或成功率提升。')
    print('2. 两机都要满足三个条件才进入分裂实训。按动作排序本身的八步收益为正，每对和每千余步两种口径都优于原风险排序。三项都看同时区间的下界。原道余长估算额外仿真成本，本次没有执行副本。')
    print('\n| 检验量 | 八卡机留出 | 原机复核 |')
    print('|---|---:|---:|')
    for i,(key,label) in enumerate(zip(KEYS,LABELS,strict=True)):
        scale,unit=(100.,'占成败方差 %') if i<6 else (10000.,'×10⁴')
        values=[show(j['parts'][k][key],scale,4) for k in PARTS]
        print(f'| {label}（{unit}） | {values[0]} | {values[1]} |')
    print(f"\n按[事先方案](SENSITIVITY_CN.md)在每台机器内按双卡批重抽 {j['draws']:,} 次，两机独立，24 项共同构造 95% 同时区间，临界倍数 {j['critical']:.5f}。前六行分母为整局成败方差，后三段相加等于第一行。其余行把平方误差改善乘一万以便阅读。直接比较把后八步的预测增量先相加再计算误差。")
    print('\n## 实际入选与成本')
    print('\n| 留出 | 规则 | 入选数 | 平均余长 | 平均计分步数 | 每对增益 ×10⁴ | 每千余步增益 ×10⁴ |')
    print('|---|---|---:|---:|---:|---:|---:|')
    for part in PARTS:
        for rule,name in NAMES.items():
            a=result['detail'][part][rule];m=a['n'];l=a['length']
            print(f"| {WHO[part]} | {name} | {m:,} | {l/m:.2f} | {a['windows']/m:.2f} | {1.e4*a['gain']/m:+.4f} | {1.e7*a['gain']/l:+.4f} |")
    print('\n在抽取动作前决定是否入选。同一规则每个开局最多一次。按风险排序使用 p(1−p)，按动作排序使用系数向量的模平方。分别统计真实入选数、首次终止前的余步与计分步数。')
    print('\n## 只在选型批上比较六个候选')
    print('\n| 目标与基函数数 | 缩放 | 每万局累计改善 |')
    print('|---|---:|---:|')
    for name,c,g in zip(chosen['list'],chosen['scales'],chosen['gain'],strict=True):
        print(f"| {head(name)} | {c:.6f} | {g/doc['episodes']*1.e4:.4f} |")
    print(f"\n封存的是**{head(chosen['name'])}**，系数 {chosen['factor']:.6f}。所有候选均按真实成败选型。两台机器共用一份封存文件，摘要 {doc['bundle'][:12]}。")
    print('\n## 核对入口')
    print('\n首次汇总时记录摘要覆盖了旧风险的平方误差描述列，计算在生成区间前停止。第二版用不同字段保存两者，在相同原始文件上重算。两机共 256 份卡记录除补回这列外，其余数值和摘要全部一致。')
    print('\n[拟合说明](SENSITIVITY_FIT_CN.md) · [选型](sensitivityChoice88.json) · [八卡机](sensitivityHold88r2.json) · [原机](sensitivityCheck88r2.json) · [联合区间](sensitivityResult88.json) · [计算](sensitivity_stats.py)')
    print('\n| 分工 | 局数 | 有效步 | 成功 | 安全失败 | 纯超时 |')
    print('|---|---:|---:|---:|---:|---:|')
    for k,txt in zip(('first','second','select',*PARTS),('拟合一','拟合二','选型',*WHO.values()),strict=True):
        a=ix[k];v=a['totals']
        print(f"| [{txt}](sensitivityIndex88{k.capitalize()}.json) | {a['n']:,} | {a['rows']:,} | {v[0]:,} | {v[1]:,} | {v[2]:,} |")
    print('\n两机独立抽样都只验证这一策略和开局表。即使动作信息得到复现，换策略后的排序、可用空道数、更新梯度和最终成功率仍须另验。')


if __name__=='__main__':
    report(Path(sys.argv[1]))
