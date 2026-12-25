"""Attribute both the cost and the credit before discussing changes to the training method."""
import sys,json
from pathlib import Path
from stream_note import digest
from task_credit import CAPS,TASKS

NAMES=('大齿轮','16 mm 销','12 mm 销','8 mm 杆','RJ45')
LABEL={'current':'原风险表','ten':'十档表','slot':'逐槽表'}


def ci(x):
    a,b=x['joint']
    return f"{x['value']:+.3%} [{a:+.3%}, {b:+.3%}]"


def render(root,stage):
    def load(name):
        return json.loads((root/name).read_bytes())
    credit=load(f'taskCredit76{stage}.json')
    cost=load(f'taskCost76{stage}.json')
    assert credit['inputs']==cost['inputs'] and credit['stage']==stage==cost['stage']
    for p in cost['inputs'].values():
        assert digest(root/p['file'])==p['sha']
    labels=list(cost['inputs'])
    a=credit['stats']
    b=cost['stats']
    first=a['rows']['current32']['by']['rj45']['raw']
    out=['# 五项任务分别贡献了多少方差变化','',
         f"**原风险表上，分裂让全局方差降低 {-a['rows']['current32']['net'][0]:.3%}。RJ45 的贡献却增加了 {first['value']:.3%}。** 它从分裂中省下 {first['saved']:.3%}，但全局多出的仿真开销给这一项分摊了 {first['paid']:.3%}。16 mm 和 12 mm 两种销贡献的节省最多。",'',
         '固定 72,000 轮策略，各表使用新版分裂打分器。每 8 步检查，优先看每次每卡最多二分 32 个来源。每种表各有 288 个双卡批。所有任务共用原来的两个全局中心。分母是同一张表不分裂时的全局方差指标。这里不能重建以每种任务自身均值为中心的方差。','',
         '## 每个任务的净贡献','',
         '按开局所属任务拆开参照局的中心化二阶矩 $V_t$、分裂节省的二阶矩 $G_t$，分母保留全体参照开局数和全体候选开局数。记 $C$ 为未分裂平均步数，$D$ 为每个候选开局额外的平均步数。每个任务的成本为 $DV_t$，节省为 $(C+D)G_t$，相减再除以 $CV$。五行之和等于总变化。正数表示全局方差增加。','',
         f"前四个数值列用原始梯度，最后一列用固定 Adam 分母。95% 同时区间覆盖本节 {a['family']} 项，包括原风险表的四档和其余表的 32 份档。", '',
         '| 开局表 | 任务 | 未分裂时占比 | 分摊成本 | 分裂节省 | 净变化 | 固定分母净变化 |','|---|---|---:|---:|---:|---:|---:|']
    for k in labels:
        for t,title in zip(TASKS,NAMES,strict=True):
            z=a['rows'][k+'32']['by'][t]
            v=z['raw']
            out.append(f"| {LABEL[k]} | {title} | {v['share']:.2%} | {v['paid']:.3%} | {v['saved']:.3%} | {ci(v)} | {ci(z['adam'])} |")
    out+=['','### 原风险表，按名额比较','',
          '| 上限 | '+' | '.join(NAMES)+' | 合计 |','|---:|---:|---:|---:|---:|---:|---:|']
    for k in CAPS:
        row=a['rows']['current'+str(k)]
        out.append(f"| {k} | "+' | '.join(f"{row['by'][t]['raw']['value']:+.3%}" for t in TASKS)+f" | {row['net'][0]:+.3%} |")
    out+=['','## 假设副本成本都由来源任务自己承担','',
          '按原始梯度，原风险表约少省三分之一，十档表的合计变化没有分出方向。固定 Adam 分母后，十档表由各任务自付时合计又省 0.323 个百分点。两种尺度分别解释。固定名单不变。将各任务的成本增幅从统一的 $D/C$ 改成各自的 $D_t/C_t$，各项按 $[(1+D_t/C_t)(V_t-G_t)-V_t]/V$ 相加。该值与全局分摊之差等于用 $C_t/C$ 作权重，计算 $D_t/C_t$ 与 $(V_t-G_t)/C_t$ 的加权协方差，再乘 $C/V$。合计变化接近零仍可能是任务间抵消。','',
          f"下列 {b['family']} 项单独给出同时区间。正差表示改成各自承担后节省变少。跨表比较使用独立批次，同表比较复用相同批次。", '',
          '| 开局表 | 对照 | 原始梯度 | 固定 Adam 分母 |','|---|---|---:|---:|']
    for k in labels:
        for key,name in [('local_rj','各自承担后 RJ45 净贡献'),('local_net','各自承担后合计'),('change','各自承担减全局分摊')]:
            x=b['rows'][k+'_'+key]
            out.append(f"| {LABEL[k]} | {name} | {ci(x['raw'])} | {ci(x['adam'])} |")
    for j,k in enumerate(labels):
        for h in labels[:j]:
            x=b['rows'][k+'_minus_'+h]
            out.append(f"| {LABEL[k]}减{LABEL[h]} | 改变分摊方式的影响之差 | {ci(x['raw'])} | {ci(x['adam'])} |")
    out+=['','### 合计值掩盖了哪些变化','',
          '下表将各自承担减全局分摊拆为两组任务。每格均为对应开局表、不分裂时的全局指标的百分比。'
          '两种销为 16 mm 和 12 mm，其余三项为大齿轮、8 mm 杆和 RJ45。只看点值，合计的同时区间见上表。','',
          '| 开局表 | 梯度尺度 | 两种销 | 其余三项 | 合计 |','|---|---|---:|---:|---:|']
    for k in labels:
        parts=b['parts'][k]
        for j,axis in enumerate(('raw','adam')):
            diff=[v[j] for v in parts['difference']]
            assert len(diff)==5 and len(parts['local'])==5
            for delta,local,t in zip(diff,parts['local'],TASKS,strict=True):
                orig=a['rows'][k+'32']['by'][t][axis]['value']
                assert abs(local[j]-orig-delta)<1.e-10
            pins=diff[1]+diff[2]
            rest=diff[0]+sum(diff[3:])
            assert abs(pins+rest-b['rows'][k+'_change'][axis]['value'])<1.e-10
            out.append(f"| {LABEL[k]} | {('原始','固定分母')[j]} | {pins:+.3%} | {rest:+.3%} | {pins+rest:+.3%} |")
    out+=['','这项敏感性分析没有改变仿真。真实限制为同任务借道时，空道可能不足，开局被替换的概率也取决于任务，需另算权重。不能据此声称换借道规则会得到表中数字。','',
          '## 实训实际分配的步数','',
          '比较新版分裂与不分裂，每组每段 1,048,576,000 步。新版实际每次上限 40，两者训练中都刷新开局概率。抽取差包含未行动就被替换的道，末尾未行动也未被替换的道不计。实际开局差等于抽取差减去被替换数。','',
          '| 训练段 | 任务 | 抽取差 | 被替换 | 实际开局差 | 副本数 | 总步数差（含副本） |','|---|---|---:|---:|---:|---:|---:|']
    for seed,segment in ([(74,'72–76 千轮'),(76,'76–80 千轮')] if stage=='slot' else [(74,'72–76 千轮')]):
        link=f'sprintLedgerS{seed}U4000.json'
        g=load(link)['traffic']['groups']
        p,s=[g[k]['by_task'] for k in ('plain','sprint')]
        assert sum(v['total_steps'] for v in p)==sum(v['total_steps'] for v in s)==1048576000
        assert sum(v['replaced'] for v in s)==sum(v['selected'] for v in s)
        for t,u,v in zip(NAMES,p,s,strict=True):
            delta=v['acted']-u['acted']
            assert u['replaced']==0
            out.append(f"| [{segment}]({link}) | {t} | {delta+v['replaced']:+,} | {v['replaced']:,} | {delta:+,} | {v['selected']:,} | {v['total_steps']-u['total_steps']:+,} |")
    out+=['','这是事后拆分，不能从任务贡献的变化推断实训成功率或完成速度。各表按三段分别重抽 96 个双卡批，共 10,000 次，区间不覆盖训练及选表波动。','',
          f'[贡献数据](taskCredit76{stage}.json) · [分摊敏感性](taskCost76{stage}.json) · [原件汇总](task_credit.py) · [方差复算](task_credit_stats.py) · [分摊复算](task_cost.py)']
    return '\n'.join(out)


if __name__=='__main__':
    print(render(Path(sys.argv[1]),sys.argv[2]))
