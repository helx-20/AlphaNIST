"""Readable cost and uncertainty checks for frozen task nominations."""
from pathlib import Path
import sys,json,hashlib

PIN='14293747e367403dfa3fb97d80ec92ef33d15d28af78fd4ff9061d321ac3a5aa'
NAMES=('大齿轮','16 mm 插销','12 mm 插销','8 mm 插杆','RJ45')
TIMES=('before32','at32','late_random','late_chosen')
TITLE=('8、16、24','32','32、64、96、128','32、64、96、128')


def check(a):
    d=a['detail']
    for name,t in d.items():
        if name=='target':
            continue
        for l,r in t['all'].items():
            for z,v in r['total'].items():
                assert abs(v-sum(t[m][l]['total'][z] for m in ('gear_rj','rest')))<1.e-9*(1.+abs(v))
        for m in t.values():
            for r in m.values():
                v=r['total']
                if v['n']:
                    assert abs(r['step']['net']-r['step']['pred']-r['step']['error'])<1.e-8
                    if a['adam_rate']:
                        assert abs((v['adam']/a['adam_rate']-v['d'])/v['n']-r['step']['adam'])<1.e-7
    if 'price' in d:
        for k in ('gear_rj','rest','all'):
            v=[d[m][k]['all']['total'] for m in ('price','ratio','price_only','ratio_only')]
            for t in ('d','n','raw','adam'):
                assert abs((v[0][t]-v[1][t])-(v[2][t]-v[3][t]))<1.e-8*(1.+sum(abs(w[t]) for w in v))


def show(r,k='net',family='pointwise'):
    if k not in r.get('step',{}):
        return '—'
    a=f"{r['step'][k]:+.1f}"
    if k in r.get(family,{}):
        lo,hi=r[family][k]
        a+=f' [{lo:+.1f}, {hi:+.1f}]'
    return a


def main(root):
    b=(root/'taskPanel76.json').read_bytes()
    assert hashlib.sha256(b).hexdigest()==PIN
    z=json.loads(b)
    s=z['studies']
    for study in s.values():
        check(study)
    c=s['late_chosen']['detail']
    assert c['price']['all']['all']['total']['n']==12260
    assert c['outer']['gear_rj']['all']['total']['n']==7261
    print("""# 大齿轮和 RJ45 值得多分裂吗？

**现有证据支持保留打分靠前的来源。直接增加这两项的名额，收益未明。** [连续训练](PRICE_TRAFFIC_CN.md)后四千轮中，这两项贡献了约 72% 的失败开局，却只用了约 4.5% 的副本。这里固定第 72,000 轮策略，回看相同初态抽样表上的独立分叉记录，逐份核算多走一路的代价和收益。

第 32、64、96、128 步，按净分入选的两项共 935 份，平均每份净收益相当于 72 个参考步，按固定 Adam 分母折算约 97 步。另外 7,261 份在比值前 96 名，却未入选净分名单，平均约为 −20、−20 步。其中 6,836 份来自 RJ45。这个补充样本只覆盖比值靠前的状态。完全随机名单中，没入选净分名单又进入全场净分前 10% 的两项只有 14 份，辨别不了这个窄区间。

## 一份副本的收支

以下都在采动作前决定是否多走一路。只使用训练库的开局。两路各半权，权重包含开局重要性比。把梯度方差节省量 G 除以每步参考方差，再扣除两路平均剩余步数 d，得到**参考步数**。正值表示按这一定价，收益超过成本。这是局部近似，不能当作实际少跑的步数、训练加速比例或成功率。

- 原始梯度采用旧打分器的固定价格 89.64052278，每份实测为 G / 89.64052278 − d。预测值把 G 和 d 换成分裂前的两项预测。实测减预测为正表示这批被低估。第 32 步以前属于外推，实测还含段内前缀和交叉项，差额混合了这些影响。汇总另存只看后缀的原始节省量。
- 固定 Adam 分母时，用同组独立参照道在该尺度上的方差与步数之比定价，每次重抽都重算。打分器没有预测此列。该尺度只近似预条件的效果，不含真实 20 次更新时的动量、裁剪和分母变化。
- 每批每卡有 3,840 个候选开局。只在一个年龄看仍活跃的首局，各规则取至多 24 个。净分按预计节省量减去定价后的预计步数取正分，比值按预计节省量除以至少 8 步的预计时长排序。两种规则选中同一来源只实采一次。此处没有训练中不同年龄争名额、跨次排除已选开局的过程。

## 分任务实测

以下两表的区间为逐项 95% 区间。步数取两路平均再相加。按比值前 96 名额外观测的来源中，剔除所有已进净分名单的来源，保留的状态不代表全部未入选者。
""")
    for m,title in [('price','净分名单'),('outer','比值前 96 名中未入选净分名单的部分')]:
        print('### '+title+'\n')
        print('| 任务 | 份数 | 占用步数 | 预测 | 实测原始 | 实测减预测 | 固定 Adam 分母 |')
        print('|---|---:|---:|---:|---:|---:|---:|')
        for t,label in zip(z['tasks']+['gear_rj','rest'],NAMES+('大齿轮与 RJ45','其余三项')):
            r=c[m][t]['all']
            v=r['total']
            print(f"| {label} | {v['n']:,.0f} | {v['d']:,.1f} | {r['step']['pred']:+.1f} | {show(r)} | {show(r,'error')} | {show(r,'adam')} |")
        print()
    a=c['outer']['gear_mesh_large']['all']
    assert a['total']['n']==425 and a['total']['positive']==375
    print(f"单看大齿轮，这 425 份里有 375 份预测为正。平均预测 {a['step']['pred']:+.1f} 步，实测减预测 {show(a,'error')} 步，原始净分偏高。两种实测净收益的区间均跨零，合并值不能直接套到大齿轮。\n")
    print("""## 随机样本能否揭示漏选？

主表每卡在全部活跃候选中随机取 24 份。把净分名单已选的来源剔除，再按原时刻全部候选未截零净分分为三档。并列分数跨界按人数分摊，不借随机抽取顺序破同分。表中为大齿轮和 RJ45，样本数是分摊后的份数。区间为对应统计组内的同时 95% 区间。

| 候选年龄（步） | 排位 | 份数 | 预测 | 实测原始 | 实测减预测 | 固定 Adam 分母 |
|---|---|---:|---:|---:|---:|---:|""")
    for k,title in zip(TIMES[:3],TITLE[:3]):
        for l,band in [('top','前 10%'),('middle','10%–50%'),('bottom','后 50%')]:
            r=s[k]['detail']['miss']['gear_rj'][l]
            print(f"| {title} | {band} | {r['total']['n']:,.1f} | {r['step']['pred']:+.1f} | {show(r,'net','joint')} | {show(r,'error','joint')} | {show(r,'adam','joint')} |")
    print("""
第 32 步单列的一组来自早期试验。覆盖 32 到 128 步的随机来源取自另外两次试验，原件未留固定 Adam 分母的梯度。三组之间没有重复随机批次。

## 改变抽样分母

每卡给 24 个名额，各卡存活候选数 N 却不同。下表第一列均值直接使用随机名单。第二列把随机来源的预测残差乘 N/24，再加上全场已知预测总和，除以全场实际人数。两列都含已入选和未入选者，按五项合并，括号为单项 95% 区间。

| 候选年龄（步） | 固定名额平均 | 全体候选平均 | 候选数 |
|---|---:|---:|---:|""")
    for k,title in zip(TIMES[:3],TITLE[:3]):
        d=s[k]['detail']
        r=d['target']['all']['all']
        print(f"| {title} | {show(d['random']['all']['all'])} | {show(r)} | {r['eligible']:,.0f} |")
    print("""
## 重抽和边界

按实验、采集段、年龄分层，整双卡批次有放回重抽 5,000 次。未抽中某格的批次贡献零份、零总量。重抽后分母为零时不填零。只有至少 30 份、至少 10 个批次有贡献且每次重抽均有样本的格子才给区间。小样本及极端梯度仍可能使区间不稳定。

同时区间在每组内合并两类任务（大齿轮与 RJ45、其余三项）中符合条件的净分名单、比值名单及随机遗漏三档，对原始实测、实测减预测和可用的固定分母实测取最大绝对标准化偏差。各组独立计算。此项是见到训练反馈后的探索，未对全部探索作校正。
""")
    for k,title in zip(TIMES,TITLE):
        q=s[k]
        part='、'.join(q['panels'])
        print(f"- {title} 步（{part}）共 {q['n']} 批，覆盖 {q['family']['count']} 项。参照道原始梯度的实测每步定价为 {q['raw_rate']:.2f}。")
    print("""
[分年龄、任务、独占名单、净分分档及区间汇总](taskPanel76.json)来自[早期](early76formal.json)、[扩展](expand76formal.json)、[拆分权重](factor76formal.json)和[净分](net76formal.json)四份已归档名单。独占名单按来源相减，核对步数和两种节省量均与完整两表相减一致。未观测的分支不补值。""")


if __name__=='__main__':
    main(Path(sys.argv[1]))
