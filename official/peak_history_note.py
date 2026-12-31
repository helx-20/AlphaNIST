"""Readable evidence on exact-slot reuse; not a second policy run."""
from pathlib import Path
import json,sys
from peak_visits import digest,inputs

TASKS=['合计','大齿轮','16 毫米销','12 毫米销','8 毫米圆杆','RJ45']
GROUPS={'all':'全部','failure':'原失败','nopeak':'原成功且没峰','peak':'原成功且有峰','run':'其中连续两次以上'}
NAMES={'base':'原关键度','any':'有峰乘二','run':'连续峰乘二'}


def fmt(z):
    return f'{z:.2%}'


def rates(v):
    n=v['matched']
    assert n<=v['signal']
    if not n:
        return ['—']*5
    s=sum(v['seen'])
    c=sum(v['comparison'])
    assert sum(v['safety'])<=s
    return [str(s),fmt(s/(2*n)),fmt(c/(2*n)),f"{50*(s-c)/n:+.2f}",str(sum(v['safety']))]


def note(folder):
    inputs(folder)
    d=json.loads((folder/'peakHistory125.json').read_bytes())
    assert d['read']==digest(folder/'peak_visits.py') and d['analysis']==digest(folder/'peak_history.py')
    assert d['labels']==digest(folder/'peakAudit125formal.json')
    t=d['held']
    c=t['comparisons']
    a=c['any']['-1']
    y=rates(a)
    assert t['n']==40960 and sum(t['common_tasks'])==t['common']
    print('# 同一初态过去成功但曾经超力，再从头尝试时能否用上这条历史')
    print()
    print(f"留出的 40,960 个训练库初态中，{t['common']:,} 个能在两卡记录上各找到一次满足条件的从头开局。原来成功但短时超力的 {a['matched']:,} 个可比初态，复访失败率为 **{y[1]}**。同任务、同原风险档中，成功且没有这种峰值的对照折算后为 **{y[2]}**。")
    print()
    print('## 怎样避免拿同一局预测自己')
    print()
    print('用十万轮冻结策略测一次，动作内每 1.25 毫秒读一次力。只把这局当作初态历史。另读十万至十万四千轮实训的两卡日志，每卡只取这个初态第一次开局。两次都从头走，没有读取失败存档，且起点距训练记录末端至少 350 步。未满足时限或没有抽到的初态不算作成功。')
    print()
    print('训练日志已存在，峰值标签来自独立探针。这里把两套记录按初态编号配起来回算。实训在更新策略，起步时点不同。两卡共享训练过程，不能理解成两次独立训练。实训失败可拆成安全失败与纯超时，无法进一步逐局判定是否超力。')
    print()
    print('| 探针结果 | 留出初态 | 两卡都可查 | 两卡均可查的比例 |')
    print('|---|---:|---:|---:|')
    for r in t['coverage']:
        print(f"| {GROUPS[r['label']]} | {r['starts']:,} | {r['common']:,} | {fmt(r['common']/r['starts']) if r['starts'] else '—'} |")
    print()
    print('## 用同一风险档中没有峰值的成功局作对照')
    print()
    print('按十万轮末实际保存的关键度在训练全库各任务内分十档。对每一档，把无峰组复访失败率乘以有峰组初态数，然后合并到一起。每个初态计两次尝试，差值单位为百分点。连续两次越线可跨动作边界，和任一次越线有包含关系。')
    print()
    print('| 历史条件 | 任务 | 可比初态 | 复访失败次数 | 复访失败率 | 无峰对照 | 差值 | 其中安全失败次数 |')
    print('|---|---|---:|---:|---:|---:|---:|---:|')
    for k,label in [('any','任一次'),('run','连续两次')]:
        for j,task in enumerate(TASKS):
            v=c[k][str(j-1)]
            print(f"| {label} | {task} | {v['matched']:,} | "+' | '.join(rates(v))+' |')
    print()
    print('## 把有峰的历史初态多抽一些')
    print()
    print('下面只在两卡都有记录的初态中回算。五项任务等重，每项一半均匀，另一半按十万轮末关键度分配。只在探针成功且同任务、同风险档的范围内，将有峰初态的分数乘二后重新分配该范围原有份额。原失败初态不动。')
    print()
    print('| 历史处理 | 每万抽遇到的原失败 | 每百万步遇到的原失败 | 平均步数 | 回权后方差相对均匀 |')
    print('|---|---:|---:|---:|---:|')
    for k,label in NAMES.items():
        q=t['proposal'][k]
        assert abs(q['target']-t['proposal']['base']['target'])<1.e-12 and q['max_w']<=2
        print(f"| {label} | {1.e4*q['drawn']:.2f} | {1.e6*q['per_step']:.2f} | {q['cost']:.2f} | {q['ratio']:.4f} |")
    print()
    print('以两次不同尝试分别计入成败和局长，按目标概率除以实际抽样概率回权。估计同等仿真步数下失败率的方差，均匀抽样记为 1。不能把两次失败指示先取平均再平方，这会低估单次重抽的波动。')
    print()
    print('这是已见初态的描述性检验。覆盖不齐、档内风险差异、未按同轮开局都可能影响数值。它不代表未见初态能从观测预测这种峰值，也没有检验梯度方差或正式训练收益。未改动训练过程与最终测试。')


if __name__=='__main__':
    note(Path(sys.argv[1]))
