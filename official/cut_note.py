"""Render the frozen comparison from verified counts, signed moments and paired resamples."""
from pathlib import Path
import sys
import numpy as np
from cut_verify import inspect,CAPS,AXES,OFFSETS
from proposal_note import ci

RULE={0:'不分裂',4:'上限 4',8:'上限 8',16:'上限 16',32:'上限 32'}
MODE={'ten':'十档表','slot':'逐槽表','deciles':'十档表','uniform':'全库均匀','original':'原风险表','risk':'原风险表'}
EDGE={'1':'当前段末','2':'再走一段','3':'再走两段'}


def verdict(s):
    a,b,c=(s[k] for k in ('paired','direct','short'))
    note=[]
    if a['valid']:
        note.append('两批配对换算均支持逐槽表比十档表更省。' if a['improved'] else '逐槽表相对十档表的配对换算未通过两批复核。')
    else:
        note.append('配对换算无法判定。')
    if b['valid']:
        ok='、'.join(RULE[int(k)] for k in b['passed'])
        note.append((ok+'时，逐槽表在直接仿真中同时优于十档表和原风险表。') if ok else '直接仿真没有一档能确认逐槽表同时胜过另外两张表。')
    else:
        note.append('直接比较无法判定。')
    if c['valid']:
        won='、'.join('上限 '+k.split('_')[0]+'，'+EDGE[k.split('_')[1]] for k in c['passed'])
        note.append(('提前释放同时胜过完整分裂和不分裂的组合有 '+won+'。') if won else '没有一种提前释放规则能确认同时胜过完整分裂和不分裂。')
    else:
        note.append('提前释放无法判定。')
    return ''.join(note)


def line(label,row):
    return f"| {label} | {ci(row['raw'])} | {ci(row['adam'])} |"


def signed(v):
    return '—' if v is None else f'{v:.2%}'


def render(x,ten):
    s=x['stats']
    p,d,c=(s[k] for k in ('paired','direct','short'))
    totals=x['detail']
    refs=totals['reference']
    lines=['# 逐槽开局、完整分裂和提前释放的方差比较','',
           '**'+verdict(s)+'**','',
           '固定第 72,000 轮策略，每种抽样表各用 288 个双卡批。所有百分比都衡量相同仿真步数下的梯度方差变化，负值表示节省。方括号是本节所有比较的 95% 同时区间。原始梯度和固定 Adam 分母一起重抽，后者衡量用同一组优化器尺度缩放梯度后的变化。','',
           '## 同一批开局上换算三张对照表','',
           f"十档实采 {ten['reference']:,} 局参照，逐槽实采 {refs:,} 局。各自按目标与实际开局概率之比换算成本，分母用每行对照表自己的估计。只改变开局频率，沿用原轨迹的条件分布。"]
    if p['valid']:
        lines.extend(['','| 实采表和对照 | 原始梯度 | 固定 Adam 分母 |','|---|---:|---:|'])
        for law in ('ten','slot'):
            for k in ('deciles','uniform','original'):
                lines.append(line(MODE[law]+'实采，逐槽减'+MODE[k],p['rows'][law][k]))
    else:
        lines.extend(['','分母、抽样或标准误检查未通过，无法给出同时区间。'])
    lines.extend(['','## 三张表分别仿真','',
                  f"逐槽表实采 {totals['openings']:,} 个候选开局。每卡每次从第 8 到 128 步的候选中选正分最高的开局，同时受名额和空道限制。每个开局最多二分一次，分裂两路各占一半权重。下表列出实测名单和额外步数。",'',
                  '| 单次上限 | 实际副本数 | 空道不足少选 | 候选不足少选 | 非正分少选 | 每份平均步数 | 额外步数占比 |',
                  '|---:|---:|---:|---:|---:|---:|---:|'])
    base=np.array(x['measure']).sum(0)
    cost=base[1]/base[0]
    for k in (4,8,16,32):
        r=totals['schedules'][f'cap{k}']
        avg=r['real'][0]/r['n'] if r['n'] else 0.
        extra=r['real'][0]/totals['openings']
        lines.append(f"| {k} | {r['n']:,} | {r['lack']:,} | {r['short']:,} | {r['blocked']:,} | {avg:.2f} | {extra/(cost+extra):.2%} |")
    lines.extend(['','额外步数取两路剩余步数的平均，除以含副本在内的总预算。下面前 14 行共用原风险表不分裂的成本作分母。交互项是逐槽表的分裂增量减去对照表的分裂增量，负值表示在逐槽表上加分裂更划算。最后两行的分母是同一批逐槽开局反算的均匀成本。'])
    if d['valid']:
        lines.extend(['','| 仿真比较 | 原始梯度 | 固定 Adam 分母 |','|---|---:|---:|'])
        for b in ('ten','risk'):
            for k in (0,16,32):
                lines.append(line(RULE[k]+'，逐槽减'+MODE[b],d['rows'][f'vs_{b}_{k}']))
        for k in (4,8,16,32):
            lines.append(line('逐槽表，'+RULE[k]+'减不分裂',d['rows'][f'within_{k}']))
        for b in ('ten','risk'):
            for k in CAPS:
                lines.append(line('分裂交互，'+RULE[k]+'，逐槽减'+MODE[b],d['rows'][f'interact_{b}_{k}']))
        for k in CAPS:
            lines.append(line('逐槽加分裂，'+RULE[k]+'减均匀不分裂',d['rows'][f'uniform_{k}']))
    else:
        lines.extend(['','分母、抽样或标准误检查未通过，无法给出同时区间。'])
    lines.extend(['','## 在哪一个 PPO 更新边界释放副本','',
                  '按完整分裂名单，随机指定一路继续。到边界前两路各占一半，到边界时指定路若未结束就恢复全权，另一路释放。指定路已经结束时不改选。用实测的两路路径枚举两种结果，计入改为单路后增加的波动和前后梯度的交叉项。这里没有把释放的道重新分配给其他分裂。'])
    if c['valid']:
        lines.extend(['','分母沿用原风险表不分裂。两种对照都用逐槽表。','',
                      '| 提前释放减对照 | 原始梯度 | 固定 Adam 分母 |','|---|---:|---:|'])
        for k in CAPS:
            for t,name in EDGE.items():
                for ref,label in [('full','完整分裂'),('none','不分裂')]:
                    lines.append(line(RULE[k]+'，'+name+'减'+label,c['rows'][f'{k}_{t}_{ref}']))
    else:
        lines.extend(['','分母、抽样或标准误检查未通过，无法给出同时区间。'])
    lines.extend(['','### 各时点对提前释放净差的贡献','',
                  '按距当前段末还剩的步数拆开。每行最后四列的相加值，等于该规则相对完整分裂的原始梯度差。单位为原风险表不分裂成本的百分比。负值表示少占道带来的节约超过多出来的波动。未入选的档记为零。','',
                  '| 上限 | 释放时机 | 每份少走步数 | 相对完整少占道 | 余 8 步 | 余 16 步 | 余 24 步 | 余 32 步 |',
                  '|---:|---|---:|---:|---:|---:|---:|---:|'])
    for k in CAPS:
        item=x['release'][str(k)]
        full=item['full']
        for t,name in EDGE.items():
            row=item['edge'][t]
            dn=full['cost']-row['cut']['cost']
            parts=' | '.join(f"{row['offsets'][str(i)]['contribution'][0]:+.4%}" for i in OFFSETS)
            lines.append(f"| {k} | {name} | {dn/full['n']:.2f} | {dn/full['cost']:.2%} | {parts} |")
    lines.extend(['','### 单个副本对结果的影响','',
                  '负节省数按单对原始梯度的估计统计。最大一对的占比用单对绝对值除以所有对绝对值之和，避免正负抵消。','',
                  '| 上限 | 释放时机 | 负节省数 | 最大一对占比（原始） | 最大一对占比（固定分母） |',
                  '|---:|---|---:|---:|---:|'])
    for k in CAPS:
        item=x['release'][str(k)]
        for name,t in [('完整分裂',item['full'])]+[(name,item['edge'][n]['cut']) for n,name in EDGE.items()]:
            lines.append(f"| {k} | {name} | {t['raw']['negative']:,} | {signed(t['raw']['max_share'])} | {signed(t['adam']['max_share'])} |")
    lines.extend(['','每节分别按 12、32、24 项同时校正。每种表的三段各抽回 96 个双卡批，共一万次。原始尺度区间上端低于零、固定分母区间下端不高于零，才判有利。旧表是开发数据。十档和逐槽只在反传时改用完整单精度，旧表沿用较低精度反传，跨表直接差可能包含数值影响。每种表使用共同冻结策略和中心，区间不含选模、估计中心或重新训练的不确定性。这里没有测量策略成功率。','',
                  '[预先登记](SLOT_SPLIT_CN.md) · [十档重算](cutTen80.json) · [短测](cut80pilot.json) · [完整数据](cut80formal.json) · [逐批复算](cut_report.py) · [校验](cut_verify.py)'])
    return '\n'.join(lines)


if __name__=='__main__':
    print(render(*inspect(Path(sys.argv[1]))))
