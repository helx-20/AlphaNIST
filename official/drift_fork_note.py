"""Render the registered 80k frozen policy comparisons after rechecking the aggregate ledgers."""
from pathlib import Path
import numpy as np
from drift_fork_verify import validate,compute,KEYS,METRICS,NAMES

ROOT=Path(__file__).resolve().parent
LABELS=('A 原版 32 步','B 新版 8 步','C 重估单价','D 再校准预测')
DIFF=('A − 不分裂','B − 不分裂','C − 不分裂','D − 不分裂',
      'B − A','C − A','D − A','C − B','D − B','D − C',
      'A 的变化','B 的变化','B 相对 A 的差距变化')


def fmt(x):
    return f'{100*x:+.3f}'


def value(stats,key,m):
    if stats['invalid']:
        return '分母无效'
    item=stats['scales'][m][key]
    if key in stats['identical']:
        return '名单相同'
    if item['joint'] is None:
        return fmt(item['value'])+'（未判）'
    lo,hi=item['joint']
    return f"{fmt(item['value'])} [{fmt(lo)}, {fmt(hi)}]"


def status(stats,key):
    if key in stats['identical']:
        return '相同'
    return {1:'升高',-1:'降低',0:'未分出',None:'未判'}[stats['verdict'].get(key)]


def body(prior,t,h,a):
    s=a['stats']
    d=a['detail']
    z=prior['detail']
    costs0=compute(z)
    costs1=compute(d)
    q=t['quote']
    lines=['# 分裂打分器从 72 千轮用到 80 千轮','']
    emit=lines.append
    k='drift_new8'
    direction={1:'节省变少',-1:'节省增多',0:'未分出节省量的变化',None:'统计检查未通过，暂不判定'}[s['verdict'].get(k)]
    emit(f"**保留原单价的新版打分器，原始策略梯度的相对方差变化从 {fmt(costs0[3,0])}% 到 {fmt(costs1[1,0])}%，{direction}。**")
    emit('')
    emit('主项取 80 千轮减 72 千轮，各自与自己不分裂的参考比较。负值表示方差更低。')
    emit(f"原始梯度为 {value(s,k,'raw')} 个百分点，固定 Adam 分母为 {value(s,k,'adam')} 个百分点。")
    emit('两个时点来自只重采初态的同一条开熵训练。策略、价值输入、梯度中心和开局概率都会改变，无法只归因为打分器的新旧。')
    emit('')
    emit('## 规则和重估的单价')
    emit('')
    emit('两端复用 72 千轮的风险特征和两版分裂头。只看 8–128 步内符合各组要求的开局，每 8 步检查，每卡至多复制 16 份。分数为预测方差节省减去单价乘预测剩余步数，只复制正分。')
    emit(f"按 32 个独立双卡批计价，参照道的原始方差除以平均局长为 {q['rates'][2]:.4f}。对 B 的入选名单，实测除以预测的总节省为 {q['a']:.5f}，总占道步数为 {q['b']:.5f}。D 的单价在 C 的基础上乘后一个比值，再除以前一个。")
    emit('')
    emit('|80 千轮方案|单价|副本|候选不足|正分不足|平均实际占道步数|原始梯度变化|固定分母变化|')
    emit('|---|---:|---:|---:|---:|---:|---:|---:|')
    for i,name in enumerate(NAMES):
        r=d['schedules'][name]
        cost=f"{r['real'][0]/r['n']:.2f}" if r['n'] else '无'
        emit(f"|{LABELS[i]}|{a['rates'][i]:.4f}|{r['n']:,}|{r['short']:,}|{r['blocked']:,}|{cost}|{fmt(costs1[i,0])}%|{fmt(costs1[i,1])}%|")
    emit('')
    emit(f"80 千轮共 {d['openings']:,} 次候选开局和 {d['reference']:,} 次参照开局。名义上限 {d['offered']:,} 份，受重置道数限制少 {d['space_shortfall']:,} 份。四组并集实际复制 {d['union']:,} 份，共用同一时刻同一开局的副本。")
    emit('')
    emit('## 登记的 26 项比较')
    emit('')
    emit('每格为相对各自不分裂组的差和同时 95% 区间。对不分裂的四行用百分比，其余用百分点。前十行来自 80 千轮，末三行均为 80 减 72 千轮。原始梯度区间不含零且固定分母没有明确反向才判方向。')
    emit('')
    emit('|比较|原始梯度|固定 Adam 分母|方向|')
    emit('|---|---:|---:|---|')
    for name,key in zip(DIFF,KEYS,strict=True):
        emit(f"|{name}|{value(s,key,'raw')}|{value(s,key,'adam')}|{status(s,key)}|")
    emit('')
    emit('## 核回总成本和名单')
    emit('')
    emit('每个时点按参照开局估计平均步数和方差，再按候选开局计算新增步数和节省。固定分母的两列除以一亿显示。')
    emit('')
    emit('|千轮和方案|平均步数 C|原始方差 V|固定分母 V|新增步数 D|原始节省 G|固定分母 G|')
    emit('|---|---:|---:|---:|---:|---:|---:|')
    for age,x,ids in [(72,z,[(0,0),(3,1)]),(80,d,list(enumerate(range(4))))]:
        c,v,w,*f=x['mean']
        for i,j in ids:
            p,b,r=f[3*i:3*i+3]
            emit(f'|{age} {LABELS[j][0]}|{c:.3f}|{v:.2f}|{w/1.e8:.3f}|{p:.4f}|{b:.3f}|{r/1.e8:.4f}|')
    emit('')
    emit('|80 千轮，左组相对右组|同一时刻|左组更早|左组更晚|只在左组|只在右组|')
    emit('|---|---:|---:|---:|---:|---:|')
    for i in range(4,10):
        m=np.asarray(d['changes'][KEYS[i]]['movement'])
        emit('|'+DIFF[i]+'|'+'|'.join(f'{int(b):,}' for b in m[:,:2].max(1))+'|')
    emit('')
    emit('## 分裂时已走步数和预测偏差')
    emit('')
    emit('按 80 千轮入选名单统计。每格为每份副本平均值，斜线前是分裂头预测，斜线后为双路实测。预测节省已乘开局权重的平方，C、D 沿用 B 的原始预测便于核对。没有入选的档略去。')
    emit('')
    emit('|组|局龄|份数|步数，预测 / 实测|原始节省，预测 / 实测|')
    emit('|---|---:|---:|---:|---:|')
    for i,name in enumerate(NAMES):
        for lo,hi,b in zip(d['ages'][:-1],d['ages'][1:],d['schedules'][name]['by_age'],strict=True):
            n=b['n']
            if n:
                vals=[f'{v/n:,.2f} / {r/n:,.2f}' for v,r in zip(b['pred'],b['real'][:2],strict=True)]
                emit(f'|{LABELS[i][0]}|{lo}–{hi-1}|{n:,}|{vals[0]}|{vals[1]}|')
    emit('')
    emit(f"短测四批的梯度相对差最大为 {h['max_gap']:.3g}，门槛为严格小于 0.001。两端各用 288 个正式双卡批，分三段独立重抽 10,000 次，段内各组共用索引。")
    if s['critical'] is not None:
        emit(f"剔除完全同名单的比较后，同时区间覆盖 {s['used']} 项，临界倍数 {s['critical']:.5f}。")
    emit('冻结测量不含价值梯度、实际参数更新、中心与计价误差或训练波动。80 千轮没有在分裂训练的终点重估。')
    emit('')
    emit('[方案](FORK_TRANSFER_CN.md) · [72 千轮](TRIAL_RESULT_CN.md) · [定价](drift76price.json) · [短测](drift76pilot.json) · [正式汇总](drift76formal.json) · [复核](drift_fork_verify.py)')
    return '\n'.join(lines)


if __name__=='__main__':
    print(body(*validate(ROOT)))
