"""Render the matched comparison using only aggregate totals."""
import json,sys
from pathlib import Path

TASKS=('大齿轮','16 毫米销','12 毫米销','8 毫米圆杆','RJ45')


def report(root):
    d=json.loads((root/'riskMatch109.json').read_text())
    check=json.loads((root/'forceForward105.json').read_text())
    assert d['columns']==['contact','other_safety','timeout','failed']
    assert d['arms']==check['future'] and d['history']==check['history']
    windows=d['windows']
    assert list(windows)==['88','92','96','100']
    for k,w in windows.items():
        assert w['events']==check['windows'][k]['events'] and w['completed']==check['windows'][k]['completed']
        assert w['min_n']>0 and w['age']==(int(k)-4)*1000
        line=w['matched']['1.05']
        assert len(line['tasks'])==5 and set(w['matched'])=={'1.01','1.05','1.10'}
        assert sum(x['pairs'] for x in line['tasks'])==line['pairs']
        assert abs(sum(line['delta'][:3])-line['delta'][-1])<1.e-12
        assert line['ratio'][1]<=1.05 and all(x['delta'][0]>0 for x in line['tasks'])
        assert all(v['delta'][0]>0 and v['delta'][3]<0 for v in w['matched'].values())
    def window(k):
        return f'{int(k)-4}–{k}'
    def span(z):
        return f'{min(z):.1%}–{max(z):.1%}'
    def scaled(v):
        return f'{10000*v:.2f}'
    def diff(v):
        return f'{10000*v:+.2f}'
    def cell(row,i):
        v=row['delta'][i]
        b=d['critical']*row['se'][i]
        return f'{diff(v)} [{diff(v-b)}, {diff(v+b)}]'
    print('# 预测了失败风险，还需要知道是哪种失败吗？')
    print()
    a=[w['share'][0] for w in windows.values()]
    b=[w['matched']['1.05'] for w in windows.values()]
    inc=[r['positive'][0]/r['negative'][0]-1 for r in b]
    print(f'**过去怎么失败，有助于预测以后怎么失败。** 按任务各选风险分最高的一成初态，合起来覆盖后续超力的 {span(a)}。把预测风险和历史失败记录配平后，过去有超力的初态，后来超力率仍然相对高 {span(inc)}。但其他安全失败少得更多，合并后的总失败率反而稍低。')
    print()
    print('例如取 96 千轮刚刷新的模型，每对初态的风险分相差最多 5%%，绝对差随分数而变。两侧的平均风险分分别为 %.4f%% 和 %.4f%%。往后看四千轮，每万次从头开局，超力是 %s 对 %s，总失败是 %s 对 %s。'%(100*b[-1]['risks'][0],100*b[-1]['risks'][1],scaled(b[-1]['positive'][0]),scaled(b[-1]['negative'][0]),scaled(b[-1]['positive'][3]),scaled(b[-1]['negative'][3])))
    print()
    print('## 风险分能找到多少超力')
    print()
    print('在没有额外份数、只从头走的原库训练线上，分别用 84、88、92、96 千轮刚更新的模型打分。固定起点分数，再用后四千轮实际训练记录逐初态估计频率。每个任务内部按初态等权，任务各占五分之一。前 10% 的边界同分按比例计。覆盖率分母是相应类别的全部等权事件量。抽中率取窗首抽样表，窗中正常刷新未拿来反推窗首。')
    print()
    print('| 训练窗（千轮） | 完成局数 | 最少每初态 | 前一成覆盖超力 | 覆盖其他安全失败 | 覆盖纯超时 | 覆盖总失败 | 前一成被抽到的概率 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for k,w in windows.items():
        cov=' | '.join(f'{p:.2%}' for p in w['share'])
        print(f"| {window(k)} | {w['completed']:,} | {w['min_n']} | {cov} | {w['laws']['P_q']['top']:.2%} |")
    print()
    print('## 同等风险和失败史，超力能否重现')
    print()
    print('只用 76–84 千轮有过安全失败的初态。两侧任务、历史完成数、总失败数、安全失败数完全相同，因此历史纯超时数也相同。一侧至少一次超力，另一侧的安全失败全是其他原因。组内从风险分比值最接近 1 的一对起匹配，较大值除以较小值不超过 1.05，每窗每个初态至多用一次。差距相同时按槽号顺序取舍。配对不看后续结局。表中是两侧逐初态频率之差乘一万，每对等权。')
    print()
    print('| 训练窗（千轮） | 配对数 | 超力 | 其他安全失败 | 纯超时 | 总失败 |')
    print('|---|---:|---:|---:|---:|---:|')
    for k,w in windows.items():
        r=w['matched']['1.05']
        vals=' | '.join(cell(r,j) for j in range(4))
        print(f"| {window(k)} | {r['pairs']:,} | {vals} |")
    print()
    print('方括号为近似同时 95%% 区间。标准误按配对差的样本标准差除以配对数平方根，16 项用 Bonferroni 校正，正态临界值 %.4f。共享训练策略使不同初态也可能相关，区间只描述将配对视作独立单位时的精度。四个窗口共用训练线，不能按四次独立复现实验解释。'%(d['critical']))
    print()
    print('## 分任务与匹配宽度')
    print()
    print('下表是每万次的超力差 / 总失败差。前五列使用上述匹配，各组取自己的配对均值。最后两列是收紧或放宽匹配条件后，所有配对的平均差。')
    print()
    print('| 训练窗（千轮） | '+' | '.join(TASKS)+' | 比值 ≤1.01 | 比值 ≤1.10 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for k,w in windows.items():
        rows=w['matched']
        vals=' | '.join(diff(r['delta'][0])+' / '+diff(r['delta'][3]) for r in rows['1.05']['tasks']+[rows['1.01'],rows['1.10']])
        print(f'| {window(k)} | {vals} |')
    print()
    print('## 风险刷新和改份数，各自改变什么')
    print()
    print('criticality 分成功、安全失败、纯超时。超力和越界都进入安全失败，实际抽样分数还会把安全失败与纯超时相加。起点库的份数决定目标概率 p。抽签概率 q 一半按库内份数，一半按份数乘风险。重算风险改变 q，p 保持不变。按 p/q 校正时，单个初态每抽的期望权重贡献回到 p。把超力分数乘三重新分配额外份数时，p 和 q 一起变。这是开局层面的恒等式，不保证整套 PPO 更新无偏。')
    print()
    print('用完全相同的原库后续记录，按三张表分别加权。每格是按抽样概率 q / 按目标概率 p 折算的每万次超力频数。M 用历史成败各有的程度分配一倍额外份数，C 把其中超力分量乘三。保持策略、各初态的未来频率、窗首风险模型不变，便于看清两种改动的作用。')
    print()
    print('| 训练窗（千轮） | 原库 | 加一倍 M | 超力加权 C |')
    print('|---|---:|---:|---:|')
    for k,w in windows.items():
        law=w['laws']
        vals=' | '.join(' / '.join(scaled(law[m+'_'+v]['outcome'][0]) for v in ('q','p')) for m in 'PMC')
        print(f'| {window(k)} | {vals} |')
    print()
    print('这里没有重训风险网络，没有用评测局挑数据。配对只覆盖有可比对象的初态，仍可能有姿态等差异。观察到超力更多不代表加练就更有效，也不能推出新策略的失败次数。要判断训练效果，参见[实际训练](FORCE_RESULT_CN.md)。[逐窗汇总](riskMatch109.json)保留输入指纹、各任务配对数和抽样概率。[计算程序](risk_match.py)读取封存训练记录。')


if __name__=='__main__':
    report(Path(sys.argv[1]))
