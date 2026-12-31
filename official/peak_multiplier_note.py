"""Describe what a single earlier success with a brief force peak adds at a known start."""
from pathlib import Path
import sys,json,hashlib


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def note(root):
    j=json.loads((root/'peakMultiplier125.json').read_bytes())
    assert j['script']==sha(root/'peak_multiplier.py') and j['reference']==sha(root/'peakHistory125.json')
    d=j['result']
    a,b=j['winner']
    assert len(j['grid'])==25 and len(d['tests'])==15
    def term(t,dec=3):
        y=d['tests'][t]
        x=y['delta']
        l,u=y['interval']
        if not y['live']:
            assert abs(x)<1.e-8
            return '同一张表'
        return f'{x:+.{dec}f} [{l:+.{dec}f}, {u:+.{dec}f}]'
    names=dict(base='原关键度',any='有峰乘二',run='连续越线乘二',trained='按历史选倍率')
    print('# 一次成功中的力峰，该给下一次开局多大权重')
    print()
    print(f'在前 204,800 个初态上选择，成功但只出现孤立越线的分数乘 **{a:g}**，有连续越线的乘 **{b:g}**。另 40,960 个初态上检验。与原关键度比，每万抽多遇到的原失败为 {term("trained_base_draw",2)}，按相同步数估计原失败率的方差变化为 {term("trained_base_variance")}%（负值表示下降）。')
    print()
    print('这项检验只回答已经试过一次的初态。每次动作内每 1.25 毫秒读取一次，严格超过 50 牛记越线。历史标签来自十万轮固定策略的独立采集，后续成败来自十万到十万四千轮训练时两张卡各第一次从头开局。后续都按原来的动作末判定。')
    print()
    print('## 能找到几次复访')
    print()
    print('每个起点两张卡都要有记录，且各自从起步到记录段结束都留足 350 步。每个初态只占一份，后续取两次的平均。只记录某次是否真的失败，不把超力等同于全部失败。')
    print()
    print('| 用途 | 先前结果 | 初态数 | 第一张卡失败 | 第二张卡失败 | 复访失败率 | 平均步数 |')
    print('|---|---|---:|---:|---:|---:|---:|')
    for key,tag in [('train','选倍率'),('held','检验')]:
        s=j[key]
        assert s['n']==sum(v['n'] for v in s['counts'])==sum(s['tasks'])
        for label,item in zip(['成功无峰','成功仅孤立越线','成功有连续越线','原失败'],s['counts'],strict=True):
            n=item['n']
            f,g=item['fail']
            print(f"| {tag} | {label} | {n:,} | {f:,} | {g:,} | {(f+g)/(2*n):.3%} | {sum(item['steps'])/(2*n):.2f} |")
    print()
    print(f"用于选倍率的共同初态共 {j['train']['n']:,} 个，检验用 {j['held']['n']:,} 个。初态分开，策略序列和训练库相同。以上是各类的直接比例，含任务和原风险的构成差别。")
    print()
    print('## 怎样调整抽样')
    print()
    print('五项任务等份，每项内一半均匀抽，一半按原关键度抽。只在同任务、同原风险十分位、且原来成功的初态里调整后半份。没有峰的乘一，孤立和连续两类分别试五个倍率，然后把各组的分数总和还原到调整前。原失败的抽样概率完全不变。')
    print()
    print('下面每格表示在挑选倍率用的初态中，按相同步数估计总失败率的方差相对原关键度变化。按未舍入数值取最小值，相同则先取最靠近原权重的组合。')
    print()
    rows={(i['mult'][0],i['mult'][1]):i['objective'] for i in j['grid']}
    assert rows[a,b]==min(rows.values())
    grid=sorted({s for s,t in rows})
    print('| 孤立越线倍率 | '+' | '.join(f'连续 ×{v:g}' for v in grid)+' |')
    print('|---|---:|---:|---:|---:|---:|')
    for u in grid:
        print(f'| ×{u:g} | '+' | '.join(f'{rows[u,v]/rows[1,1]-1:+.4%}' for v in grid)+' |')
    print()
    print('## 留出初态上的抽样和还原')
    print()
    print('目标概率为 p，实际抽样概率为 q，每次失败乘 p/q 还原。表中的方差按平均成本乘以带权失败指示量的方差计算，以同样任务份额、任务内均匀抽样为一。这里没有测策略梯度方差。')
    print()
    print('| 方案 | 原失败每万抽 | 平均步数 | 原失败每百万步 | 回权失败率 | 最大回权 | 方差比 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for k,name in names.items():
        y=d['methods'][k]
        assert abs(y['share'][3]-d['methods']['base']['share'][3])<1.e-9
        print(f"| {name} | {1.e4*y['draw']:.3f} | {y['cost']:.3f} | {1.e6*y['step']:.3f} | {y['target']:.5%} | {y['qmax']:.5f} | {y['ratio']:.6f} |")
    print()
    print('| 方案 | 成功无峰份额 | 仅孤立越线份额 | 有连续越线份额 | 原失败份额 |')
    print('|---|---:|---:|---:|---:|')
    for k,name in names.items():
        print(f'| {name} | '+' | '.join(f'{x:.3%}' for x in d['methods'][k]['share'])+' |')
    print()
    print('## 直接比较')
    print()
    print('每行以前一方案减后一方案。最后一列是相对后一方案的百分比。两张卡同初态的两条记录一起计入。')
    print()
    print('| 方案差 | 每万抽失败差 | 每百万步失败差 | 等步数方差变化（%） |')
    print('|---|---:|---:|---:|')
    for i,k in [('any','base'),('run','base'),('trained','base'),('trained','any'),('trained','run')]:
        print(f'| {names[i]} 减 {names[k]} | '+' | '.join(term(i+'_'+k+'_'+v) for v in ('draw','step','variance'))+' |')
    print()
    print(f"用同一初态的配对影响量作 {d['reps']:,} 次随机正负号重抽，保留任务份额并计入两次归一化，总计 15 项的 95% 同时区间，临界倍数 {d['critical']:.5f}。不变的项单列。核对原表和固定两倍两表的点值，并用 476 次逐槽数值微分检查计算。")
    print()
    print('这些是既有复访的回算。按历史选择的倍率已固定，区间未包含重新拟合或换训练种子的波动。尚未看到有峰的场景无法靠这条规则提前识别，两卡没同时访问的初态也不在分母里。没有改策略、正式判定或训练时的抽样表。')


if __name__=='__main__':
    note(Path(sys.argv[1]))
