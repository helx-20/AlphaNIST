"""Bound the allowed number of failures without recoding any outcome."""
from pathlib import Path
from hashlib import sha256
import json,sys
from collections import Counter


def verify(root):
    def load(name):
        return json.loads((root/(name+'.json')).read_bytes())
    count=load('caseCount119')
    trials=load('caseControls119')
    cohort=load('caseLinked119')
    joint=load('caseJoint119')
    gate=load('caseGate119')
    assert sha256((root/'caseCount119.json').read_bytes()).hexdigest()=='fe5153ee76abb24d9102a4d85d96bc18a26aac6f9d26b86f34ee5f03fc090f4f'
    assert sha256((root/'caseJoint119.json').read_bytes()).hexdigest()==cohort['proof']['caseJoint119.json']
    y=gate['evaluation']['rows']['total']['n']
    assert y==[37530,102400,35,20,396,37481,13]
    n,miss=y[1],y[4]
    bad=[r for r in count['detail'] if r['witness']==4]
    assert count['total']['n']==miss and count['total']['witness'][0]==292
    assert len(bad)==37 and Counter(r['code'] for r in bad)=={1:9,2:28}
    gears=[r for r in bad if r['rare'] in (2,6)]
    assert len(gears)==9 and all(r['length']==r['code']==1 for r in gears)
    assert sum(r['rare']==8 for r in bad)==4
    for k in ('R02','R06'):
        for i,a in enumerate(trials['rows'][k]['controls']):
            assert all(f[2 if i%2==0 else 4]==1 for f in a['flags']) and set(a['n'])=={1}
    picked=[]
    for key,x in cohort['rows'].items():
        if x['flags'][1][4] and x['flags'][3][4]:
            assert x['task']==0 and max(x['n'])<=2 and not any(x['won'])
            picked.append(joint['rows'][key])
    assert len(picked)==10 and sum(sum(w[0] for w in v) for r in picked for v in r['events'].values())==43081
    return n,miss


def show(root):
    n,miss=verify(root)
    budget=n//1000
    pct=lambda j:100*(n-j)/n
    assert (n-budget)*1000>=999*n>(n-budget-1)*1000
    print('# 要到 99.9%，还需检验仿真平台的保真度')
    print('\n**接近 99.9% 时，训练效果和仿真保真度都要查。** 如果复位时零件已互相挤压，策略来不及纠正就被判失败，再增加训练轮次也可能消不掉这部分失败。反过来，如果仿真漏掉真实接触，测到的成功率也可能偏高。两种情况都会影响我们判断策略有没有进步。')
    print('\n## 多大的平台误差会挡住目标')
    print(f'\n固定这 {n:,} 次评测，99.9% 最多容许 **{budget} 次**失败。假设其中有 B 次在所有允许的策略下都必然因为平台原因失败，成功率上限就是 1 − B / {n:,}。B 至少为 {budget+1} 时，即使其他试次全部成功，这一批也达不到 99.9%。如果 B 小于 103，平台问题仍会占用一部分容错空间。')
    print('\n这个条件要求任何允许的策略都无法避开。当前模型一直失败、不同模型都失败、保持手臂不动也失败，都还不足以证明这个条件。这里讨论的是这批固定试次。推到其他初态或实机需要另行验证。')
    print('\n## 现有证据离上限有多远')
    print('\n十万轮按上次成败调整回退距离的模型，在六成推理噪声下成功 102,004 次。两处大齿轮贡献 9 次失败，占目标允许失败次数的 8.8%。这两个初态合计在 729 条原始评测记录中都首步超力。隔离对照中，原臂位 18 次均超力，抬离后 18 次均成功，放回后 18 次均超力。18 是两种夹爪指令的诊断次数。')
    print('\n下表只作假设测算。分母不变，假设指定失败全部转成成功，且没有新增失败。各行都从同一个原始结果出发。')
    print('\n|假设处理范围|转成功|剩余失败|成功率|达到 99.9% 还需救回|')
    print('|---|---:|---:|---:|---:|')
    for label,m in [('原始记录',0),('两处齿轮首步超力',9),('再含一处移臂后未再早期越界的齿轮',13),('11 个尚未发现成功记录的初态',37)]:
        left=miss-m
        print(f"|{label}|{m}|{left}|{pct(left):.4f}%|{max(0,left-budget)}|")
    print('\n现有证据支持复查复位和接触。尚未证明平台本身把成功率封在 99.9% 以下。即使最后一行全部修好，还需减少 257 次失败。原来有 292 次失败，在相同模型和噪声下，同一个初态的另一次尝试能够成功。策略稳定性仍有改进空间。')
    print('\n## 为什么也会影响训练')
    print('\n训练库里也发现 10 个大齿轮初态，只在对照中移开手臂就在两步内判成功，三组仿真训练记录合计 43,081 局全败。按风险多抽时，这类起点可能反复出现，让模型花时间处理复位造成的困难。实际梯度影响还取决于采样权重、优势及各步梯度。另有一些起点虽发生接触，策略仍能顺利装好，不能直接删掉接触样本。')
    print('\n## 怎样把三种原因分开')
    print('\n1. **初态生成。** 复位后、动作前检查局部相交深度，做毫米级位置变化的成对对照，固定物体、夹距、手腕朝向和指令。若小修正即可改变结果，说明复位精度值得优先排查。')
    print('\n2. **物理计算。** 保持同一局部状态和动作，交换并行环境位置，核对首个接触峰和判定。重复结果不一致提示数值敏感。重复结果一致也不能证明模拟力值符合实物。')
    print('\n3. **任务判据。** 工件越过任务边界时可能还在桌面范围内。边界定义、接触阈值是否符合实际要求，需要与任务规范及实测相核。真实装配上的偏差需要相同姿态下的实机接触记录才能量化。')
    print('\n以上诊断不更改原始训练库、训练设置、评测分母或安全阈值。后续长训继续使用原始评测。')
    print('\n[初态检查与抽查点](CASE_ACCEPT_CN.md) · [训练影响与逐例结论](CASE_FINDINGS_CN.md) · [原始评测](CASE_ORIGINAL_CN.md) · [移臂对照](caseControls119.json) · [试次明细](caseCount119.json)')


if __name__=='__main__':
    show(Path(sys.argv[1]))
