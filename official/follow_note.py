"""Render the adjudicated first-action panel. Never count an avoided force as a success."""
import json,sys
from pathlib import Path


def note(root):
    d=json.loads((root/'follow120formal.json').read_bytes())
    assert d['proof']['batches']==18 and d['proof']['trials']==13696
    rows=d['rows']
    first=[r for r in rows if r['tag']=='scale']
    assert len(first)==10
    assert len({r['noise'] for r in first})==2
    ctrl=[r['diff'] for r in first if r['k']!=0]
    assert len(ctrl)==8
    labels=['原样','九成','一半','零','原样重试']
    g=d['groups']
    v=g['varied']
    keys=[f'S{i:03d}' for i in d['keys'] if i not in (15,81)]
    assert len(keys)==18
    n=lambda x:x['counts'][0]
    a,b,z,j=[v[q] for q in '0234']
    assert all(sum(x['counts'])==1728 for x in v.values())
    assert all(n(x)==n(a)+x['gained']-x['lost'] for x in v.values())
    print(f"""# 只改第一步，能否把超力变成完整成功

原评测有 35 次首步超力，来自 20 个初态。先看另外有过成功的 18 个初态。按十万轮模型的六成推理噪声重试，1,728 次里原样装好 {n(a):,} 次，只把第一步的臂指令减半装好 {n(b):,} 次，首步七个臂关节给零指令装好 {n(z):,} 次。另两处反复超力的大齿轮，在原位也都找到了能完成装配的首动作。

原样的 {a['counts'][1]} 次首步超力中，减半以后 {b['first_saved']} 次最终成功，{b['first_other']} 次变成后续失败，{b['matrix'][1][1]} 次依然首步超力。也有 {b['lost']} 次原本成功的尝试改后失败。减半比完全不给臂指令多装好 {n(b)-n(z)} 次。

## 一步干预后的整局结果

每个初态用两批各 48 道。每次先算出模型限幅后的首指令，按表调整七个臂关节，夹爪照常执行。第二步起同一个冻结模型看各自的新状态，继续给动作。原样和干预逐道使用相同的高斯噪声，直到成功、触及安全线或 375 步结束。安全与成功同时出现按失败计。

| 首步臂指令 | 成功 | 成功率 | 首步超力 | 后续超力 | 越界或超速 | 纯超时 |
|---|---:|---:|---:|---:|---:|---:|""")
    for key,label in enumerate(labels):
        a0,f,o,h,t,l=v[str(key)]['counts']
        print(f'| {label} | {a0:,} | {a0/17.28:.2f}% | {f} | {l} | {o+h} | {t} |')
    print(f"""
把首步臂指令置零，{a['counts'][1]} 次原样首步超力中，{z['first_saved']} 次最后装好，{z['first_other']} 次转为其他失败，{z['matrix'][1][1]} 次仍首步超力。和原样逐道对照，所有结局合计挽回 {z['gained']} 次，丢失 {z['lost']} 次。原样重试净变化 {n(j)-n(a):+d} 次，也有 {j['flags_changed']} 次换了结局类别。

| 首步臂指令 | 原败转成 | 原成转败 | 净增 | 净增为正、零、负的初态数 |
|---|---:|---:|---:|---|""")
    for key,label in enumerate(labels[1:],1):
        t=v[str(key)]
        delta=[n(g[k][str(key)])-n(g[k]['0']) for k in keys]
        assert sum(delta)==t['gained']-t['lost']
        print(f"| {label} | {t['gained']} | {t['lost']} | {sum(delta):+d} | {sum(y>0 for y in delta)}、{delta.count(0)}、{sum(y<0 for y in delta)} |")
    print("""
## 两个原本没见过成功的大齿轮

原评测中这两处合计 9 次首步超力。先沿用上面的五种试法，每处每种有 96 次。再把范围放宽，每处用 1,024 条不同的限幅内非零首指令逐条试两次，第二轮更换仿真道和后续噪声。两次都成功只说明已复现过，不表示换任何仿真道都会成功。

| 初态 | 五种常规试法合计成功 | 扫描第一轮成功 | 第二轮成功 | 两轮都成功的指令 | 仅一轮成功 | 都没成功 |
|---|---:|---:|---:|---:|---:|---:|""")
    lines=[]
    for nm,q in [('R02','S015'),('R06','S081')]:
        t=d['grid'][q]
        m=sum(n(u) for u in g[q].values())
        assert t['n']==1024 and all(sum(w)==1024 for w in t['by_run'])
        u,r=[w[0] for w in t['by_run']]
        x,y,w=t['success']
        assert u+r==y+2*w>0 and x+y+w==1024
        print(f'| {nm} | {m}/480 | {u} | {r} | {w} | {y} | {x} |')
        wins=[l for a in rows if a['tag']=='scan' for l,c in zip(a['n'][:256] if nm=='R02' else a['n'][256:],a['code'][:256] if nm=='R02' else a['code'][256:]) if c==0]
        assert len(wins)==u+r and sum(t['after_clear'])==t['first_clear'][1]+2*t['first_clear'][2]
        lines.append(f"{nm} 的 2,048 次扫描里有 {sum(t['after_clear'])} 次第一步安全通过，最后有 {u+r} 次完成，成功用时 {min(wins)}–{max(wins)} 步。")
    print(f"""
{''.join(lines)}改变的是第一条命令，手腕和装配件起点都没动。这个结果排除了这两处“任务规则内不存在成功动作”的解释。靠额外搜索找到一条可行命令，和模型自己能否稳定选中它，是两个问题。

## 对原失败的判断

这组检查说明，有些失败可以只靠改变首步动作避免。它不排除起点接触不合理，或换道时摩擦、数值计算也能改变结果。所有初态都因出现过首步超力才入选，没测其余开局使用同一规则会丢掉多少成功，不能据此决定全库统一缩放动作。原评测没有保存首指令，本次是重新采样得到的新尝试。原成绩、训练数据、模型和判定规则保持不变。

流程短测单列，不合入上述计数。正式共 18 批、13,696 次。分两批逐道配对的八个对照中，模型起始输入摘要相同的有 {sum(int(u['inputs_equal']) for u in ctrl)} 个，干预前首指令最大绝对差为 {max(u['raw'] for u in ctrl):.4g}。复核使用 follow120formal.json、follow_replay.py、follow_check.py 和 follow_note.py。""")


if __name__=='__main__':
    note(Path(sys.argv[1]))
