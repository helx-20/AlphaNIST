"""Plain-language description with controls, counterexamples and direct counts of training exposure."""
from pathlib import Path
import sys,hashlib,json
import numpy as np

PINS={'releaseSet120':'c3372a10','releasePath120':'27fe5444','releaseConfirm120':'3847537a','releaseTrain120':'0aa00e7d'}
LABELS=['正常幅度补录','新噪声第一遍','新噪声第二遍','首指令减半','原位松爪','抬臂松爪','原位合爪','抬臂合爪']


def compare(root):
    xs=[]
    for k,h in PINS.items():
        b=(root/(k+'.json')).read_bytes()
        assert hashlib.sha256(b).hexdigest()[:8]==h
        xs.append(json.loads(b))
    a,p,c,u=xs
    assert a['mask']==u['mask']
    assert (a['mm'],a['steps'])==(.02,2)
    assert a['evaluation']['force']['out']==[3,8,0,0,0]
    assert a['evaluation']['force']['old_force_same']==8
    assert a['train']['force']['n']==u['rows']['force']['slots']==19
    assert a['evaluation']['drop']['n']==36298 and a['evaluation']['drop']['out'][0]==36122
    assert a['evaluation']['oob']['out']==[0,0,21,0,0]
    for i in [1,2,3,4]:
        pack=[r for r in c['records'] if r['index']==i]
        assert len(pack)==[6,2,1,2][i-1]
        assert all(v['pair']>50 for t in pack for v in t['arms'])
        assert all((t['reference']==1)==(i in (1,4)) for t in pack)
        if i in (1,4):
            q=8 if i==1 else 3
            assert all(t['step']==q for t in pack)
            assert all(v['step']==q and v['pair']>50. for t in pack for v in t['arms']+t['direct'])
        if i==4:
            assert all(52.52<v['pair']<52.53 for t in pack for v in t['arms']+t['direct'])
    assert (len(p['records']),len(p['paths']))==(12,8)
    for r in p['records']:
        assert len(r['results'])==8 and r['initial'] in [55,123,301]
        assert max(max(t['dz'],t['xy']) for t in r['results'].values())<.001
    return a,p,c,u['rows']


def span(data,key):
    v=[x[key] for x in data]
    return f'{min(v):.2f}–{max(v):.2f}'


def note(root):
    a,p,c,train=compare(root)
    print('# 圆杆没有被抓住，落下后反复超力')
    print()
    print('**夹爪离抓取点很近，也可能没有夹住零件。** 在曾经装好过、最近又反复失败的圆杆里，55 号起点距抓取点约 4.5 毫米。圆杆从距桌面 37 厘米处落下。前 6 步圆杆下落约 284 毫米，与手的距离拉到约 20 厘米。到第 8 步，无论让模型操作，还是把手移开，接触力都超过 50 牛。')
    print()
    print('同一初态在十万轮六成噪声原评测中占 6 次失败，编号 F012、013、040、049、061、073，全部第 8 步超力。原件只支持时点和结局。下面的轨迹、力值来自补录或对照，不能转算成原件的力值。')
    print()
    print('## 把手移开，圆杆还会超力吗')
    print()
    print('![圆杆从起点到第八步的轨迹与接触力](release120.png)')
    print()
    print('|条件|记录数|第 8 步超力|第 6 步手到抓取点（毫米）|第 8 步受力（牛）|')
    print('|---|---:|---:|---:|---:|')
    for key,label in zip(p['paths'],LABELS,strict=True):
        r=[x['results'][key] for x in p['records'] if x['initial']==55]
        assert len(r)==6 and all(x['until']==6 and x['hit_step']==8 for x in r)
        print(f"|{label}|6|6|{span(r,'pre_mm')}|{span(r,'peak')}|")
    print()
    print('八组共 48 条。复位时先把手臂移开的 12 条也在第 8 步超力，说明不需要手臂主动推压就能出现这一结果。还有一种可能是模型有机会及时接住圆杆，这些对照没有排除。两次新噪声补录共用同一份随机数，首指令减半只改第一步的七个手臂增量。无策略对照从原关节角或抬臂角开始，保持手臂目标不动，分别松爪和合爪，至首次终止或第 24 步。')
    print()
    print('## 其余两处圆杆也下落，结局不同')
    print()
    print('|初态|原试次|初始离桌高度（毫米）|自由落体对齐至|手到抓取点（毫米）|原件结局|')
    print('|---|---:|---:|---:|---:|---|')
    for k,label in zip((55,123,301),('6 次超力','1 次超力、1 次超时','4 次超时')):
        rows=[x for x in p['records'] if x['initial']==k]
        mode=[r['results'][m] for r in rows for m in p['paths'][:4]]
        assert len({t['until'] for t in mode})==1
        print(f"|{k}|{len(rows)}|{rows[0]['height']:.1f}|第 {mode[0]['until']} 步|{span(mode,'pre_mm')}|{label}|")
    print()
    print('高度取圆杆碰撞网格最低点距桌面碰撞盒顶面的距离。距离列是模型操作四套记录在左列所示时刻的手到抓取点距离。每步为 40 毫秒。用重力加速度 9.81 米每二次方秒、每控制步 32 个仿真小步、先更新速度后更新位置的自由落体作参照。三处初态工件速度均为零。在预测碰到桌面前的所有完整步，三处共 96 条记录的高度误差和水平移动都小于 0.001 毫米。无法仅从根点轨迹确定每个接触点。')
    print()
    print('## 全库里有多少，模型还能不能救')
    print()
    print('用已有四种无策略对照筛查全库。每条都要保留前两步，且两步的水平位移和相对自由落体的竖直误差各不超过 0.02 毫米。再看是否四条都在 24 步内超力或都越界。先从个案发现，再查全库，属于探索性筛查。')
    print()
    print('|四种对照的情况|训练初态|评测试次|涉及评测初态|原模型成功|原模型失败|')
    print('|---|---:|---:|---:|---:|---:|')
    for k,label in [('too_short','至少一条不足两步'),('not_drop','步数够，未同时符合下落条件'),('force','先下落，四条都超力'),('oob','先下落，四条都越界'),('neither','先下落，其他结果'),('total','合计')]:
        ev=a['evaluation'][k]
        print(f"|{label}|{a['train'][k]['n']:,}|{ev['n']:,}|{ev['slots']:,}|{ev['out'][0]:,}|{ev['n']-ev['out'][0]:,}|")
    print()
    print('两库都没有同时满足四条全超力和四条全越界的记录。同一评测初态可以分到不同行，初态数不能纵向相加。36,298 次符合下落条件的评测中仍有 36,122 次成功。此前查到工件下落后越界的 23 次中，21 次也通过更严格的两整步筛查。')
    print()
    print('**四条都超力的 11 次评测只涉及四个初态。** 其中 6 次圆杆和 2 次接头的原件也在同一步超力。接头 F332、383 的 16 条补录和对照均在第 3 步触发，约 52.52 牛。另两次大齿轮和一次接头在原件里成功。不能把四条都超力当成删除规则。')
    print()
    print('## 训练中占多大比重')
    print()
    print('训练库的 19 个对应初态和评测的四个初态都标为接近抓住。训练库中有 13 个大齿轮、1 个 16 毫米销、2 个圆杆、3 个接头。这个标签只描述夹爪与抓取位置接近，不能据此要求开局已经夹牢。以下用 84,000 至 100,000 轮日志，按原初态合计从头开局和中途重开。')
    print()
    print('|方式|从头成功过的初态|完成次数|失败次数|占该组失败|占仿真步数|占失败末步权重|')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for name,title in [('P','原库'),('D','加七倍从头'),('A','加七倍动态重开')]:
        u=train['force'][name]
        r=u['both']
        tot=train['total'][name]['both']
        assert tot['steps']==4194304000
        print(f"|{title}|{u['normal']['won']} / 19|{r['finish']:,}|{r['fail']:,}|{100*r['fail']/tot['fail']:.3f}%|{100*r['steps']/tot['steps']:.4f}%|{100*r['terminal_weight']/tot['terminal_weight']:.3f}%|")
    print()
    print('训练记录只说明这 19 个起点实际用了多少次，不能把它们的失败都归为下落超力。末步权重也不能折算成梯度方差。结论限于当前仿真、三种训练方法和这组控制条件。保留全部训练初态和官方计分。')
    print()
    print('复算依据包括[圆杆轨迹](releasePath120.json)、[四组对照筛查](releaseSet120.json)、[11 次逐试次对比](releaseConfirm120.json)、[训练来源](releaseTrain120.json)和[边界测试](test_release_set.py)。')


if __name__=='__main__':
    note(Path(sys.argv[1]))
