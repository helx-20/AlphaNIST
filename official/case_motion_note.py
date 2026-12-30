"""Summarize the orthogonal arm and finger controls with separate trial, slot, and step denominators."""
from pathlib import Path
import sys,numpy as np,json,hashlib
from collections import Counter


def file(root,name):
    return json.loads((root/name).read_bytes())


def interval(rows,key):
    z=[r[key] for r in rows]
    return str(min(z)) if min(z)==max(z) else f'{min(z)}–{max(z)}'


def render(root):
    d=file(root,'caseEdge119.json')
    m=file(root,'caseMotion119.json')
    t=file(root,'caseMotion119exposure.json')
    assert d['motion']==hashlib.sha256((root/'caseMotion119.json').read_bytes()).hexdigest()
    assert t['mask']==m['training']['mask'] and t['counts']==m['training']['total']['bins']
    assert m['steps']==24 and d['modes']==['open_saved','open_raised','close_saved','close_raised']
    data=t['rows']
    rows=d['rows']
    assert len(rows)==42 and Counter(q['replay'] for q in rows)=={0:3,2:38,4:1}
    assert sum(q['n']<=24 for q in rows)==33 and not any(m['evaluation']['total']['initial'])
    groups={k:[a for a in rows if a['rare']==k] for k in [1,4,5,8,9,10,11,12,13]}
    a=[r for k in [1,4,5,9,10,11,13] for r in groups[k]]
    b=groups[8]
    c=groups[12]
    other=[r for r in rows if r['rare'] is None]
    assert [len(x) for x in (a,b,c,other)]==[23,4,1,14]
    assert all(x['witness']==4 for x in a+b+c) and all(x['witness']<4 for x in other)
    modes=d['modes']
    saved=modes[::2]
    raised=modes[1::2]
    def extract(g,keys):
        return [r[k] for r in g for k in keys]
    u=extract(a,modes)
    assert len(u)==92 and all(v['side']==['x-'] and v['table_margin']>149 for v in u)
    assert min(v['n'] for v in u)==9 and max(v['n'] for v in u)==17
    assert all(v['first_xy']<.01 for v in u)
    radius=max(r['pose']['radius'] for r in a)
    assert radius<64
    assert all(v['first_move']>=3 and v['first_move']<=6 for v in u)
    assert all(v['side']==['y-'] and 57<v['first_xy']<67 for v in extract(b,saved+['policy']))
    assert all(not v['side'] and v['first_xy']<.01 and v['n']==24 for v in extract(b,raised))
    assert all(abs(r['pose']['pads']['held'][0]-3.3637444)<1e-6 for r in b)
    assert (c[0]['case'],c[0]['n'],c[0]['policy']['n'])==(179,168,202)
    assert all(v['n']==24 and not v['side'] for v in extract(c,modes))
    assert all(v['side']==['x-'] for v in extract(a+c,['policy']))
    assert sum(all(r[k]['side'] for k in modes) for r in rows)==23
    assert m['evaluation']['total']['bins'][-1]==23
    assert np.allclose(m['evaluation']['orig_oob']['oob'],[31,24,27,23])
    assert data['all4']['slots']==81 and data['all4_lost']['slots']==53
    assert data['all4']['A']['normal']['won']==30 and data['all4_won']['A']['normal']['won']==27
    assert data['all4_lost']['A']['normal']['finish']-data['all4_lost']['A']['normal']['fail']==4
    assert data['all4_lost']['A']['normal']['won']==3
    print('# 十万轮剩余失败核查（五）越界时工件还在桌面范围内吗')
    print('\n十万轮动态组在六成推理噪声下有 42 次工件越界。**23 次在不使用策略、甚至移开手臂后仍会越过任务规定的 x 线，这时工件还在桌面投影内。另有 4 次来自同一处大齿轮，移开手臂后早期越界消失。** 这两类需要分开处理。')
    print('\n## 工件越界的三条轨迹')
    print('\n![三条轨迹与四个对照](caseEdge119.png)')
    print('\n五库 102,400 次原始开局全部保留。按原模型和噪声补录，原来 42 次越界中，38 次仍越界，3 次改成成功，1 次超时。原件只记录结局、步数和起点等信息。图中曲线来自补录或对照，不能当成原件没记录的运动过程。')
    print('\n取保存的手臂关节角和移开的关节角各一组，分别松爪和合爪。四种对照中七个手臂关节的目标增量始终为零，首次终止即停止计入，最多 24 步。初始工件与固定座相同，关节目标不动仍允许接触、重力和控制器作用。')
    print('\n1. **七个起点，23 次越过 x 下限。** 初始工件速度为零，第一步水平位移不足 0.01 毫米，第 3–6 步首次离开起点水平位置 1 毫米以上。四种对照共 92 次都在第 9–17 步越过 x＝0。任务按工件根点判定，桌面碰撞盒则从 x＝−282.4 毫米开始。越界当刻，根点到最近桌沿的水平余量仍超过 149 毫米，这七件工件的碰撞网格离根点最远不足 64 毫米。整个工件的投影还在桌面内，不能据此说掉下桌，也不能据此取消任务的工作区限制。')
    print('\n2. **大齿轮 R08，4 次从侧面离开。** 初态左指垫和齿轮的碰撞表面已有 3.364 毫米相交。保留手臂位置时，松爪和合爪合计八次，首步水平位移 57–67 毫米，全部越过 y＝−675 毫米。移开手臂，八次首步水平位移都不足 0.01 毫米，24 步内均未越界。这个对照支持优先检查手臂复位，尚不能单独锁定哪个接触点施力。')
    print('\n3. **圆杆 R12，1 次后段越界。** 原件第 168 步越界，补录第 202 步越界。四个对照只看到第 24 步，此时都在范围内，无法判断后面是否需要策略介入。其余 14 次越界的起点都有成功记录，不能从一次越界断定初态有错。')
    print('\n## 同一起点逐项对照')
    print('\n下表列所有尚未找到成功记录的越界起点。原记录和补录列终止步，四个对照列首次越界步。横线表示在观察期没有越界。原件没有记越界方向，方向取自补录。')
    print('\n|起点|原次数|原记录|补录|方向|原位松爪|原位合爪|移臂松爪|移臂合爪|\n|---|---|---|---|---|---|---|---|---|')
    for key,row in groups.items():
        pairs=[interval(extract(row,[k]),'n') if all(a[k]['side'] for a in row) else '—' for k in saved+raised]
        side='负 y' if key==8 else '负 x'
        print(f"|R{key:02d}|{len(row)}|{interval(row,'n')}|{interval(extract(row,['policy']),'n')}|{side}|"+'|'.join(pairs)+'|')
    print('\n## 同类情况在训练里有多重')
    print('\n独立检查训练库 262,144 个初态，有 81 个在四种对照中都越界。按第 7.6 万至 8.4 万轮的历史分，有 53 个当时全败、28 个成功过。下面按第 8.4 万到 10 万轮的实际记录汇总。每组 4,194,304,000 步，分母各用本组的全部失败次数、仿真步数、失败末步权重。')
    print('\n|方式|历史|初态|续训成功初态|续训失败次数|占失败|占步数|占失败末步权重|\n|---|---|---|---|---|---|---|---|')
    for code,label in [('P','原库'),('D','加七倍从头'),('A','加七倍动态')]:
        ref=data['total'][code]['both']
        assert ref['steps']==4194304000
        for key,hist in [('all4_lost','全败'),('all4_won','曾成功')]:
            item=data[key]
            q=item[code]['both']
            frac=lambda field:q[field]*100/ref[field]
            print(f"|{label}|{hist}|{item['slots']}|{q['won']}|{q['fail']:,}|{frac('fail'):.2f}%|{frac('steps'):.4f}%|{frac('terminal_weight'):.4f}%|")
    print('\n原库组也会按风险重采样。53 个历史全败的初态由此占到原库组失败次数的 17.32%，每次很短，占总步数仅 0.0849%。按同一初态的成败分歧加份后，它们没有获得额外份数。动态组里，它们占失败次数的 0.51%、占失败末步权重的 0.0807%。')
    print('\n在动态组中，四种对照均越界的 81 个起点有 30 个从头开局成功过，含 3 个历史上全败的起点。后者从头开局 10,127 次中只成功 4 次，重开 6,792 次中没有成功。曾成功的 28 个初态却贡献了动态组 1.4973% 的失败末步权重，值得优先看其后续动作。上述失败包含其他失败类型，不等于全部由越界造成，更不能换算成梯度方差。机械诊断只能作为复查线索。')
    print('\n[控制步检查](caseMotion119.json) · [逐例位置与初态几何](caseEdge119.json) · [训练占比](caseMotion119exposure.json) · [坐标与桌面复算](case_edge.py) · [训练库独立汇总](case_motion_join.py)')


if __name__=='__main__':
    render(Path(sys.argv[1]))
