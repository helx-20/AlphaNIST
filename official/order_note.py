"""User-facing solver check with denominators and evidence separate from official scores."""
import json,sys
from pathlib import Path
import numpy as np

LABELS={'n':'默认','s':'仅跳过内部传感','d':'同卡重复'}


def verify(z):
    assert z['phase']=='formal' and len(z['batches'])==40 and z['gpu'] in [0,1]
    assert list(sorted(z['records']))==sorted(k+i for k in LABELS for i in '12')
    assert len({v['log'] for v in z['records'].values()})==6
    assert len({t['source']['noise'] for t in z['batches']})==40
    p=z['panels']
    for k in LABELS:
        v=p[k]
        m=np.asarray(v['table'])
        assert m.shape==(5,5) and m.sum()==v['n']==102400 and m.min()>=0
        assert m[1:,0].sum()+m[0,1:].sum()==v['flip']==v['flips']['n']
        assert m[1:,1:].sum()==v['both']
        assert m[1:,1:].sum()-np.trace(m[1:,1:])==v['type']
        assert m[1,:].sum()==v['peak'][0][1] and m[:,1].sum()==v['peak'][1][1]
        assert v['peak'][0][2]>50 and v['peak'][1][2]>50
        for q in (v,v['flips']):
            assert q['same']+q['before']+q['action']==q['n']
            assert q['same']==q['bins']['early'][0] and q['large']<=q['force']
        assert v['flips']['same']==0
        for tag in ('flip','same','before','n','initial','force','duration','type','large'):
            assert v[tag]==sum(t[tag] for t in v['tasks'])
    for k,u in z['effect'].items():
        new,old=k.split('_')
        a=u['flip']
        assert a['old']==p[old]['flip']==a['both']+a['fixed']
        assert a['new']==p[new]['flip']==a['both']+a['added']
        assert a['added']-a['fixed']==a['delta']
    return p


def render(z):
    p=verify(z)
    print('# 固定计算顺序后，从头跑两次的成败还会变吗')
    print()
    print(f"三种条件下，五库各比 102,400 对。两次一成一败的有 **默认 {p['n']['flip']} 对，只跳过内部传感 {p['s']['flip']} 对，要求同卡重复 {p['d']['flip']} 对**。每一遍从全新进程开始。模型为按上次成败调整重开时点的十万轮版本，推理噪声六成。")
    print()
    x=p['d']
    if x['same']==102400 and x['initial']==x['initial_obs_change']==0:
        print('开启同卡重复后，这两次在首次结束以前，所记的起始观测、位置和姿态、关节速率、接触力、执行动作和终止结果全部对齐。可用作复查个案的参照。这次检查没有覆盖另一台机器，也没有覆盖不同的前一局。')
    elif x['flip']==0:
        print('同卡重复条件下，两遍的成败标签都一样。还要看起始状态、执行动作、接触读数与结束时间，才能判断哪些细节仍会变。')
    else:
        print('同卡重复条件下，两次仍有成败分歧。不能用求解器的选项来保证策略、观测、重置和仿真串在一起也能复现。')
    print()
    print('## 分歧有多大')
    print()
    print('|条件|第一遍失败|第二遍失败|都失败|一成一败|均失败但类型变|结束步不同|')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for k,name in LABELS.items():
        t=p[k]
        m=np.asarray(t['table'])
        print(f"|{name}|{m[1:,:].sum()}|{m[:,1:].sum()}|{t['both']}|{t['flip']}|{t['type']}|{t['duration']:,}|")
    print()
    print('首列到末列并非互斥。失败类型分超力、越界、关节超速、纯超时。下面只看同一试次在各条件下是否一成一败，保留前后都出现分歧的交集。')
    print()
    print('|从哪组到哪组|两组均分歧|原有分歧消失|新增分歧|净增分歧|')
    print('|---|---:|---:|---:|---:|')
    for k in ['s_n','d_s','d_n']:
        a,b=k.split('_')
        t=z['effect'][k]['flip']
        print(f"|{LABELS[b]}到{LABELS[a]}|{t['both']}|{t['fixed']}|{t['added']}|{t['delta']:+d}|")
    print()
    print('求解器要求同卡重复时会自动跳过 MuJoCo 内部传感计算。因此看固定计算顺序的影响，应主要看第二行。这个开关会同时影响碰撞排序和求解器，不能把差异全归给某一个步骤。')
    print()
    print('## 两遍从哪里开始不同')
    print()
    print('|条件|起始观测不同的批数|首动作不同的试次|先见读数差|先见动作差或同一步|全程一致|')
    print('|---|---:|---:|---:|---:|---:|')
    for k,name in LABELS.items():
        v=p[k]
        print(f"|{name}|{v['initial_obs_change']}/40|{v['bins']['command'][1]:,}|{v['before']:,}|{v['action']:,}|{v['same']:,}|")
    print()
    print('起始观测比整批原始字节。末三列只比双方都活着的时段，逐步先比已执行的八维动作，再比动作后的位姿、关节速率和接触力。数值有差即计入，末三列合计 102,400。全程一致只指这些记录。')
    print()
    print('|仅一成一败的试次|总数|读数先变|动作先变或同一步|首步已有差异|前八步已有差异|接触力差超过 5 牛|')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for k,name in LABELS.items():
        v=p[k]['flips']
        b=v['bins']['early']
        print(f"|{name}|{v['n']}|{v['before']}|{v['action']}|{b[1]}|{b[1]+b[2]}|{v['large']}|")
    print()
    print('## 接触力是否还在参与判定')
    print()
    print('|条件|峰值超过 5 牛的次数|超过 50 牛的次数|一对中至少一次受力读数不同|相同步的力差超过 5 牛|')
    print('|---|---:|---:|---:|---:|')
    for k,name in LABELS.items():
        v=p[k]
        a,b=v['peak'][0],v['peak'][1]
        print(f"|{name}|{a[0]:,} / {b[0]:,}|{a[1]} / {b[1]}|{v['force']:,}|{v['large']:,}|")
    print()
    print('斜线左、右为两次新启动。两次均由实际接触力、位姿和关节读数复核终止标志。内部传感设置来自求解器，任务仍在读取接触力。每次都核对网格、求解器模式、传感标志、初态编号、仿真道和噪声摘要。')
    print()
    print('此前 456 对的两遍在同一进程中，复位前经历的动作不同。这里从全新进程启动，并且每批只跑一遍，不能把两种设计的差额全归给上一次复位。**重复性和实物保真度需要分开验。** 保持同一结果也可能是重复了同一种误差。')
    print()
    print('复核入口为 order_probe.py、order_review.py、order_note.py。order120formal.json 保留六份记录及日志摘要、每批输入摘要、全体和按任务的交叉表。没有调整原评测成绩、判据或训练配置。')


if __name__=='__main__':
    render(json.loads((Path(sys.argv[1])/'order120formal.json').read_bytes()))
