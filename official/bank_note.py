"""User-facing solver check with denominators and evidence separate from official scores."""
import json,sys
from pathlib import Path
import numpy as np

LABELS={'n':'默认','s':'仅跳过内部传感','d':'求解器重复'}


def verify(z):
    assert z['phase']=='formal' and len(z['batches'])==40 and z['boards']==[1,2,3,4,5]
    assert list(sorted(z['records']))==sorted(k+i for k in LABELS for i in '12')
    parts=[s for r in z['records'].values() for s in r['parts']]
    assert len(parts)==len({s['log'] for s in parts})==30
    for t in z['records'].values():
        assert [p['ordinal'] for p in t['parts']]==z['boards']
        assert [p['seed'] for p in t['parts']]==[8741,2454000,2454100,2454200,2454300]
        assert all(p['device']=='NVIDIA GeForce RTX 4090'+(' D' if i else '') for i,p in enumerate(t['parts']))
        assert all(p['engine']==t['engine'] for p in t['parts'])
    assert len({t['source']['noise'] for t in z['batches']})==40
    assert len({t['paired']['digest'] for t in z['batches']})==40
    for j,r in enumerate(z['batches']):
        assert r['paired']['prior_match']==(j<8)
        assert len(r['paired']['steps'])==15 and min(r['paired']['steps'].values())>=2560
        assert set(r['first'].values())=={r['source']['first']}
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


def outcome(r,p):
    from hashlib import sha256
    file=r/'band120formal.json'
    proof=json.loads((r/'bandOut120formal.json').read_bytes())
    assert proof['source']==sha256(file.read_bytes()).hexdigest()
    assert proof['phase']=='formal' and proof['n']==102400
    stat=proof['stats']
    items=stat['items']
    assert (stat['family'],stat['reps'],stat['seed'],stat['slots'])==(12,5000,120831,37530)
    stages=proof['stages']
    for k,t in stages.items():
        assert t['table']==p[k]['table']
        a,b,c,e=t['counts']
        assert a+b+c==102400 and e==p[k]['flip'] and a==sum(t['success'])/2
        assert np.array_equal(np.sum(t['task'],0),t['counts'])
    pairs=proof['pairs']
    for k,t in pairs.items():
        assert t['rescued']-t['lost']==t['net'][0]
        assert np.array_equal(np.subtract(stages[k[0]]['counts'],stages[k[1]]['counts']),t['net'])
        assert np.array_equal(np.sum(t['by_task'],0),t['net']) and np.array_equal(np.sum(t['by_bank'],0),t['net'])
        for i,m in enumerate(proof['metrics']):
            assert abs(items[k+'_'+m]['pp']-t['net'][i]/1024)<1.e-12
    def rate(k):
        return stages[k]['counts'][0]/1024
    verdict={'positive':'在本次初态重抽下，成功率上升。','negative':'在本次初态重抽下，成功率下降。',
             'unresolved':'成功率差的同时区间跨过零。','undefined':'这批结果无法估计成功率差的不确定性。'}
    print('## 成功率改变了多少')
    print()
    print(f"同一份策略，默认成功率 **{rate('n'):.4f}%**，求解器重复 **{rate('d'):.4f}%**，相差 **{items['dn_success']['pp']:+.4f} 个百分点**。"+verdict[items['dn_success']['direction']]+'只改诊断进程的求解选项，工件和底座摩擦都保持 0.75。')
    print()
    print('|条件|首遍成功|次遍成功|平均成功率|平均安全失败|平均纯超时|')
    print('|---|---:|---:|---:|---:|---:|')
    for k,t in LABELS.items():
        a,b=stages[k]['success']
        _,s,o,_=stages[k]['counts']
        print(f'|{t}|{a:,}|{b:,}|{rate(k):.4f}%|{s:,.1f}|{o:,.1f}|')
    print()
    print('每种设置各自的观测决定下一步动作，使用相同的初态、道号和标准高斯噪声。第一组保留默认行为，第二组仅跳过 MuJoCo 内部传感阶段，第三组还启用求解器重复。三组都读取任务的接触力。每遍单独跑 102,400 局，表中半局来自两遍平均。')
    print()
    labels={'sn':'仅跳过内部传感 − 默认','ds':'求解器重复 − 仅跳过内部传感','dn':'求解器重复 − 默认'}
    print('|比较|原败转胜|原胜转败|净增成功|安全失败变化|超时变化|')
    print('|---|---:|---:|---:|---:|---:|')
    for k,t in labels.items():
        u=pairs[k]
        d,s,o,_=u['net']
        print(f"|{t}|{u['rescued']:.2f}|{u['lost']:.2f}|{d:+.1f}|{s:+.1f}|{o:+.1f}|")
    print()
    print('各取一遍形成四种配对，在同一试次上比较，再把四个转变数取均值。净数还可由上表两遍均值直接相减核对。四种配对共享试次，不扩大样本量。')
    print()
    print('## 同一库内是否也有变化')
    print()
    print('五库分开运行。第一库使用短测的 RTX 4090，另四库各用一张 RTX 4090 D。各库内的六个进程都固定在同一张卡上，依次默认、跳过内部传感、求解器重复，再按相反顺序各跑一次。每库六遍共用相同的 20,480 个试次做组内比较，五库合计 102,400 个。库与设备绑定，不能拿不同库的差值估算换卡的效果。')
    print()
    print('|库序|默认分歧|跳过内部分歧|求解器重复分歧|求解器重复减默认成功|减仅跳过内部传感成功|')
    print('|---|---:|---:|---:|---:|---:|')
    for i in range(5):
        a,b,c=[p[k]['by_bank'][i]['flip'] for k in 'nsd']
        assert c-a==pairs['dn']['by_bank'][i][3] and c-b==pairs['ds']['by_bank'][i][3]
        assert all(p[k]['by_bank'][i]['n']==20480 for k in 'nsd')
        print(f"|第 {i+1} 库|{a}|{b}|{c}|{pairs['dn']['by_bank'][i][0]:+.1f}|{pairs['ds']['by_bank'][i][0]:+.1f}|")
    print()
    print('## 配对区间')
    print()
    print('|比较|指标|差值（百分点）|95% 同时区间|')
    print('|---|---|---:|---:|')
    for k,t in labels.items():
        for code,metric in zip(proof['metrics'],['成功','安全失败','纯超时','两遍一成一败'],strict=True):
            row=items[k+'_'+code]
            ci=row['joint']
            z='抽样无波动' if ci is None else f'[{ci[0]:+.4f}, {ci[1]:+.4f}]'
            print(f"|{t}|{metric}|{row['pp']:+.4f}|{z}|")
    print()
    print(f"两次结果取平均，分歧项取同一组两遍的成败是否相反。五库内按任务分层，同一初态的所有试次一起重抽，37,530 个初态，5,000 次，种子 120831。12 项按最大标准化偏差取同时区间，临界值 {stat['critical']:.5f}。只反映这批初态抽样的波动，不能替代独立重训和实机验证。")
    print()


def render(z):
    p=verify(z)
    print('# 打开求解器的重复选项后，五库成败还会变吗')
    print()
    print(f"原本打算同时固定碰撞和求解顺序。联合开关在建场时超过 20 位编号可表示的容量，不能在原规模运行。下列三组的碰撞检测都沿用默认顺序，预留 9,000 万个候选位置和 500 万个输出位置。三种条件下，五库各比 102,400 对。两次一成一败的有 **默认 {p['n']['flip']} 对，只跳过内部传感 {p['s']['flip']} 对，要求求解器重复 {p['d']['flip']} 对**。每一遍从全新进程开始。模型为按上次成败调整重开时点的十万轮版本，推理噪声六成。")
    print()
    x=p['d']
    if x['same']==102400 and x['initial']==x['initial_obs_change']==0:
        print('开启求解器重复后，这两次在首次结束以前，所记的起始观测、位置和姿态、关节速率、接触力、执行动作和终止结果全部对齐。可用作复查个案的参照。本次未在不同机器上重复同一试次，也未干预前一局。')
    elif x['flip']==0:
        print('求解器重复条件下，两遍的成败标签都一样。还要看起始状态、执行动作、接触读数与结束时间，才能判断哪些细节仍会变。')
    else:
        print('求解器重复条件下，两次仍有成败分歧。不能用求解器的选项来保证策略、观测、重置和仿真串在一起也能复现。')
    print()
    n=p['n']
    if n['flip']>x['flip'] and 2*n['both']+n['flip']==2*x['both']+x['flip']:
        print(f"**重复时成败更一致，平均成功数没变。** 每遍平均失败数等于两遍都失败的对数，加上一成一败对数的一半。默认组 {n['both']} + {n['flip']} ÷ 2 = {n['both']+n['flip']/2:g}，启用求解器重复并跳过内部传感后 {x['both']} + {x['flip']} ÷ 2 = {x['both']+x['flip']/2:g}。一成一败少了 {n['flip']-x['flip']} 对，两次都失败多了 {x['both']-n['both']} 对。这是总数分解，不代表同一批个案全都朝某一个方向改变。")
        print()
    outcome(Path(sys.argv[1]),p)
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
    print('单独看求解器要看第二行。碰撞管线在三组中都保留默认设置，没有开启确定性排序。后两组都跳过 MuJoCo 内部传感计算，保留任务接触读数。')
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
    print('本轮六遍在每批都使用同一个完整噪声数组。40 批各自把六遍两两配对，共 600 对批次，逐道核到双方较早结束的一步，八维标准高斯噪声逐值相等。初态和首动作也与前一次五库诊断对齐。')
    print()
    print('原回读程序还要求整段随机数与上一次诊断逐字节相同。这一项只在第一库的 8 批成立，其余 32 批换了设备，相同种子生成的完整噪声摘要与旧记录不同。保留两套摘要，把本轮的逐步核验另列。所有比较只用本轮同设备的六遍，没有把旧版的结局当作对照。')
    print()
    print('斜线左、右为两次新启动。两次均由实际接触力、位姿和关节读数复核终止标志。内部传感设置来自求解器，任务仍在读取接触力。每次都核对网格、求解器模式、传感标志、初态编号、仿真道和噪声摘要。')
    print()
    print('此前 456 对的两遍在同一进程中，复位前经历的动作不同。这里从全新进程启动，并且每批只跑一遍，不能把两种设计的差额全归给上一次复位。**重复性和实物保真度需要分开验。** 保持同一结果也可能是重复了同一种误差。')
    print()
    print('复核入口为 bank_probe.py、bank_review.py、bank_outcomes.py 和 bank_note.py。band120formal.json 与 bandOut120formal.json 保留三十份记录及日志摘要、每批输入摘要、全体和按任务的交叉表。没有调整原评测成绩、判据或训练配置。')


if __name__=='__main__':
    render(json.loads((Path(sys.argv[1])/'band120formal.json').read_bytes()))
