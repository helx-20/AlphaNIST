"""Report the measured successes and costs of using the actor mean instead of a sample."""
import sys,json,hashlib
from pathlib import Path

N=102400
STAGES=('A92','W85','W86','A100','A108','A116','W88','W90')
COMP={'A92':('apexGridCheck97','j797five92',.5),
      'A100':('sevenScaleCheck97','v797stepwise100',.6),
      **{f'A{a}':(f'roadScaleCheck{a}',f'v117stepwise{a}',.6) for a in [108,116]},
      **{f'W{a}':(f'pickScaledPoint{a}',f'xsw{a}',.6) for a in [86,88,90]}}
POSITIONS=('成功','安全失败','纯超时')
TASKS=('大齿轮','16 毫米销','12 毫米销','圆杆','RJ45')


def label(t):
    assert t in STAGES
    return ('动态重开' if t[0]=='A' else '按优势取片段')+f' {t[1:]} 千轮'


def counts(y,size=N):
    assert len(y['by_task'])==len(y['safety'])==len(y['timeout'])==5
    assert all(sum(r)==size//5 and min(r)>=0 for r in zip(y['by_task'],y['safety'],y['timeout'],strict=True))
    assert sum(y['by_task'])==y['success'] and abs(y['success']/size-y['macro'])<1.e-10
    return [y['success'],sum(y['safety']),sum(y['timeout'])]


def validate(d):
    assert d['slots']==37530 and d['trials']==N and len(d['records'])==5
    assert d['tasks']==['gear_mesh_large','peg_insert_16mm','peg_insert_12mm','rod_insert_8mm','rj45']
    for k,y in d['totals'].items():
        assert counts(y)==[sum(counts(r['models'][k],N//5)[i] for r in d['records']) for i in range(3)]
    return tuple(tuple(str(r[k]) for k in ('seed','initial','bank','slots')) for r in d['records'])


def check(x,a,b):
    assert len(x)==3 and all(len(r)==3 and all(type(v)==int and v>=0 for v in r) for r in x)
    assert list(map(sum,x))==a and list(map(sum,zip(*x)))==b
    assert a[0]-x[0][0]==sum(x[0][1:]) and b[0]-x[0][0]==x[1][0]+x[2][0]


def unpack(d):
    a,b=d['order']
    assert b=='mz'+d['stage'].lower()
    u,v=[d['totals'][k] for k in (a,b)]
    for k in (a,b):
        assert [r['logs'][k]['gpu'] for r in d['records']]==[0,0,1,0,1]
    x=d['native_to_mean']
    left,right=counts(u),counts(v)
    check(x,left,right)
    for z in [u,v]:
        assert len(z['by_task'])==5
    assert len(d['tasks_native_to_mean'])==5
    for j,row in enumerate(d['tasks_native_to_mean']):
        check(row,*[[q[s][j] for s in ('by_task','safety','timeout')] for q in (u,v)])
    for i,term in enumerate(('clean','safety','timeout')):
        assert d['difference'][term]['net']==right[i]-left[i]
        for j in range(3):
            assert x[i][j]==sum(r[i][j] for r in d['tasks_native_to_mean'])
    return left,right


def fmt(v):
    return f'{100*v/N:.4f}%'


def table(names):
    cells=names.split()
    print()
    line(cells)
    line(['---']+['---:']*(len(cells)-1))


def line(row):
    print('| '+' | '.join(map(str,row))+' |')


def paragraph(s):
    print('\n'+s)


def visit(folder,stages,details,smaller):
    memo={}
    for t in stages:
        d=json.loads((folder/f'meanVisit122{t}.json').read_bytes())
        assert d['stage']==t and d['tasks']==details[t]['tasks']
        for k,v in d['files'].items():
            assert hashlib.sha256((folder/k).read_bytes()).hexdigest()==v
        u=d['panels']['all']
        assert u['matrix']==details[t]['native_to_mean']
        assert u['mean']['total']==sum(x[2] for x in u['matrix'])
        assert u['mean']['other_lane_success']<=u['mean']['same_slot_success']
        if t in smaller:
            assert d['noise']==COMP[t][2]
            assert [sum(u['all'][i][j][k] for i in range(3) for j in range(3)) for k in range(3)]==smaller[t]
        memo[t]=d['panels']
    paragraph('## 同一初态下，关噪声后超时的局还能成功吗')
    paragraph('把一次零噪声纯超时作为起点，看同一库、同一任务和同一初态的其他零噪声试次。每个试次只计一次。“别道成功”是“另次成功”的子集。')
    table('模型 零噪声超时 初态只测一次 有重复 另次成功 其中别道成功 重复均超时 其余')
    for t in stages:
        u=memo[t]['all']['mean']
        assert u['total']==u['single']+u['repeated']
        assert u['repeated']==u['same_slot_success']+u['repeat_timeout_only']+u['mixed_safety']
        line([label(t)]+[f'{u[k]:,}' for k in ('total','single','repeated','same_slot_success','other_lane_success','repeat_timeout_only','mixed_safety')])
    q=memo['A92']['all']['mean']
    paragraph(f'以 92 千轮动态重开为例，{q["repeated"]:,} 次超时有同初态重复，其中 {q["other_lane_success"]:,} 次在另一条仿真道有成功记录。这能说明按均值执行仍可能出现不同结果。重复时并行位置、执行次序和数值状态都可能变化，无法把差异单独归因于其中一项。其余列指见过安全失败却未见过成功。')
    paragraph('## 原噪声能成功、零噪声超时，再看看中间档')
    table('模型 符合条件 缩放后成功 安全失败 纯超时 同卡其中成功/总数')
    for t in stages:
        if t not in smaller:continue
        y=memo[t]['all']
        a=y['all'][0][2]
        b=y['matched'][0][2]
        assert sum(a)==y['matrix'][0][2]
        line([label(t),f'{sum(a):,}',*[f'{p:,}' for p in a],f'{b[0]:,}/{sum(b):,}'])
    p=memo['A92']['rj45']
    a=p['all'][0][2]
    b=p['matched'][0][2]
    paragraph(f'92 千轮动态重开组的 RJ45 中，{sum(a):,} 次原噪声成功、关噪声后超时，保留一半噪声时 {a[0]:,} 次成功。仅看三档卡序相同的第 3、5 库，为 {b[0]:,}/{sum(b):,}。这是按已知结局挑出的子集，只说明重合程度。全部试次的成功率见首表。')


def report(folder,n):
    assert n in (2,5,8)
    stages=STAGES[:n]
    def get(f):return json.loads((folder/(f+'.json')).read_bytes())
    def digest(k):return hashlib.sha256((folder/k).read_bytes()).hexdigest()
    old=get('noiseGrid78full')
    keys=validate(old)
    assert counts(old['totals']['g78r0'])==[100507,459,1434]
    rows={}
    details={}
    smaller={}
    effects={}
    for t in stages:
        d=get('meanPoint122'+t)
        assert d['stage']==t and validate(d)==keys
        assert d['tasks']==old['tasks'] and d['manifest']==old['manifest']
        assert all(digest(k)==v for k,v in d['files'].items())
        rows[t]=unpack(d)
        details[t]=d
        if t in COMP:
            f,k,c=COMP[t]
            other=get(f)
            assert validate(other)==keys and other['tasks']==d['tasks']
            assert other['manifest']==d['manifest']
            if t=='A92':assert other['rates']==[.4,.5,.6,1.]
            else:assert other['scale']==c
            if t.startswith('W'):assert other['codes']['W']==k
            smaller[t]=counts(other['totals'][k])
    if n==8:
        joint=get('meanPoint122all')
        assert joint['family']==8 and joint['draws']==5000 and joint['seed']==122031
        assert joint['order']==list(stages) and set(joint['items'])==set(stages)
        assert len(joint['inputs'])==8 and all(digest(k)==v for k,v in joint['inputs'].items())
        for t in stages:
            a,b=rows[t]
            assert joint['transfers'][t]==details[t]['native_to_mean']
            z=joint['items'][t]
            assert abs(z['pp']-(b[0]-a[0])*100/N)<1.e-10
            i,j=z['joint']
            assert i<=z['pp']<=j and abs((j-i)/2-joint['critical']*z['se'])<1.e-10
            effects[t]=f'[{i:+.4f}, {j:+.4f}]'
    best=max(stages,key=lambda t:rows[t][1][0])
    a,b=rows[best]
    improved=sum(y[0]>x[0] for x,y in rows.values())
    print('# '+{2:'关闭噪声，两个原先领先的模型表现怎样',5:'关闭动作噪声后，五个模型的成败变化',8:'八个检查点用动作均值的结果与逐局对照'}[n])
    paragraph(f'这 {n} 个检查点中，关掉全部动作噪声的最高实测成功率为 **{fmt(b[0])}**，来自{label(best)}。102,400 次中成功 {b[0]:,} 次，安全失败 {b[1]:,} 次，纯超时 {b[2]:,} 次。与该模型自身原噪声相比，净成功 {b[0]-a[0]:+,} 次。')
    paragraph(f'关噪声后，{improved} 个检查点成功次数增加，{sum(y[0]<x[0] for x,y in rows.values())} 个减少。这里的最高值只在已测样本中比较。'+('八点齐全，以下区间同时覆盖八个差值。' if n==8 else '本表先列已完成的配对，八个点齐全后统一算区间。'))
    paragraph('## 同一模型的三种推理方式')
    table('模型 原噪声成功率 零噪声成功率 零噪声失败数 另测的缩放比例 缩放后成功率')
    for t,(a,b) in rows.items():
        line([label(t),fmt(a[0]),fmt(b[0]),f'{N-b[0]:,}',f'{COMP[t][2]:.1f} 倍' if t in smaller else '未列',fmt(smaller[t][0]) if t in smaller else '未列'])
    paragraph('每个数都是原仿真器五库各 20,480 次合计。原噪声保留模型学到的八维标准差，零噪声在限幅前执行八维动作均值，缩放只调整推理时的标准差。原噪声和零噪声在五库逐一用同一张卡。动态重开的缩放结果另用单卡评测，作为实测参照，未纳入配对区间。')
    paragraph('## 关噪声后，哪些试次变了')
    table('模型 挽回成功 丢失成功 净成功 成功率差（百分点）'+(' 95%同时区间' if n==8 else ''))
    for t,(a,b) in rows.items():
        x=details[t]['native_to_mean']
        line([label(t),f'{b[0]-x[0][0]:,}',f'{a[0]-x[0][0]:,}',f'{b[0]-a[0]:+,}',f'{(b[0]-a[0])*100/N:+.4f}']+([effects[t]] if n==8 else []))
    if n==8:
        paragraph(f'五库内按任务分层，保留同一初态的全部重复道，八个点共用抽样位置。37,530 个初态配对重抽 5,000 次，种子 122031，最大标准化偏差的 95% 分位数为 {joint["critical"]:.5f}。区间描述测试初态的抽样波动，不含重新训练或换硬件的波动。')
    table('模型 原安全失败 零安全失败 安全失败变化 原纯超时 零纯超时 纯超时变化')
    for t,(a,b) in rows.items():
        line([label(t),f'{a[1]:,}',f'{b[1]:,}',f'{b[1]-a[1]:+,}',f'{a[2]:,}',f'{b[2]:,}',f'{b[2]-a[2]:+,}'])
    paragraph('净成功等于挽回减丢失，也等于安全失败和纯超时变化之和取负号。安全失败优先计入，成功和超时不会重复计数。')
    paragraph('## 按任务看成功次数变化')
    table('模型 '+' '.join(s.replace(' ','') for s in TASKS)+' 合计')
    for t,(a,b) in rows.items():
        tmp=[x[1][0]+x[2][0]-sum(x[0][1:]) for x in details[t]['tasks_native_to_mean']]
        assert sum(tmp)==b[0]-a[0]
        line([label(t)]+[f'{z:+,}' for z in tmp]+[f'{sum(tmp):+,}'])
    paragraph('每个任务 20,480 次，正数表示使用动作均值后多成功。各任务只作描述。')
    visit(folder,stages,details,smaller)
    paragraph('## 全部结局互转')
    table('模型 原结局 改为均值后成功 安全失败 纯超时')
    for t in stages:
        for i,x in enumerate(details[t]['native_to_mean']):
            line([label(t),POSITIONS[i]]+[f'{v:,}' for v in x])
    paragraph('## 84 千轮的历史参照')
    table('模型 原噪声成功率 零噪声成功率 零噪声安全失败 零噪声纯超时')
    for name,base,mean in [('官方','a85ppo84','g78o0'),('原风险重采样','s84plain84','g78r0')]:
        a,b=[counts(old['totals'][k]) for k in (base,mean)]
        line([name,fmt(a[0]),fmt(b[0]),f'{b[1]:,}',f'{b[2]:,}'])
    paragraph('历史参照沿用原五库记录，各模型原噪声和零噪声各自同卡。官方组的卡序与新补测不同。')
    paragraph('## 适用范围与复核')
    paragraph('保留旧版物理、初态和评分，未剔除任何可疑失败。动作随机数仍按原程序抽取并丢弃。关噪声后，接触求解和后续观测仍可能不同。测试衡量原仿真中的表现，不能推出修正仿真后或真机上的成功率。')
    paragraph('逐项检查训练与评测摘要、库、初态、槽号、道号、任务、3,000 次动作替换和结局。各点明细见 meanPoint122 加模型编号的 JSON 文件，同初态配对见 meanVisit122 加模型编号的 JSON 文件，历史对照见 noiseGrid78full.json。报告可用 mean_note.py 和参数 '+str(n)+' 复算。')


if __name__=='__main__':
    report(Path(sys.argv[1]),int(sys.argv[2]))
