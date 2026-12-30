"""One record per training start, with observations and mechanical counterfactuals kept separate."""
import json,sys
from pathlib import Path
from hashlib import sha256
from collections import Counter
import numpy as np


CATS={
    'raise':'原臂位首步超力或超速，移臂后成功',
    'speed':'原臂位超速，移臂后未结束',
    't05':'移臂前后都在首步超力',
    'out':'四种对照均越界',
    'mix':'部分对照越界',
    'force':'四种对照均稍后超力',
    'other':'四种对照均未结束',
}


def group(x):
    flags=x['flags']
    assert len(flags)==4 and len(x['n'])==4
    assert all(len(f)==6 and f[0]==f[5]==0 and sum(f)<=1 for f in flags)
    types=tuple(f.index(1) if sum(f) else -1 for f in flags)
    n=x['n']
    assert all(1<=s<=24 and (t>=0 or s==24) for s,t in zip(n,types,strict=True))
    if types in ((1,4,1,4),(2,4,2,4)):
        assert n[0]==n[2]==1 and n[1]<=2 and n[3]<=2 and x['task']==0
        return 'raise'
    if types==(1,-1,1,-1):
        assert x['task']==4
        return 'speed'
    if types==(2,2,2,2):
        if max(n)==1:
            assert x['alert']=='T05'
            return 't05'
        assert n in ([3]*4,[8]*4)
        return 'force'
    if types==(3,3,3,3):
        return 'out'
    if types in ((3,-1,-1,-1),(3,-1,3,-1)):
        return 'mix'
    assert types==(-1,-1,-1,-1)
    return 'other'


def load(root):
    def read(f):return json.loads((root/f).read_bytes())
    digest=lambda f:sha256((root/f).read_bytes()).hexdigest()
    raw=read('caseJoint119.json')
    link=read('caseLinked119.json')
    for f,h in link['proof'].items():
        assert digest(f)==h
    assert link['controls']==[['open','saved'],['open','raised'],['close','saved'],['close','raised']]
    assert set(raw['rows'])==set(link['rows'])=={'H%02d'%(j+1) for j in range(73)}
    assert raw['key']==['finish','fail','safety','timeout','steps','terminal_weight','terminal_square']
    assert raw['tags']==['P','D','A']
    def record(keys):
        n=len(keys)
        d=dict(n=n,hit=sum(any(raw['rows'][k]['won']) for k in keys),
             rejected=sum(bool(set(link['rows'][k]['static'])&{'object','robot','bounds'}) for k in keys))
        for k in keys:
            x,y=raw['rows'][k],link['rows'][k]
            assert all(x[t]==y[t] for t in ('task','label','won','group'))
            assert x['history'][1]>=2 and x['history'][1]==x['history'][2]
            for j,tag in enumerate(raw['tags']):
                w=np.array(x['events'][tag])
                assert np.all(w[:,0]>=w[:,1]) and np.all(w[:,1]==w[:,2]+w[:,3])
                assert bool((w[:,0]>w[:,1]).any())==x['won'][j]
        for t in raw['tags']:
            w=np.asarray([raw['rows'][k]['events'][t] for k in keys]).reshape(n,2,7)
            vals=w.sum((0,1))
            d[t]=dict(zip(raw['key'],vals,strict=True),ok=vals[0]-vals[1],retry=w[:,1,0].sum())
            d[t]['coverage']=int((w[:,:,0].sum(1)>0).sum())
        return d
    cats={j:record([k for k,x in link['rows'].items() if group(x)==j]) for j in CATS}
    assert [v['n'] for v in cats.values()]==[10,2,1,53,2,2,3]
    assert [v['hit'] for v in cats.values()]==[0,0,0,4,0,1,1]
    for found,tag in [(None,'lost'),(False,'lost_never'),(True,'lost_found')]:
        z=record([k for k,x in link['rows'].items() if found is None or any(x['won'])==found])
        assert z['n']==raw['subsets'][tag]['n']
        for t in raw['tags']:
            assert z[t]['coverage']==z['n']
            for key in raw['key']+['ok']:
                assert np.isclose(z[t][key],raw['subsets'][tag][t]['both'][key])
                if found is None:
                    assert np.isclose(z[t][key],sum(r[t][key] for r in cats.values()))
    test=read('caseControls119.json')
    assert digest('caseMotion119.json')==test['motion'] and digest('caseHistory119.json')==test['history']
    for key,n in [('R02',5),('R06',4)]:
        row=test['rows'][key]
        assert row['attempts']==n and row['original']==row['length']==[1]*n
        for j,arm in enumerate(row['controls']):
            assert arm['arm']=='/'.join(link['controls'][j])
            assert arm['n']==[1]*n and arm['flags']==[([0,0,0,0,1,0] if j%2 else [0,0,1,0,0,0])]*n
    lift=json.loads((root/'caseLift119.json').read_bytes())
    assert lift['order']==['saved','raised','repeat'] and lift['modes']==['open','close']
    for i,n in [(2,10),(6,8)]:
        r,=[r for r in lift['evaluation']['rows'] if r['case']==i]
        assert r['alerts']==[n,0,n] and r['triggers']==['101']*n
    a=Counter(row['flags'][0].index(1) for row in link['rows'].values() if group(row)=='raise')
    assert a==Counter({2:9,1:1})
    edges=json.loads((root/'caseEdge119.json').read_bytes())['rows']
    x=0
    y=[]
    for r in edges:
        if r['rare'] in (1,4,5,9,10,11,13):
            x+=1
            assert all(r[u]['side']==['x-'] for u in ('policy','open_saved','open_raised','close_saved','close_raised'))
        if r['rare']==8:
            assert r['policy']['side']==['y-']
            for m in ('open','close'):
                assert not r[m+'_raised']['side'] and r[m+'_raised']['first_xy']<.01
                assert r[m+'_saved']['side']==['y-']
                y.append(r[m+'_saved']['first_xy'])
    assert x==23 and len(y)==8 and round(min(y),2)==57.34 and round(max(y),2)==66.02
    end,=[r for r in edges if r['rare']==12]
    assert end['n']==168
    return raw,link,cats

def render(root):
    raw,link,cats=load(root)
    total=raw['total']
    prior=json.loads((root/'caseCount119.json').read_bytes())
    assert prior['total']['witness']==[292,55,4,8,37]
    assert [x['n'] for x in prior['outcomes']]==[303,42,4,47]
    assert len(prior['detail'])==396 and prior['total']['slots']==314
    assert Counter(r['rare'] for r in prior['detail'] if r['witness']==4)==Counter({1:2,2:5,4:2,5:5,6:4,8:4,9:3,10:5,11:2,12:1,13:4})
    assert all(v['rejected']==0 for v in cats.values())
    assert [raw['subsets']['lost_never'][t]['both']['fail'] for t in ('P','D','A')]==[397193,18772,19094]
    print('# 初态问题影响了多少训练和评测')
    print('\n**最有把握的复位问题在两处大齿轮。** 机械臂保持原位，不给策略出动作，松爪和合爪共 18 次全在首步超力。只在对照中抬离机械臂，工件和固定座不动，18 次都在首步被判成功。放回手臂，18 次又全部超力。原件中它们占 9 次失败，不能用对照替换成绩。')
    print('\n训练库另有 10 个大齿轮初态也出现了类似现象。原臂位保持时 9 个首步超力、1 个关节超速。抬离后，两种夹爪指令下均在一两步内判成功。这 10 个初态在三组续训中累计完成 43,081 局，全部安全失败。建议先复查这些初态的手臂复位和碰撞体。')
    assert sum(cats['raise'][t]['finish'] for t in raw['tags'])==43081
    assert all(cats['raise'][t]['safety']==cats['raise'][t]['finish'] for t in raw['tags'])
    print('\n## 训练里会不会反复抽到疑似异常的场景')
    print('\n用第 76,000 至 84,000 轮独立训练记录划定范围。262,144 个初态都至少跑完两次，有 73 个一次也没成功。随后分别查看原库按风险抽样、给成败混合初态加七倍份数、加七倍并动态回退三组在第 84,000 到 100,000 轮的实际记录。每组 41.94 亿仿真步。评测库不参加分组。')
    print('\n三组都实际用到了这 73 个初态，其中 6 个后来至少成功一次，67 个仍然全败。下表只统计这 67 个初态。每列分母都取同一训练组中对应指标的总量。')
    print('\n|训练方式|失败次数|占本组失败|占仿真步数|占失败末步权重|占失败末步权重平方和|')
    print('|---|---:|---:|---:|---:|---:|')
    for t,name in [('P','原库按风险抽样'),('D','成败加份'),('A','成败加份和动态回退')]:
        q=raw['subsets']['lost_never'][t]['both']
        ref=total[t]['both']
        assert ref['steps']==4194304000 and q['finish']==q['fail']
        print(f"|{name}|{q['fail']:,}|"+'|'.join(f'{q[k]/ref[k]:.4%}' for k in ('fail','steps','terminal_weight','terminal_square'))+'|')
    print('\n原库组确实反复抽到这类起点。很多局一两步就失败，再乘训练权重后，它们在各项指标中的占比差异很大。动态回退组共 19,094 次失败，其中 12,365 次从头开始，6,729 次从存档开始。这里使用实际记录的失败最后一步权重。这一指标没有包含此前的全部动作、优势和梯度方向，不能据此推算梯度方差或修复后的成功率增益。')
    assert [raw['subsets']['lost_never']['A'][k]['finish'] for k in ('normal','retry')]==[12365,6729]
    print('\n## 把 73 个历史全败的训练初态逐一分类')
    print('\n对照保持原臂位或移开手臂，各试松爪和合爪，最多 24 步，读第一次终止标志。后三列是训练记录中的完成局数。它们不包含对照试验。“后来成功”按不同初态计，三组中任一组有成功即可。')
    print('\n|对照表现|初态|后来成功|原库按风险抽样|成败加份|加份和动态回退|')
    print('|---|---:|---:|---:|---:|---:|')
    for k,name in CATS.items():
        r=cats[k]
        print(f"|{name}|{r['n']}|{r['hit']}|"+'|'.join(f"{int(r[t]['finish']):,}" for t in raw['tags'])+'|')
    print('\n**异常表现只能帮助定位。** 两个 RJ45 起点原位都首步超速，移开手臂后观察到第 24 步，既没超速也没成功。T05 抬臂后仍在首步超力，工件与固定座在动作前已相交。另有 4 个初态即使四个对照都越界，训练中也成功过。73 个初态恢复后都通过了原三项入库检查。')
    print('\n## 评测还需要解决什么')
    print('\n十万轮动态回退模型，按六成推理噪声在原五库完成 102,400 次，成功 102,004 次，成功率 99.6133%。396 次失败里有 303 次超力、42 次越界、4 次关节超速和 47 次纯超时。下表按原始失败次数分组，每次只计一处。越界方向、位移和干预结果来自另做的补录或对照，原件只用来认定当次结局、标志和终止步。')
    print('\n|原始失败|次数|判断依据与建议|')
    print('|---|---:|---|')
    print('|两处大齿轮首步超力|9|原位与抬离对照全部翻转，先查指垫、工件与固定座的复位间隙。|')
    print('|另一个大齿轮向负 y 越界|4|抬离后短期越界消失，首步水平位移从 57.34–66.02 毫米降至不足 0.01 毫米。|')
    print('|向负 x 越过规定线|23|抬离手臂仍越线，工件根点在桌面投影内。要核对任务范围设定和能否及时接住。|')
    print('|后段圆杆越界|1|第 168 步才失败，24 步对照不能判断这次失败的原因。|')
    print('|同一初态有成功记录|359|其中 292 次在同一模型同噪声下成功过。保留训练机会，继续查动作和接触。|')
    print('\n即使只把前四行 37 次全部变成成功，其他结果不变，成功率也只有 99.6494%。离 99.9% 还需再减少 257 次失败。这是假设测算。已有成功记录也不能排除偶发的复位问题。')
    print('\n**处理建议。** 给疑点初态加复查标签，保留原库、原权重和原评测成绩。先检查出现可重复翻转的初态，再用独立副本验证修复能否消除异常，同时确认原来能成功的局没有受损。单凭全败、相交或某一次超阈就删除，会改变目标分布。')
    print('\n[复位检查](CASE_ACCEPT_CN.md) · [越界轨迹](CASE_MOTION_CN.md) · [初态几何](CASE_CLEARANCE_CN.md) · [逐例复查](CASE_REVIEW_CN.md) · [训练用量](CASE_TRAIN_RESULT_CN.md) · [评测原件](CASE_ORIGINAL_CN.md)')
    print('\n[训练分组明细](caseJoint119.json) · [训练初态对照](caseLinked119.json) · [评测初态对照](caseControls119.json) · [训练核对程序](case_lost_link.py) · [评测核对程序](case_restore_control.py)')


if __name__=='__main__':
    render(Path(sys.argv[1]))
