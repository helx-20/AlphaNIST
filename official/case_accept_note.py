"""Compare original acceptance functions on restored states with independent surface witnesses."""
import sys,json
from pathlib import Path
from hashlib import sha256
from math import isclose


def verify(root):
    load=lambda name:json.loads((root/(name+'.json')).read_bytes())
    digest=lambda name:sha256((root/(name+'.json')).read_bytes()).hexdigest()
    a=load('caseAccept119formal')
    g=load('caseGate119')
    b=load('caseGate119exposure')
    c=load('caseCoverage119')['rows']
    assert g['accept']==digest('caseAccept119formal') and g['mesh']==digest('casePads119')
    assert a['proof']['sample']==load('caseAccept119pilot')['proof']['sample']
    assert a['proof']['length']==254
    train=g['training']
    test=g['evaluation']
    assert len(a['groups'])==6 and [r['n'] for r in a['groups']]==[524288]+[20480]*5
    assert [sum(r['slots'] for r in a['groups'][1:]),a['groups'][0]['slots']]==[37530,262144]
    for part,s in [(a['groups'][:1],train),(a['groups'][1:],test)]:
        details=s['details']
        assert sum(r['any_rejected'] for r in part)==s['rows']['any']['n'][0]
        assert [sum(r['rejected'][j] for r in part) for j in range(3)]==details['by_mode']
        assert sum(r['n'] for r in part)==details['trials']
        assert details['change']==s['rows']['any']['n'][0]-s['rows']['always']['n'][0]
        assert max(x[2] for x in details['depth'])<.007
    assert train['fields']==['slots','any','all4','alerts','velocity']
    assert test['fields']==['slots','attempts','first','first_slots','fail','ever_won','never_won']
    assert train['rows']['any']['n']==[120,0,0,0,0] and train['rows']['always']['n'][0]==58
    assert test['rows']['any']['n']==[21,59,0,0,0,21,0] and test['rows']['always']['n'][0]==8
    assert test['attempts']==dict(rejected=34,failed=0,first=0,oob=0)
    assert train['rows']['warn_pass']['n']==[18,18,14,64,0]
    assert test['rows']['warn_pass']['n']==[20,64,35,20,35,16,2]
    assert train['mask']==b['mask'] and train['bins']==b['counts']
    assert b['rows']['any_lost']['slots']==0
    for key in ('any','same','over_pass','same_warn','warn'):
        assert b['rows'][key]['slots']==train['rows'][key]['n'][0]
    assert all(b['rows']['any'][t]['both']['won']==120 for t in ('P','D','A'))
    for key,r in c.items():
        q=a['train' if key=='T05' else 'eval'][key]
        assert q['rejected']==[0]*3
        if key!='T05':
            arm=q['pads'][r['face']]
            assert all(r[k]==arm[k] for k in ('count','inside','exact','mm2'))
        else:
            assert abs(q['low'][0]+r['inside'])<.001
    assert a['eval']['R08']['rejected']==[0]*3
    return a,g,b['rows'],c


def render(root):
    a,g,b,c=verify(root)
    print('# 初态检查为什么漏过了会立即超力的齿轮？')
    print('\n**两处齿轮都通过了恢复后的三项检查。** 工件检查在表面选 256 个点，两处实际相交最深的区域都很小。第一处没有点落入右指垫，第二处落入左指垫的一个点只深入 0.449 毫米，未超过 0.5 毫米的阈值。')
    print('\n## 采样点与连续表面')
    print('\n每行都把同一工件分别按表面网格、原抽查点计算。正值表示进入障碍物，负值表示最近的点还在外面。面积单位为平方毫米，齿轮总表面积约 11,632 平方毫米。')
    print('\n|初态|相交对象|网格深入量（毫米）|抽查点最深（毫米）|深入超过半毫米的面积|抽查点超过半毫米|')
    print('|---|---|---:|---:|---:|---:|')
    for name,k,col in [('评测 R02','R02','右指垫'),('评测 R06','R06','左指垫'),('评测 R08','R08','左指垫'),('训练 T05','T05','固定座')]:
        q=c[k] if k in c else a['eval'][k]['pads'][0]
        lim=k=='T05'
        depth=q['exact_lower' if lim else 'exact']
        area=q['mm2_lower' if lim else 'mm2'][1]
        pre='至少 ' if lim else ''
        assert q['count'][1]==0 and q['inside']<.5<depth
        print(f"|{name}|{col}|{pre}{depth:.3f}|{q['inside']:+.3f}|{pre}{area:.3f}|0 / 256|")
    print('\nR02、R06 的超阈面积只占整个齿轮表面的 0.051% 和 0.202%。这些点由固定采样和最远点下采样得到，不能当作独立均匀抽样来推算漏检概率。T05 只列已证明的局部下界。R08 的异常表现是早期越界。')
    print('\n## 用原程序重新检查')
    print('\n训练库每个初态换两种排道，评测按原五库的 102,400 个试次恢复。每次出动作前，依次核对工件对周边障碍物的 256 个采样点、机器人每个被检查部件的 1,024 个采样点和位置边界。前两项允许分别深入 0.5 和 2 毫米。复核共 254 批，逐次核对关节状态、物体位置、抽查点和判定标志。')
    print('\n|数据|不同初态|复核次数|至少一次不通过|每次都不通过|同初态结果有变|位置边界不通过|')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for part,title in [('training','训练'),('evaluation','评测')]:
        s=g[part]
        row=s['rows']
        y=s['details']
        print(f"|{title}|{row['total']['n'][0]:,}|{y['trials']:,}|{row['any']['n'][0]}|{row['always']['n'][0]}|{y['change']}|{y['by_mode'][2]}|")
    print('\n训练库有 178 次工件检查没通过。评测库有 33 次工件、1 次机器人检查没通过。记录到的超阈量都不到 0.007 毫米。检查可以在发现不合格点后提前结束，这个值只代表触发检查的读数，不能当作完整网格的最大相交深度。')
    print('\n**这些检查没过的初态全部有成功记录。** 训练库 120 个在后续三组中各自都成功过。评测库 21 个在十万轮动态组、六成推理噪声下共 59 次都成功，包括复核没通过的 34 次。反过来，该组出现首步超力的 20 个初态、35 次失败，复核全部通过。训练库机械对照里有过首步超力的 18 个初态，也全部通过。')
    print('\n## 哪些初态适合优先复查')
    print('\n同一块指垫在复位时同时与工件、固定座相交，能缩小人工排查范围。下表以不同初态计数。训练的超力指四个保持指令及排道对照中至少一次首步超力，评测指十万轮动态模型在原记录中有过首步超力。“成功过”在训练取 8.4 万至 10 万轮动态组，在评测取十万轮六成噪声同一组。')
    print('\n|复查线索|训练初态|有首步超力|成功过|评测初态|有首步超力|成功过|')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for name,key in [('原检查至少一次未通过','any'),('原检查都通过且局部超过抽查阈值','over_pass'),('同一指垫同时相交','same'),('同一指垫同时相交且首步超力','same_warn'),('有首步超力','warn')]:
        train=g['training']['rows'][key]['n']
        test=g['evaluation']['rows'][key]['n']
        won=b[key]['A']['both']['won']
        print('|'+name+'|'+'|'.join(f'{x:,}' for x in [train[0],train[1],won,test[0],test[3],test[5]])+'|')
    print('\n局部超过阈值指工件表面进入指垫超过 0.5 毫米，或固定座表面进入指垫超过 2 毫米。它只用于定位几何接触。第二项取固定座表面到指垫的距离，与原程序从机器人表面出发的方向不同。各行有交集，不能相加。')
    print('\n**建议把相交与重复异常并列给人工看。** 评测中同时相交的 9 个初态有 7 个能成功。训练中同时相交的 54 个初态有 47 个能成功。把两条线索叠加也会漏掉 T05 这类工件与固定座直接相交的情况。单看深度可能误删有价值的装配接触。')
    print('\n这里复核的是保存姿态在当前环境中的检查结果。建库当时的浮点状态和执行顺序没有逐帧记录，不能追认当年的通过或拒绝理由。三项检查在出动作前完成，原成绩、训练抽样和安全阈值均未改动。')
    print('\n[原程序复核](caseAccept119formal.json) · [面积与原抽查点](caseCoverage119.json) · [分项对照](caseGate119.json) · [训练记录](caseGate119exposure.json) · [核验代码](case_accept_check.py) · [还原代码](case_accept.py)')


if __name__=='__main__':
    render(Path(sys.argv[1]))
