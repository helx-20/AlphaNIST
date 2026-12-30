"""Show repeated failures at the initial-state as well as the trial level."""
from pathlib import Path
import json,sys
from persistent_trials import cluster

TASK=('大齿轮','16 毫米销','12 毫米销','圆杆','RJ45')
HIST=('同组','其他组','原噪声','更早')
TAGS=('随机','已装入','接近装好','拾取','握住近目标','已抓取','接近抓住')
FAIL=('成功','首步超力','越界','关节超速','纯超时','后续超力')


def byclass(rows,k):
    q=[z for z in rows if z['code'][0]==k]
    eq=[z for z in q if len(set(z['code']))==1]
    return [len(q),len(eq),sum(len(set(z['n']))==1 for z in eq),sum(z['next'][2]==0 for z in q)]


def group(a):
    return '|'.join(map(str,a))


def triple(x):
    return ' / '.join(map(str,x))


def read(root):
    d=json.loads((root/'persistent120x104.json').read_text())
    ann=json.loads((root/'caseCount119.json').read_text())['detail']
    t=d['rows']
    assert cluster(t)==d['clusters']
    assert (len(t),len(d['clusters']),sum(v['total'] for v in d['clusters']))==(66,35,120)
    for z in t:
        i=ann[z['id']-1]
        assert i['number']==z['id'] and i['task']==z['t'] and i['anon']==z['initial']
        assert i['length']==z['n'][0] and i['witness']==z['w'] and i['tag']==z['tag']
        assert i['code']==(1 if z['code'][0]==5 else z['code'][0])
    g=d['groups']['witness']
    assert tuple(map(sum,zip(*(byclass(t,k) for k in range(1,6)))))==(66,g['exact'],g['exact_step'],g['again'][2])
    assert (g['exact'],g['exact_step'],g['again'],g['next'][0])==(61,53,[29,32,23],24)
    assert d['groups']['unseen']['again']==[0]*3
    assert d['flags']==[101483,231,208,82,276,5,12,103]
    assert d['groups_with_later']==[290,5,2,9,16,1,4,80]
    assert sum(r['tested'] for r in d['clusters'] if not(any(r['newer']) or any(r['passed'])))==13
    return d


def display(d):
    c=d['clusters']
    rows=d['rows']
    assert [sum(f(z) for z in c) for f in (lambda z:any(z['passed']),lambda z:z['newer'][2]>0,
        lambda z:any(z['newer']))]==[24,24,31]
    print('# 同一起点曾成功，为什么还要查这 66 次失败')
    print()
    print('十万轮动态重开组用六成推理噪声，原评测有 396 次失败。其中 103 次在同一道换一份新噪声、原样跑两遍后仍都失败。按以前评测中是否见过同一初态成功分成两组。37 次没有先例，已另作仿真中的零件摆放与初始接触检查。有先例的 **66 次来自 35 个初态**，这次逐个跟到 104,000 轮。')
    print()
    print('其中 24 个初态在十万轮同组的原件或两遍重跑中也有成功。加上 104,000 轮三种训练方法的同档五库记录，共有 31 个初态可见成功。余下四处的 13 次原失败在这六套记录里全部失败，值得单看。这里统计的是有无成功先例，无法据此判定有多少场景正常。')
    print()
    print('## 哪些失败会在同一步复现')
    print()
    print('|原失败|试次|三次同类别|其中同步号|续训后成功|')
    print('|---|---:|---:|---:|---:|')
    for k in (1,5,2,3,4):
        print('|'+group([FAIL[k],*byclass(rows,k)])+'|')
    print('|合计|66|61|53|23|')
    print()
    assert byclass(rows,4)[2]==15 and byclass(rows,5)[2]==23
    print('三次指原评测和两次重跑。53 次同步号里，14 次是首步，15 次是达到 375 步上限的纯超时。这两类的步号由定义固定。还有 23 次后续超力和 1 次越界在相同步号重复出现。两遍重跑使用相同的新噪声，不能当成独立抽样。')
    print()
    print('续训后成功按原试次一一对齐，取动态重开组 104,000 轮。常规组和固定提前八步重开组在相同 66 次里分别成功 29 和 32 次，三组都失败的有 24 次。若把同一起点的其他试次也算上，仍有 13 次找不到近期成功。')
    print()
    print('## 这四处值得接着看什么')
    print()
    print('|初态号|原失败编号|零件|原评测与两遍重跑|历史成功来源|')
    print('|---|---|---|---|---|')
    hot={26:'首步超力',55:'18 次均第 8 步超力',123:'1 次第 313 步超力，5 次超时',301:'12 次均超时'}
    for z in c:
        if any(z['newer']) or any(z['passed']):
            continue
        print('|'+group([z['initial'],'F'+'、'.join(f'{i:03d}' for i in z['ids']),TASK[z['t']],hot[z['initial']],HIST[z['w']]])+'|')
    print()
    print('三处圆杆都标记为接近抓住。55 号的 6 个试次全部在第 8 步超力，123 和 301 号则集中在很晚才失败。同一初态标签下，要分别检查工件早期运动和后期未装好的原因。26 号接头每套只有一次试验，曾在换道时出现首步超力分歧。')
    print()
    print('## 看全库时要把新增失败带回来')
    print()
    print('|十万轮动态组|试次|104,000 轮同组失败|')
    print('|---|---:|---:|')
    a=d['flags']
    b=d['groups_with_later']
    for label,ix in [('原件和重跑全成功',[0]),('原件成功，重跑中失败过',[1,2,3]),
                     ('原件失败，重跑中成功过',[4,5,6]),('原件和重跑全失败',[7]),('合计',range(8))]:
        print(f'|{label}|{sum(a[k] for k in ix):,}|{sum(b[k] for k in ix):,}|')
    print()
    print('续训到 104,000 轮后，原有 396 次失败中恢复 295 次，新增 306 次，合计 407 次失败。新增里 290 次在上面的三次记录中都成功。即便把最容易复现的失败逐个解释清楚，仍解释不了下一轮大多数失败。这里按同一道、同库、同一抽取试次配对，其他道相同初态的结果另计。')
    print()
    print('## 35 个初态逐一核对')
    print()
    print('初态号沿用原 314 个有失败的初态匿名编号。各行只列一次。每套次数是该起点在一套五库中的总抽取次数，三次均败是其中原件及两遍重跑均失败的试次数。十万轮列从左往右为原件、重跑一、重跑二的成功次数。104,000 轮列为常规、固定提前八步、动态重开的成功次数。')
    print()
    print('历史列按同组同档、其他组同档、原噪声、更早轮次的次序列出首次能找到成功的范围，均要求同一初态。这项分类取自原核查，未把这次重跑或续训的结果补回。所有比较是事后描述，不能拿这批挑出的试次评定训练优劣。')
    for i,head in enumerate(['大齿轮和两种销','圆杆和接头']):
        print()
        print('## '+head)
        print()
        print('|初态号|任务|开局标签|历史|每套次数|三次均败|十万轮成功|104 千轮成功|')
        print('|---|---|---|---|---:|---:|---|---|')
        for r in sorted(c,key=lambda z:(z['t'],z['initial'])):
            if int(r['t']>=3)!=i:
                continue
            print('|'+group([r['initial'],TASK[r['t']],TAGS[r['tag']],HIST[r['w']],r['total'],r['tested'],triple(r['passed']),triple(r['newer'])])+'|')
    print()
    print('复算读取原试次、重跑和三组续训模型的评测记录，逐库核对摘要、同槽其他试次和开局位姿。详见[分组结果](persistent120x104.json)、[复算程序](persistent_trials.py)与[反例测试](test_persistent_trials.py)。')


if __name__=='__main__':
    display(read(Path(sys.argv[1])))
