"""Account for selection, repeat identity, non-timeout safety failures and unmatched cells."""
from pathlib import Path
from collections import defaultdict
from fractions import Fraction
import json,hashlib,sys

PINS={'lift120.json':'c7f3cb20af42597af68121dba95320635ea5977a0869bc9e9c7b15d09cf03b92',
      'liftRest120.json':'22a9b73fcabcc2f5e43872e4cbc4e4a165ac8cf318713cf7653b4c6b70558d46',
      'liftFrames120.json':'51b5eea1dd546344b5fc89c29beb1254be9f5209d6a01258d01ceb3b8189ff9b'}
NAMES={'seed':'先看过的 6 个起点','old':'原评测另 29 个起点','new':'仅补录有超时的 68 个起点'}
TASKS=('大齿轮','16 毫米销','12 毫米销','圆杆','接头')


def counts(rows,code,level=20):
    q=[a for x in rows for a in x['runs'] if a['code']==code]
    return sum(v['mm']>=level for v in q),len(q)


def ratio(q):
    return f'{q[0]}/{q[1]}（{q[0]/q[1]:.1%}）' if q[1] else '无'


def paired(rows):
    ids=defaultdict(list)
    for x in rows:ids[x['id']].append(x)
    z=[]
    for data in ids.values():
        a,b=(counts(data,c)for c in (0,4))
        if a[1] and b[1]:z.append((Fraction(*a),Fraction(*b)))
    assert z
    return (len(z),*(float(sum(p)/len(z)) for p in zip(*z)),sum(a>b for a,b in z),
            sum(a==b for a,b in z),sum(a<b for a,b in z))


def main(root):
    def read(name,src):
        b=(root/name).read_bytes()
        assert hashlib.sha256(b).hexdigest()==PINS[name]
        z=json.loads(b)
        assert hashlib.sha256((root/src).read_bytes()).hexdigest()==z.get('source',z)['pipeline']
        return z
    a=read('lift120.json','lift_motion.py')
    b=read('liftRest120.json','lift_rest.py')
    f=read('liftFrames120.json','lift_frames.py')['series']
    assert a['groups']==['supplement','new','again','half'] and b['definition']==[25,5,20]
    c={k:[x for x in b['rows'] if x['arm']==k] for k in NAMES}
    assert [len(set(x['id'] for x in group)) for group in c.values()]==[6,29,68]
    assert [sum(x['timeout'] for x in group) for group in c.values()]==[18,29,0]
    assert sum(counts(q,4)[1]for q in c.values())==149
    assert [counts(c['seed'],i)for i in (0,4)]==[(23,23),(0,55)]
    more=c['old']+c['new']
    assert counts(more,0)==(772,854) and counts(more,4)==(32,94) and len(more)==320
    assert all((u['at'] is not None)==(u['mm']>=20) for v in b['rows']for u in v['runs'])
    w=paired(more)
    assert w[0]==77 and w[3:]==(46,29,2)
    only=[x for x in c['old']if x['timeout']]
    assert counts(only,0)==(63,74) and counts(only,4)==(4,10)
    half=[x['runs'][3] for x in a['rows']]
    assert [sum(x['code']==i for x in half) for i in range(5)]==[6,0,0,1,20]
    assert [sum(x['code']==i and x['rise'][2]['mm']>=20 for x in half) for i in (0,4)]==[6,2]
    assert round(f['363'][1]['first_z']-f['363'][1]['z'][19],1)==256.4 and len(f['363'][1]['g'])==72
    assert len(f['97'][2]['g'])==348 and f['97'][2]['code']==0
    assert f['152'][1]['joint']['b']==375 and f['97'][1]['joint']['b']==345
    print('# 超时前，手和工件有没有一起抬起来')
    print()
    print('在十万轮动态重开组的六成噪声补录中，反复超时有两种值得分开看的过程。**有些工件落下后，没再观察到手和工件一起抬升。有些能重新抬起，但到结束仍未装好。** 在没用来定规则的起点里，94 条纯超时轨迹中 62 条没观察到手和工件共同抬升，另 32 条观察到了。')
    print()
    print('先看三次补录都超时的 14 个试次，来自 6 个初态。取同初态的全部试次，发现一个运动特征。连续至少五帧里，手到工件抓取参考点的距离始终不超过 25 毫米，从同一个起始帧到同一个结束帧，手和工件根点都净升至少 20 毫米。中间可以往下。这只能说明两者靠近且同时升高，不能直接证明夹紧、滑脱或接触。')
    print()
    print('## 掉下去也有机会重新抓回')
    print()
    print('![圆杆和销在三次补录中的高度](lift120.png)')
    print()
    print('圆杆 F363 的三次原策略补录都超时。另一次只把首步七个手臂增量减半，圆杆第 20 步已比起点低 256.4 毫米，第 47–59 步和手一起升高约 38 毫米，第 72 步装好。这说明该起点存在恢复路径。图中三条曲线用同一份新噪声，各自按当前状态重新算动作。')
    print()
    print('首步减半的检查在这六个起点共 27 次，6 次成功、20 次超时、1 次其他失败。6 次成功都有共同抬升。两个超时反例 F097 和 F152 分别在第 345 和 375 步才达到本局最大共同上升。F097 原策略两次用同一份新噪声，第一次超时，重复时却在第 348 步成功。单个对照无法说明首步减半能稳定改善。')
    print()
    print('## 在其余起点上检查')
    print()
    print('从五库中取原评测或三次原策略补录至少一次超时的全部初态。按初态取齐所有试次。下表统计有共同抬升的条数除以同类轨迹数，首步减半的诊断单列在上面。')
    print()
    print('|取样范围|原试次数|补录成功中有抬升|补录超时中有抬升|其他失败条数|')
    print('|---|---:|---:|---:|---:|')
    for k,v in [*c.items(),('all',more)]:
        ok,to=counts(v,0),counts(v,4)
        print(f'|{NAMES.get(k,"另 29 和 68 个起点合计")}|{len(v)}|{ratio(ok)}|{ratio(to)}|{3*len(v)-ok[1]-to[1]}|')
    print()
    print('只看原评测另 29 个初态里原先超时的那 29 个试次，三次补录共 87 条。其中成功 74 条，有共同抬升 63 条。仍然超时 10 条，有共同抬升 4 条。另有 3 条其他失败。')
    print()
    print('同起点比较时，只保留既有成功又有超时的 77 个初态。各自先算两种结局里的抬升比例，再对初态等权平均。成功组为 '+f'{w[1]:.1%}，超时组为 {w[2]:.1%}。46 个起点成功组更高，29 个相同，2 个相反。其余 20 个初态没有两种结局可比较。')
    print()
    print('|其余 97 个起点按任务拆分|成功中有抬升|超时中有抬升|')
    print('|---|---:|---:|')
    for i,name in enumerate(TASKS):
        p=[x for x in more if x['task']==i]
        print(f'|{name}|{ratio(counts(p,0))}|{ratio(counts(p,4))}|')
    print()
    print('把抬升界限从 20 毫米改为 10、30 毫米，其余条件不变，成功的比例依次为 '+ '、'.join(ratio(counts(more,0,k)) for k in (10,30))+'，超时为 '+'、'.join(ratio(counts(more,4,k)) for k in (10,30))+'。部分初态本已接近装配位置，不需要明显抬升。')
    print()
    print('初态按是否出现过超时选择。三次补录中一次沿用原评测噪声序列，另两次共用同一份新噪声。初态、试次和噪声多有重复，只报告观察频数。这个动作特征用于复查，不能据此删掉场景、推算平台故障率，或在开局时使用未来结果。')
    print()
    print('复算文件为 lift_motion.py、lift_rest.py、lift_frames.py、lift_plot.py 和 lift_note.py。三份汇总为 lift120.json、liftRest120.json、liftFrames120.json，摘要前八位分别为 c7f3cb20、22a9b73f、51b5eea1。两个区间枚举测试另附。')


if __name__=='__main__':
    main(Path(sys.argv[1]))
