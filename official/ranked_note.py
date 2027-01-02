"""Read-only publisher for the ranked native continuations."""
from pathlib import Path
from hashlib import sha256
import sys,json

ROOT=Path(sys.argv[1])
ages=(115,117,120)
arms={'gsza':'单池分层','gdza':'双池分层'}
refs={'bn':'常规单池','gsn':'梯度单池','gdpa':'梯度双池'}
scales={'n':'原噪声','h':'标准差减半'}
START=[101833,102138]
N=102400
def row(*args):
    print('| '+' | '.join(map(str,args))+' |')
def head(*args):
    print()
    row(*args)
    row('---',*(['---:']*(len(args)-1)))
def rate(n):
    return f'{n/1024:.4f}%'
def read(v,a):
    f=ROOT/(f'widePoint97{v}{a}.json' if v in arms else f'point140{v}{a}.json')
    r=json.loads(f.read_text())
    assert r['at']==1000*a and r['arm']==v and r['trials']==N and r['slots']==37530
    assert [r['totals'][k]['success'] for k in r['order'][:2]]==START
    for j in (0,1):
        k=r['order'][2+j]
        assert k==('wide' if v in arms else 'native')+v+'nh'[j]+str(a)
        assert r['scale'][k]==(1.,.5)[j]
        z=r['detail']['nh'[j]]
        assert r['totals'][k]['success']-START[j]==z['change'][0]==z['saved']-z['lost']
    return r
def evidence(v,a,p):
    r=panels[v,a]
    k=r['order'][2+'nh'.index(p)]
    count=[sum(y) for y in zip(*r['counts'][k])]
    assert sum(count)==N and count[0]==r['totals'][k]['success']
    return count,r['detail'][p]
def peak(p):
    q=[(evidence(v,a,p)[0][0],a,v) for v,a in panels if v in arms]
    top=max(m[0] for m in q)
    label='、'.join(f'{arms[v]} {1000*a:,} 轮' for w,a,v in q if w==top)
    gap=top-START['nh'.index(p)]
    print(f"{scales[p]}下，本次两组中最高为{label}，成功率 {rate(top)}，共失败 {N-top} 局，与 113,000 轮起点的净成功差为 {gap:+d} 局。")
    print()
    return top
def summarize(selected):
    for p in scales:
        print('## '+scales[p]+'的五库结果')
        head('轮数','数据方案','成功率','失败数','相对起点成功差','挽回','新增失败','超力','其他安全失败','纯超时')
        for a in selected:
            for v in arms:
                count,z=evidence(v,a,p)
                w,c,o,t=count
                row(f'{a*1000:,}',arms[v],rate(w),N-w,f"{z['change'][0]:+d}",z['saved'],z['lost'],c,o,t)
        print()
def intervals(stats):
    for p in scales:
        print('## '+scales[p]+'的配对比较')
        sub=stats['scales'][p]
        assert sub['seed']==970252 and sub['family']==18 and sub['draws']==5000
        head('轮数','前项','后项','净成功差','差值（百分点）','95% 同时区间')
        for k in sub['order']:
            a,v,t=k.split('_')
            j=int(a)
            y=sub['items'][k]
            w=START['nh'.index(p)] if t=='origin' else evidence(t,j,p)[0][0]
            n=evidence(v,j,p)[0][0]-w
            assert abs(y['pp']*1024-n)<1e-7
            span='不可估' if y['joint'] is None else '[{:+.4f}, {:+.4f}]'.format(*y['joint'])
            row(f'{j*1000:,}',arms[v],dict(arms,**refs).get(t,'共同起点'),f'{n:+d}',f"{y['pp']:+.4f}",span)
        print()

if __name__=='__main__':
    upto=int(sys.argv[2])
    selected=ages[:ages.index(upto)+1]
    panels={(v,a):read(v,a) for a in selected for v in (*arms,*refs)}
    print(f'# 扩大数据池并按梯度分层，续训到 {1000*upto:,} 轮')
    print()
    tops=[peak(p) for p in scales]
    gap=max(0,(N-102)-max(*START,*tops))
    if gap:
        print(f'按完整五库每档 102,400 局计，99.9% 最多允许 102 次失败。只看本表的原噪声和减半两档，包括共同起点在内，还需净减少 {gap} 次失败。')
    else:
        print('单种子已有预设点达到 99.9%，即在完整五库 102,400 局中最多失败 102 次。')
    print()
    print('原计划四组中的两种四池训练在改为四成噪声训练前尚未启动，本次保留已开跑的两组。缩小比较范围时，先前原噪声组已有部分测试结果，以下为探索性比较。两组从同一份 113,000 轮权重和优化器出发。起点原噪声成功率 99.4463%，标准差减半时为 99.7441%。测试时四成噪声的配对结果另列。续训只改数据采集量、每行使用次数和排列，原始 262,144 个训练槽全部可抽。单池每轮新收 262,144 行，双池为其两倍。全局每轮均更新 20 次，每次 65,536 行。各行按使用次数反比补权，固定参数时还原各自整池平均梯度。')
    print()
    print('评测沿用原版仿真器、原始五库和原判定，每项对应同库、同初态、同一道。挽回是从失败转为成功，新增失败是从成功转为失败。总成功差等于前者减后者。每一行都要计入新增失败。')
    print()
    summarize(selected)
    print('## 与其他取数方式同轮比较')
    print()
    print('全部按相同的测试噪声比较。单池参照使用先前的前缀安排，双池参照按相同出现次数随机排列。')
    head('轮数','噪声','比较对象','参照成功率','分层成功率','分层净成功差','超力变化','其余失败变化')
    wins=[('gsza','gsn','单池'),('gdza','gdpa','双池')]
    for a in selected:
        for k,p in scales.items():
            for left,right,label in wins:
                l=evidence(left,a,k)[0]
                r=evidence(right,a,k)[0]
                net=l[0]-r[0]
                force=l[1]-r[1]
                other=l[2]+l[3]-r[2]-r[3]
                assert net+force+other==0
                row(f'{1000*a:,}',p,label,rate(r[0]),rate(l[0]),f'{net:+d}',f'{force:+d}',f'{other:+d}')
    print()
    if upto==120:
        stats=json.loads((ROOT/'wideCompare97.json').read_text())
        assert len(stats['proof'])==15
        for f,h in stats['proof'].items(): assert sha256((ROOT/f).read_bytes()).hexdigest()==h
        print('主比较在 120,000 轮。每个噪声档把 115,000、117,000、120,000 轮合计 18 项差一起校准。在库与任务内按 37,530 个初态槽配对重抽 5,000 次，同槽的重复试次、组和轮次一起抽。单池分层与梯度单池还存在前缀安排差异。各档分开计算，区间不包含训练种子间波动。')
        print()
        intervals(stats)
    else:
        print('这是途中描述。等到 120,000 轮再一次性计算两个噪声档各 18 项同时区间。当前不按单个高点判定稳定改善。')
        print()
    print('逐局数据核验和汇总见 ranked_scale.py、ranked_panel.py、ranked_note.py。复算表中保留按任务、库和结局类别分解的同试次转移。')
