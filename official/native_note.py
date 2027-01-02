"""Read-only publisher for the original-simulator single-seed continuations."""
from pathlib import Path
from hashlib import sha256
import sys,json

ROOT=Path(sys.argv[1])
ages=(114,115,117,120)
arms={'bn':'常规单池','gsn':'梯度单池','gdna':'均分双池','gdpa':'梯度双池'}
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
    f=ROOT/f'point140{v}{a}.json'
    r=json.loads(f.read_text())
    assert r['at']==1000*a and r['arm']==v and r['trials']==N and r['slots']==37530
    assert [r['totals'][k]['success'] for k in r['order'][:2]]==START
    for j in (0,1):
        k=r['order'][2+j]
        assert k=='native'+v+'nh'[j]+str(a)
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
    q=[(evidence(v,a,p)[0][0],a,v) for v,a in panels]
    top=max(m[0] for m in q)
    label='、'.join(f'{arms[v]} {1000*a:,} 轮' for w,a,v in q if w==top)
    gap=top-START['nh'.index(p)]
    print(f"{scales[p]}下，续训点中最高为{label}，成功率 {rate(top)}，共失败 {N-top} 局，比 113,000 轮起点净增 {gap:+d} 次成功。")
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
        assert sub['seed']==140001 and sub['family']==24 and sub['draws']==5000
        head('轮数','前项','后项','净成功差','差值（百分点）','95% 同时区间')
        for k in sub['order']:
            a,v,t=k.split('_')
            j=int(a)
            y=sub['items'][k]
            w=START['nh'.index(p)] if t=='origin' else evidence(t,j,p)[0][0]
            n=evidence(v,j,p)[0][0]-w
            assert abs(y['pp']*1024-n)<1e-7
            span='不可估' if y['joint'] is None else '[{:+.4f}, {:+.4f}]'.format(*y['joint'])
            row(f'{j*1000:,}',arms[v],arms.get(t,'共同起点'),f'{n:+d}',f"{y['pp']:+.4f}",span)
        print()

if __name__=='__main__':
    upto=int(sys.argv[2])
    selected=ages[:ages.index(upto)+1]
    panels={(v,a):read(v,a) for a in selected for v in arms}
    print(f'# 从 11.3 万轮最佳模型用原版仿真器续训到 {1000*upto:,} 轮')
    print()
    tops=[peak(p) for p in scales]
    gap=max(0,(N-102)-max(*START,*tops))
    if gap:
        print(f'按完整五库每档 102,400 局计，99.9% 最多允许 102 次失败。只看本表的原噪声和减半两档，包括共同起点在内，还需净减少 {gap} 次失败。')
    else:
        print('单种子已有预设点达到 99.9%，即在完整五库 102,400 局中最多失败 102 次。')
    print()
    print('四组从同一份 113,000 轮权重和优化器出发。起点原噪声成功率 99.4463%，标准差减半时为 99.7441%。另外两次探索中补测的更低噪声和交叉替换副本不参加本表比较。续训只改数据采集量、每行使用次数和排列，原始 262,144 个训练槽全部可抽。单池每轮新收 262,144 行，双池为其两倍。全局每轮均更新 20 次，每次 65,536 行。各行按使用次数反比补权，固定参数时还原各自整池平均梯度。')
    print()
    print('评测沿用原版仿真器、原始五库和原判定，每项对应同库、同初态、同一道。挽回是从失败转为成功，新增失败是从成功转为失败。总成功差等于前者减后者。每一行都要计入新增失败。')
    print()
    summarize(selected)
    if upto==120:
        stats=json.loads((ROOT/'nativeCompare140.json').read_text())
        assert len(stats['proof'])==16
        for f,h in stats['proof'].items(): assert sha256((ROOT/f).read_bytes()).hexdigest()==h
        print('主比较在 120,000 轮。每个噪声档把 115,000、117,000、120,000 轮合计 24 项差一起校准。在库与任务内按 37,530 个初态槽配对重抽 5,000 次，同槽的重复试次、组和轮次一起抽。114,000 轮仅展示。各档分开计算，区间不包含训练种子间波动。')
        print()
        intervals(stats)
    else:
        print('这是途中描述。等到 120,000 轮再一次性计算两个噪声档各 24 项同时区间。当前不按单个高点判定稳定改善。')
        print()
    print('逐局数据核验和汇总见 native_scale.py、native_panel.py、native_note.py。复算表中保留按任务、库和结局类别分解的同试次转移。')
