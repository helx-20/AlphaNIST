"""Read two independent comparisons of extra-data training, with paired transitions."""
import json
from pathlib import Path
import sys

from clean_even import TASKS, SEED, PAIRS, CUTS, NAMES, AGES, CERT, ORIGINAL, digest

SCALES=(('Native',1,'原噪声'),('Half',.5,'五成噪声'))
REFERENCES=('起点','常规续训','单池按梯度分配')
N=102400
MODELS=['w113']+[m+str(i) for m in NAMES for i in AGES]
SOURCES=((0,0),(1,2),(3,4))
HEADING=('11.4 万轮','11.5 万轮','两点平均')
METHODS=('起点','常规续训','单池按梯度分配','双池近均分')


def show(item):
    a=item['joint']
    if a is None:
        return f"{item['pp']:+.4f}（区间不可估）"
    return f"{item['pp']:+.4f} [{a[0]:+.4f}, {a[1]:+.4f}]"


def verify(d,scale):
    assert d['scale']==scale and d['family']==9 and d['trials']==N and d['slots']==37529
    assert d['screen']==CERT and d['seed']==SEED and d['draws']==5000
    assert d['labels']==['success','force','other_safety','timeout']
    runs=d['runs']
    assert set(runs)==set(MODELS) and runs['w113']['actor']==ORIGINAL
    assert len({r['actor'] for r in runs.values()})==7
    counts=[runs[m]['counts'] for m in MODELS]
    for m,x in zip(MODELS,counts,strict=True):
        assert len(x)==4 and sum(x)==N and min(x)>=0
        assert runs[m]['pass_target']==(x[0]>=102298)
        assert len(runs[m]['files'])==5
    assert set(d['items'])=={p+'_'+q for p in PAIRS for q in CUTS}
    assert set(d['pairs'])=={p+'_'+q for p in PAIRS for q in CUTS[:-1]}
    for p,ix in zip(PAIRS,SOURCES,strict=True):
        total=0
        for h,src in enumerate(ix):
            name=p+'_'+CUTS[h]
            a=d['pairs'][name]
            left=counts[src]
            right=counts[5+h]
            grid=a['matrix']
            assert set(a['by_task'])==set(TASKS)
            assert len(a['by_bank'])==5
            assert [sum(r) for r in grid]==left and [sum(c) for c in zip(*grid)]==right
            assert a['saved']==right[0]-grid[0][0] and a['lost']==left[0]-grid[0][0]
            assert a['both']==N-right[0]-a['lost']
            assert all(sum(map(sum,v['matrix']))==20480 for v in a['by_task'].values())
            for j in range(4):
                assert a['change'][j]==right[j]-left[j]==sum(r['change'][j] for r in a['by_task'].values())
                for k in range(4):
                    assert grid[j][k]==sum(r['matrix'][j][k] for r in a['by_task'].values())
            assert a['change'][0]==sum(a['by_bank'])==a['saved']-a['lost']
            assert abs(d['items'][name]['pp']*1024-a['change'][0])<1.e-7
            total+=a['change'][0]
        assert abs(d['items'][p+'_average']['pp']*2048-total)<1.e-7
    return [runs[m]['actor'] for m in MODELS]


def render(groups):
    assert len(groups)==2
    a,b=[verify(d,s) for d,(_,s,_) in zip(groups,SCALES,strict=True)]
    assert a==b
    print('# 11.3 万轮后，多采一倍数据并均匀分配能否提高成功率？\n')
    for d,(_,_,label) in zip(groups,SCALES,strict=True):
        last=d['runs'][MODELS[6]]['counts'][0]
        x,y,z=(d['items'][p+'_average'] for p in PAIRS)
        good=sum(d['runs'][k]['pass_target'] for k in MODELS[5:])
        print(f"**{label}**　双池近均分在 11.5 万轮成功 {last:,} 局（{last/1024:.4f}%），两个点中有 {good} 个达到 99.9%。两点平均相对常规续训 {show(y)} 个百分点，相对起点 {show(x)} 个百分点。\n")
    print('四卡组每轮采到 524,288 行，每行随机分配到 2 或 3 个小批，出现时乘以 2.5 除以次数。常规组与单池按梯度分配组每轮各采到 262,144 行。三组都接续同一模型和 Adam，都做 20 次更新，每批 65,536 行，训练噪声相同。双池组多用一倍仿真步，2,000 轮合计 1,048,576,000 步。\n')
    print('固定参数、数据池和标准化结果时，双池组每个小批的梯度期望等于这个池的平均梯度。20 次更新中参数会变，不能据此推断最后的参数位移相同。\n')
    for d,(_,_,label) in zip(groups,SCALES,strict=True):
        print(f'## {label}，五库合计 102,400 局\n')
        print('|训练方法|轮次|成功率|总失败|超力|其他安全失败|纯超时|到 99.9% 还要少失败|')
        print('|---|---:|---:|---:|---:|---:|---:|---:|')
        for i,m in enumerate(MODELS):
            n,f,o,t=d['runs'][m]['counts']
            age=AGES[(i-1)%2] if i else 113000
            print(f'|{METHODS[(i+1)//2]}|{age:,}|{n/1024:.4f}%|{N-n}|{f}|{o}|{t}|{max(0,N-n-102)}|')
        print('\n### 双池近均分相对各参照的配对差\n')
        print('|参照|轮次|挽回|丢失|两边都失败|净增成功|成功率差与同时 95% 区间（百分点）|')
        print('|---|---|---:|---:|---:|---:|---:|')
        for p,name in zip(PAIRS,REFERENCES,strict=True):
            for q,tag in zip(CUTS,HEADING,strict=True):
                k=p+'_'+q
                i=d['items'][k]
                if q=='average':
                    print(f"|{name}|{tag}|—|—|—|{i['pp']*1024:+.1f}|{show(i)}|")
                else:
                    g=d['pairs'][k]
                    print(f"|{name}|{tag}|{g['saved']}|{g['lost']}|{g['both']}|{g['change'][0]:+}|{show(i)}|")
        print('\n### 同一比较下的各任务净增成功局数\n')
        print('|参照|轮次|大齿轮|16 毫米销|12 毫米销|8 毫米杆|RJ45|')
        print('|---|---|---:|---:|---:|---:|---:|')
        for p,name in zip(PAIRS,REFERENCES,strict=True):
            for q,tag in zip(CUTS[:-1],HEADING[:-1],strict=True):
                r=d['pairs'][p+'_'+q]['by_task']
                print(f'|{name}|{tag}|'+''.join(f"{r[k]['change'][0]:+}|" for k in TASKS))
        print()
        if not d['matched_initial']:
            print('指定初态槽和试次一致，跨设备首帧摘要有差异，设备差异可能影响结果。\n')
    print('## 统计范围\n')
    print('两档测试用相同的七份模型，五成噪声仅在评测时把每个模型自己的动作标准差减半。修正版仿真器的 37,529 个初态按五库和五项任务分层，同槽的重复试次、各组和两个轮次一起抽，重复 5,000 次。每档的 9 项比较分别控制同时 95% 区间，种子 135003。区间只反映初态抽样波动，不包含不同训练种子的差异。')


def main(root):
    docs=[]
    for part,_,_ in SCALES:
        f='cleanEven135'+part
        d=json.loads((root/(f+'.json')).read_bytes())
        assert digest(root/(f+'Plan.json'))==d['plan']
        docs.append(d)
    render(docs)


if __name__=='__main__':
    main(Path(sys.argv[1]))
