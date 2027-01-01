"""Three paired evaluations of the same pre-continuation actor, on the repaired simulator."""
import json
import sys
from pathlib import Path

TITLES=('大齿轮','16 毫米销','12 毫米销','8 毫米圆杆','RJ45')
LEVELS=('原噪声','六成噪声','四成噪声')
PARAMS=(1.,.6,.4)
N=102400


def check(a,b,x,y):
    assert a['counts']==x['counts'] and b['counts']==y['counts']
    assert [x['actor'],y['actor']]==[a['actor'],b['actor']]
    assert [x['scale'],y['scale']]==[a['scale'],b['scale']]
    assert a['sha']==[v['sha'] for v in x['rows']] and b['sha']==[v['sha'] for v in y['rows']]


def inspect(m,n=N):
    mat=m['matrix']
    assert len(mat)==4 and all(len(r)==4 and min(r)>=0 for r in mat)
    assert m['n']==sum(map(sum,mat))==n
    assert sum(mat[0])==m['old'] and sum(r[0] for r in mat)==m['new']
    assert m['saved']-m['lost']==m['new']-m['old']==m['change'][0]
    assert m['saved']==m['new']-mat[0][0] and m['lost']==m['old']-mat[0][0]
    assert m['common_failure']==n-m['old']-m['saved']
    assert list(map(sum,m['force']))==[sum(mat[1]),sum(r[1] for r in mat)]
    assert abs(m['pp']-100*(m['new']-m['old'])/n)<1e-10


def data(root):
    read=lambda f:json.loads((root/f).read_text())
    src=[read('clean'+k+'132.json') for k in ('Origin','SixStart','FourStart')]
    keys=src[0]['order']
    for j,p in enumerate(src):
        assert p['scale']==PARAMS[j] and p['actor']==src[0]['actor'] and p['screen']==src[0]['screen']
        assert p['order']==keys and p['counts'][0]==N and p['distinct']==37529
        assert len(p['tasks'])==len(p['rows'])==5
        for k in range(8):
            assert p['counts'][k]==sum(u[k] for u in p['tasks'])==sum(v['counts'][k] for v in p['rows'])
        assert sum(v['redrawn'] for v in p['rows'])==9
    pairs={}
    for i,j,tag in [(0,1,'Reduced'),(0,2,'Four'),(1,2,'SixFour')]:
        f=read('clean'+tag+'132.json')
        assert f['screen']==src[0]['screen'] and f['comparable'] and len(f['changed_device'])==5
        assert f['levels']==['success','force','other_safety','timeout']
        check(*f['panels'],src[i],src[j])
        inspect(f['all'])
        for t,key in enumerate(keys):
            r=f['tasks'][key]
            inspect(r,N//5)
            assert [r['old'],r['new']]==[v['tasks'][t][1] for v in (src[i],src[j])]
        pairs[i,j]=f
    assert pairs[0,1]['all']['force'][0]==pairs[0,2]['all']['force'][0]
    assert pairs[0,1]['all']['force'][1]==pairs[1,2]['all']['force'][0]
    assert pairs[0,2]['all']['force'][1]==pairs[1,2]['all']['force'][1]
    return src,pairs


def show(src,pairs):
    keys=src[0]['order']
    d=[v['counts'] for v in src]
    print('# 续训前的同一模型，减小动作噪声能解决多少失败')
    print()
    print("在改进后的仿真器上，用同一个 84,000 轮模型做三次五库评测。只改变推理时动作分布的标准差。原噪声和六成噪声是后续比较基准，四成噪声作为补充。每档 102,400 次最多允许 102 次失败，才达到 99.9%。")
    print()
    print('|动作噪声|成功率|成功|超力|其他安全失败|纯超时|失败合计|距目标还要少失败|')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for t,(n,ok,f,_,_,late,bad,fail) in zip(LEVELS,d,strict=True):
        print(f'|{t}|{ok/n:.4%}|{ok:,}|{f:,}|{bad-f:,}|{late:,}|{fail:,}|{max(fail-102,0):,}|')
    print()
    print('## 同一初态和道号下，挽回和丢失各有多少')
    print()
    print('挽回指前一档失败、后一档成功，丢失指相反的情况。净增成功等于挽回减丢失。两次都失败的判定原因可以不同。')
    print()
    print('|前一档到后一档|挽回|丢失|两次都失败|净增成功|成功率差，百分点|单项 95% 区间，百分点|')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for (i,j),z in pairs.items():
        m=z['all']
        a,b=m['ci95_pp']
        print(f"|{LEVELS[i]}到{LEVELS[j]}|{m['saved']:,}|{m['lost']:,}|{m['common_failure']:,}|{m['change'][0]:+,}|{m['pp']:+.4f}|[{a:+.4f}, {b:+.4f}]|")
    print()
    print('## 各任务失败数，每项每档 20,480 次')
    print()
    print('|任务|原噪声|六成|四成|六成到四成挽回|六成到四成丢失|净增成功|')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for u,(name,key) in enumerate(zip(TITLES,keys,strict=True)):
        a,b,c=[v['tasks'][u][-1] for v in src]
        r=pairs[1,2]['tasks'][key]
        print(f"|{name}|{a}|{b}|{c}|{r['saved']}|{r['lost']}|{b-c:+d}|")
    print()
    print('## 超力发生在哪个阶段')
    print()
    print('|噪声|第 1–8 步|第 9–32 步|第 33–375 步|')
    print('|---|---:|---:|---:|')
    for name,band in zip(LEVELS,pairs[0,1]['all']['force']+pairs[1,2]['all']['force'][1:],strict=True):
        print(f'|{name}|{band[0]}|{band[1]}|{band[2]}|')
    print()
    print('## 比较的边界')
    print()
    devices=[sum(v['changed_device']) for v in pairs.values()]
    print(f'五库逐试次对齐。每档覆盖 37,529 个不同初态槽，剔除机械筛查未过的初态后，9 次替换在三档完全相同。动作限幅、每 40 毫秒末的 50 牛判定和 375 步上限相同。三行配对比较依次有 {devices[0]}、{devices[1]}、{devices[2]} 个库使用了不同机器或卡号。因此差异中可能含设备数值影响。')
    print()
    print('每库每任务内按初态槽聚类，用成对成功率差的标准误构造单项正态区间。区间反映评测初态的不确定性，未校正多重比较，也未包含训练种子的波动。模型参数完全相同，这几档之间的变化只能说明评测表现，不能算作训练提升。')
    print()
    print(f"模型摘要 {src[0]['actor'][:12]}，筛查摘要 {src[0]['screen'][:12]}。逐库记录用 clean_panel.py 复核，差值用 clean_pair.py 计算，表格由 clean_noise_note.py 从六份汇总生成。")


if __name__=='__main__':
    show(*data(Path(sys.argv[1])))
