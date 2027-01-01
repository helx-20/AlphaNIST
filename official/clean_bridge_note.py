"""Keep changed starts and the legacy same-slot comparison separate."""
import json
from pathlib import Path
import sys
import numpy as np
from clean_bridge import PAIR,BASE,TASKS,Z,CERT,PRIOR,GRID
from clean_noise_note import LEVELS,TITLES


def net(m):
    return int(m[:,0].sum()-m[0].sum())


def show(root):
    d=json.loads((root/'cleanBridge132.json').read_bytes())
    assert d['source']==BASE and d['screen']==CERT and d['critical']==Z
    assert d['manifest']==GRID and d['previous']==PRIOR and d['order']==list(TASKS)
    arr=[]
    for (key,job,noise),v,tag in zip(PAIR,d['rows'],('Origin','SixStart','FourStart'),strict=True):
        f=json.loads((root/('clean'+tag+'132.json')).read_bytes())
        assert f['actor']==BASE and f['scale']==noise and v['key']==key and v['job']==job and v['noise']==noise
        assert [r['current'] for r in v['records']]==[r['sha'] for r in f['rows']]
        t,m,a=[np.asarray(v[k]) for k in ('by_task','replaced','identical')]
        assert t.shape==m.shape==a.shape==(5,4,4)
        assert (t>=m+a).all() and (m>=0).all() and (a>=0).all()
        s=t.sum(0)
        assert s.tolist()==v['total'] and (t-m).sum(0).tolist()==v['retained']
        assert s.sum()==102400 and a.sum()==81920 and m.sum()==9
        assert int(s[:,0].sum())==f['counts'][1]
        assert net((t-m).sum(0))==v['change'] and v['slots']==37528
        assert np.allclose(v['ci_pp'],v['pp']+np.array([-Z,Z])*v['se_pp'],rtol=1e-12,atol=0)
        if noise==1.:
            assert f['previous']['all']['transition']==v['total']
            assert f['previous']['identical_batches']['transition']==a.sum(0).tolist()
            assert f['previous']['replaced']['transition']==m.sum(0).tolist()
        arr.append((s,t,m.sum(0),a.sum(0),v))

    print('# 换仿真器后，同一份起点模型的成功率变了吗')
    print()
    print('从同一份 84,000 轮策略出发，在新旧两种仿真设置下各测三档动作噪声。原噪声少成功 74 次，六成噪声多成功 31 次。三档都是续训前的测量。要判断在新环境里学习是否更有效，还需要看续训后的五库成绩。')
    print()
    print('## 先看五库总分')
    print()
    print('每行每版都是 102,400 局。挽回和丢失先按相同库、试次和道号计算，其中有 9 个位置换过初态。净变化等于挽回减丢失。')
    print()
    print('|动作噪声|旧成功率|新成功率|挽回|丢失|净增成功|超力次数变化|其他安全失败变化|超时变化|')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for name,(s,t,m,a,v) in zip(LEVELS,arr):
        old=s.sum(1)
        now=s.sum(0)
        diff=now-old
        print(f'|{name}|{old[0]/s.sum():.4%}|{now[0]/s.sum():.4%}|{now[0]-s[0,0]}|{old[0]-s[0,0]}|{net(s):+d}|{diff[1]:+d}|{diff[2]:+d}|{diff[3]:+d}|')

    print()
    print('## 去掉 9 次替换，只比同一个初态')
    print()
    print('第 2 列和第 3 列相加等于上表净增。每行沿用 102,391 次试次，来自 37,528 个不同初态槽。最后一列另取其中没有发生替换、整批初始观测摘要一致的 32 批，共 81,920 局。')
    print()
    print('|噪声|替换 9 次净增|沿用初态净增|沿用初态成功率差，百分点|三项 95% 同时区间，百分点|整批一致净增|')
    print('|---|---:|---:|---:|---:|---:|')
    for name,(s,t,m,a,v) in zip(LEVELS,arr):
        lo,hi=v['ci_pp']
        print(f"|{name}|{net(m):+d}|{net(s-m):+d}|{v['pp']:+.4f}|[{lo:+.4f}, {hi:+.4f}]|{net(a):+d}|")
    both=[name for name,(_,_,_,_,v) in zip(LEVELS,arr) if v['ci_pp'][0]<=0<=v['ci_pp'][1]]
    print()
    if both:
        print('、'.join(both)+'的同时区间包含零。现有评测无法确定这些档位存在稳定的升降。')
    print('在每库每任务内，将同一槽位上的成对成功差一起汇总，再减去该层平均差乘该槽试次。各槽残差的平方和乘以槽数除以槽数减一，跨 25 层相加后开方，最后除以全部沿用试次。三档用 Bonferroni 校正，区间半宽取 2.394 倍标准误。它反映初态抽样的不确定性，未覆盖训练种子或跨卡数值差异。')
    print()
    print('## 同一批任务各自贡献了多少净增成功')
    print()
    print('|任务，每档 20,480 次，含替换|原噪声|六成|四成|')
    print('|---|---:|---:|---:|')
    for i,title in enumerate(TITLES):
        print('|'+title+'|'+''.join(f'{net(z[1][i]):+d}|' for z in arr))

    cards=[sum(c['node']!='original' or int(c['after'])!=c['before'] for c in v['records']) for _,_,_,_,v in arr]
    print()
    print('## 哪些量同时变了')
    print()
    print(f'新设置启用了求解器的重复运行模式，关掉内部传感器。碰撞次序仍沿用原配置。三档分别有 {cards[0]}、{cards[1]}、{cards[2]} 个库更换机器或卡号。摩擦设置、动作限幅、每 40 毫秒末检查 50 牛的规则、375 步时限都保持不变。换掉的 9 次初态本身也会影响得分。这里比较整套设置，无法单独归因到某一项。')
    print()
    print('旧版取 noiseGrid78.json 及 noiseGrid78full.json 核验过的原件，新版由 clean_panel.py 按同一份筛查清单核对。旧版降噪通过派生模型完成，新版直接在推理时将八维标准差乘以同一倍率。clean_bridge.py 逐试次核对 30 份记录，用 cleanBridge132.json 和三份新版汇总生成本文。')


if __name__=='__main__':
    show(Path(sys.argv[1]))
