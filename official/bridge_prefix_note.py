"""Report changes in the subset that never used the later policy."""
import json,hashlib,sys
from pathlib import Path
from beta_note import LABEL,BETA
from bridge_note import row,table,sign,check


def unpack(m):
    return sum(map(sum,m)),m[1][0]+m[2][0],m[0][1]+m[0][2]


def total(table_):
    rows=[unpack(r) for r in table_]
    return tuple(map(sum,zip(*rows,strict=True)))


def batch(d,N):
    r=d['summary']
    a=d['by_prefix']
    assert set(a)==set('0123')
    w=r['cross']
    assert total(w)[0]==N
    for k,parts in enumerate(w):
        assert len(a[str(k)])==4
        for idx,y in enumerate(a[str(k)]):
            assert unpack(y['cross'])[0]==y['n'] and y['starts']<=y['changed']<=y['n']
            assert y['large']<=y['changed'] and y['changed']==(0 if idx%2 else y['n'])
        for i in range(3):
            for j in range(3):
                assert parts[i][j]==sum(y['cross'][i][j] for y in a[str(k)])
    no=total(w[::2])
    yes=total(w[1::2])
    assert no[1:]==(r['route_saved_no_switch'],r['route_lost_no_switch']) and yes[0]==r['route_used']
    return no,yes


def emit(docs,label):
    print(f'# {label}，成败变化有多少发生在没有接管的试次？\n')
    print('同卡复测时，有些试次始终用原模型，结局仍然改变。先把这些试次分出来，再检查第一次接管之前两次仿真的关键度读数能否逐帧对上。以下是计数分解，无法从某一格单独推断接管能救多少局。')
    for phase,N,title in [('test',102400,'五库'),('confirm',40960,'确认库')]:
        print(f'\n## {title}同槽逐局配对，每个条件 {N:,} 局\n')
        table('采样方法','熵系数','未接管挽回','未接管丢失','未接管净差','接管后挽回','接管后丢失','接管净差','合计净差')
        for name,q in docs.items():
            v=name[:4]
            (_,a,b),(_,c,e)=batch(q[phase],N)
            row(LABEL[v],BETA[v],a,b,sign(a-b),c,e,sign(c-e),sign(a-b+c-e))
    print('\n## 五库里，原路径和路由路径的触发情况\n')
    print('原路径指从头到尾只用起点模型，把它每步动作前的关键度与该组锁定阈值比较。路由路径指允许按阈值切换模型的另一次仿真。两种标记都发生在实际轨迹上，无法在开局时预先知道。\n')
    table('采样方法','熵系数','原路径过线','路由接管','试次','挽回','新增失败','净成功差')
    for name,q in docs.items():
        v=name[:4]
        for k,m in enumerate(q['test']['summary']['cross']):
            n,a,b=unpack(m)
            row(LABEL[v],BETA[v],'是' if k>=2 else '否','是' if k%2 else '否',f'{n:,}',a,b,sign(a-b))
    print('\n## 首次接管以前，两次关键度序列是否一致？\n')
    print('比较从第一帧到两条路径中较早触发的那一帧，包含作出切换决定时的读数。若此前已有一局结束，比较到较早的终止步。按浮点读数逐位比较，同时数绝对差超过百万分之一的试次。最后三列限定两边同一步首次触发且到该帧的读数逐位相同。\n')
    table('采样方法','熵系数','首帧不同','比较段有差异','差异超百万分之一','同分同刻触发','其中挽回','其中丢失')
    for name,q in docs.items():
        v=name[:4]
        cells=q['test']['by_prefix']
        def count(k):return sum(r[k] for g in cells.values() for r in g)
        row(LABEL[v],BETA[v],*(f'{count(k):,}' for k in ('starts','changed','large')),*unpack(cells['3'][3]['cross']))
    print('\n## 怎么读这些数？\n')
    print('同库、同槽、同道和同卡的配对能对齐开局。重新仿真时，后续观测和关键度仍可能出现差异。未接管那一格也有成败翻转，说明不能把所有挽回都计作新模型的功劳。关键度是单个数值，逐帧相同也不能证明完整物理状态相同。不同读数本身无法定位误差来源。判断整体是否有收益，仍应看全部试次的净成功差和配对区间。')


def read(folder,tag):
    d=json.loads((folder/f'prefix141{tag}.json').read_bytes())
    for name,q in d.items():
        f=folder/f'bridge{name}.json'
        assert q['sha']==hashlib.sha256(f.read_bytes()).hexdigest()
        m=json.loads(f.read_bytes())
        check(m,name[:4],int(name[4:]))
        assert q['name']==name and q['level']==m['level']
        for k in ('test','confirm'):
            assert q[k]['summary']==m['reach'][k]
            _,a,b=total(q[k]['summary']['cross'])
            assert a-b==m[k]['paired']['high_old']['net']
    return d


if __name__=='__main__':
    folder,tag=Path(sys.argv[1]),sys.argv[2]
    age=int(tag[-3:])
    from beta_note import OPEN,LOW,ZERO
    vs=OPEN if tag.startswith('orig') else tuple(v for g in zip(OPEN,LOW,ZERO,strict=True) for v in g if age==114 or v not in ZERO)
    d=read(folder,tag)
    keys=[v+str(age) for v in vs]
    assert sorted(keys)==sorted(d)
    emit({n:d[n] for n in keys},f'{age},000 轮'+('原熵系数组' if tag.startswith('orig') else '熵系数对照'))
