"""Summarize temporally disjoint retry labels without treating slot reuse as iid."""
import json,sys
from pathlib import Path
import numpy as np

NAMES=dict(backplain='常规',backmild='中度加密',backdeep='高度加密')
TASK=('大齿轮','16 毫米销','12 毫米销','8 毫米杆','RJ45')
AGE=('1–8','9–24','25–120','121–342')
CATS=('两次成功','一成一败','两次失败')


def pct(a,b):
    return f'{a/b*100:.2f}%' if b else '—'


def success(q):
    return f'{q[0]:,}/{sum(q):,}（{pct(q[0],sum(q))}）' if sum(q) else '—'


def combine(r,groups,task=None,age=None):
    parts=[p['groups'][c]['cells'][t][j] for p in r for c in groups
           for t in (range(5) if task is None else [task]) for j in (range(4) if age is None else [age])]
    d={k:np.sum([a[k] for a in parts],axis=0) for k in parts[0]}
    assert d['pairs'].sum()==d['eligible']<=d['next'].sum()<=d['offered'].sum()<=d['states']
    assert d['changed']==d['pairs'][0,1:].sum()+d['pairs'][1:,0].sum()
    return d


def view(p):
    return f"{p['changed']:,}/{p['eligible']:,}（{pct(p['changed'],p['eligible'])}）" if p['eligible'] else '—'


def measure(r,task=None,age=None):
    a=combine(r,[1],task,age)
    b=combine(r,[0,2],task,age)
    return view(a),view(b),pct(a['changed'],a['changed']+b['changed'])


def report(root,n):
    src=f'predict97back{n}.json'
    rsrc=f'reuse97back{n}.json'
    d=json.loads((root/src).read_bytes())
    base=json.loads((root/rsrc).read_bytes())
    assert d['steps']==32*n and d['last_eligible']==32*n-350 and d['ages']==[8,24,120]
    assert d['classes']==['SS','SF','FF'] and d['order']==['success','unsafe','timeout']
    data={}
    for name,arm in NAMES.items():
        raw=d['arms'][name]
        ref=base['arms'][name]
        assert raw['sha']==ref['sha'] and raw['actor']==ref['actor']
        data[arm]=raw['ranks']
        for p,o in zip(raw['ranks'],ref['ranks'],strict=True):
            assert p['seed']==o['seed']
            y=o['all']
            all3=combine([p],[0,1,2])
            assert all3['states']==y['repeated'] and all3['tie']==y['first_two_same_start_time']
            assert combine([p],[1])['states']==y['first_two_changed']
            assert p['written']==p['unused']+p['once']+all3['states']==y['written']
            for i in range(3):
                v=combine([p],[i])
                for k,orig in p['groups'][i]['summary'].items():
                    assert np.array_equal(v[k],orig)
    print(f'# 前两次重开一成一败，后面还会翻转吗（{n:,} 轮）\n')
    print('把两次早期结果当作标签，在同一份存档之后新开的两局上检验。只用[训练过程中自然发生的重开](RETURN_STATE_CN.md)，没有额外仿真、修改 PPO 或读取测试局。')
    if n==36:
        print('\n这份短测只检验时间顺序、计数和程序。样本少，不能用来判定筛选效果。')
    print('\n## 标签筛出的后续翻转\n')
    print('“翻转”指后一对中一局成功、另一局失败。分母是标签确定后仍有至少两次新重开的存档数。覆盖率是所有已观察到的后续翻转中，前两次就有成有败的比例。')
    print('\n| 训练数据 | 前两次一成一败 | 前两次同结果 | 覆盖率 | 按任务和局龄配平的翻转率差 | 匹配数 |')
    print('|---|---:|---:|---:|---:|---:|')
    for arm,r in data.items():
        diff=0.
        mass=0
        for rank in r:
            for t in range(5):
                for j in range(4):
                    a=combine([rank],[1],t,j)
                    b=combine([rank],[0,2],t,j)
                    if a['eligible'] and b['eligible']:
                        w=a['eligible']
                        diff+=w*(a['changed']/w-b['changed']/b['eligible'])
                        mass+=w
        norm=f'{100*diff/mass:+.2f} 个百分点' if mass else '—'
        print('|',arm,'|',' | '.join(measure(r)),'|',norm,'|',f"{mass:,}/{combine(r,[1])['eligible']:,}",'|')
    print('\n配平只在同卡、同任务、相同存档局龄档内比较。用一成一败组各格的合格存档数加权，去掉没有同结果对照的格。匹配数列给出保留量。两次结果不同只能说明该状态后续存在变化，不能识别哪个动作导致成败，也不能据此认定实训会获益。')
    print('\n## 哪些存档能被检验\n')
    print('| 数据 | 建档可用 | 未重开 | 仅一次 | 至少两次 | 前两次同刻启动 | 因启动太早跳过的额外重开 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for arm,r in data.items():
        p=combine(r,range(3))
        a=[sum(v[k] for v in r) for k in ('written','unused','once')]+[p[k] for k in ('states','tie','skipped')]
        print('|',arm,'|',' | '.join(f'{x:,}' for x in a),'|')
    print('\n按现有抽法，最早两次重开都结束后，还有多少次读档能用上标签？分母含所有用于建立标签的重开，且仅计入能看完结局的开局。\n')
    print('| 数据 | 全部重开 | 建立标签中 | 同刻或过早 | 能参考已知标签 | 占全部重开 |')
    print('|---|---:|---:|---:|---:|---:|')
    for name,arm in NAMES.items():
        r=data[arm]
        total=sum(sum(p['all']['coin_outcomes'][1]) for p in base['arms'][name]['ranks'])
        u=combine(r,range(3))
        early=sum(p['once'] for p in r)+2*u['states']
        future=total-early-u['skipped']
        assert future>=u['next'].sum()+u['eligible']
        print(f"| {arm} | {total:,} | {early:,} | {u['skipped']:,} | {future:,} | {pct(future,total)} |")
    print('\n若改动重开规则，后续的抽样次数、存档覆盖和轨迹都可能变化。这里仅清点当前记录。')
    print('\n| 数据 | 前两次 | 存档数 | 再有一次以上 | 再有两次以上（占本档） | 下一次重开成功 | 后一对翻转 |')
    print('|---|---|---:|---:|---:|---:|---:|')
    for arm,r in data.items():
        for i,c in enumerate(CATS):
            p=combine(r,[i])
            print(f"| {arm} | {c} | {p['states']:,} | {p['next'].sum():,} | {p['eligible']:,}（{pct(p['eligible'],p['states'])}） | {success(p['next'])} | {view(p)} |")
    print('\n## 标签可用后的第一次抽签\n')
    print('先按存档取标签就绪后的首次机会，再看抛硬币的结果。这里不要求后面还能重开两次。从头走保留完整时间，重开保留当时的剩余时间，所以表中两列反映训练数据的不同难度。')
    print('\n| 数据 | 前两次 | 从头走成功 | 读档成功 |')
    print('|---|---|---:|---:|')
    for arm,r in data.items():
        for i,c in enumerate(CATS):
            a,b=combine(r,[i])['offered']
            print(f'| {arm} | {c} | {success(a)} | {success(b)} |')
    print('\n## 五任务和存档局龄\n')
    print('局龄指存档帧之前已执行的动作数。分列中显示后一对的翻转数和可检验数，末列为一成一败标签对该行后续翻转的覆盖率。')
    for field,labels,title in [('task',TASK,'任务'),('age',AGE,'局龄')]:
        print(f'\n| 数据 | {title} | 前两次一成一败 | 前两次同结果 | 覆盖率 |')
        print('|---|---|---:|---:|---:|')
        for arm,r in data.items():
            for j,s in enumerate(labels):
                print('|',arm,'|',s,'|',' | '.join(measure(r,**{field:j})),'|')
    print('\n## 时序与适用范围\n')
    print('只合并同组、同卡、同一次写入的存档。同槽覆盖写入后是新存档。最初的安全失败只用于建档，未计入标签。按启动时刻取最早两次实际重开，同刻按道号排序。下一次同道重置标志这局结束。后续抽签和重开都要求启动时刻严格晚于前两局中较晚的结束时刻，同刻和在途局均排除。后一对内部允许同时启动。全段末尾 350 步不引入新样本，确保有足够时间看到结束。')
    print('\n反复被抽到、长期未被覆盖的存档更易进入后续检验。策略在更新，同槽和不同时间的样本有关联。结果描述本次训练轨迹，不能直接外推到所有初态。')
    print(f'\n[分类结果]({src}) · [复用记录]({rsrc}) · [时间核验](return_predict.py) · [汇总代码](return_predict_note.py)')


if __name__=='__main__':
    report(Path(sys.argv[1]),int(sys.argv[2]))
