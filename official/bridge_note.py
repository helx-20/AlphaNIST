"""Report the locked, native-simulator 0.4-noise continuation on the seven held-out banks."""
import json
from pathlib import Path
import sys

N=102400
VALID=40960
CARDS=['j0','j1','j2','j3','j0','j1','j2']
ARMS={'fnhb':'只按二范数','fcha':'加初态重采样','ffhb':'再加分裂'}
ENDPOINTS={'old':'全程原模型','new':'全程续训','high':'按步路由'}
TASKS=('大齿轮','16 毫米销','12 毫米销','8 毫米圆杆','RJ45')


def row(*x):print('| '+' | '.join(map(str,x))+' |')


def table(*x):
    row(*x)
    row('---',*['---:']*(len(x)-1))


def rate(n,total=N):return f'{100*n/total:.4f}%'


def sign(n):return f'{n:+,d}'


def ci(d,key):
    q=d['stats']['items']['test_'+key+'_success']
    net=d['test']['paired'][key]['net']
    assert abs(q['pp']*1024-net)<1.e-6
    if q['joint'] is None:return sign(net)+' [不可估]'
    a,b=q['joint']
    return f'{net:+d} [{a*1024:+.1f}, {b*1024:+.1f}]'


def check(d,v,a):
    assert d['name']==v+str(a) and d['stats']['family']==18 and d['draws']==5000
    assert d['test']['trials']==N and d['test']['distinct']==37530 and d['confirm']['trials']==VALID
    assert len(d['rows'])==8 and d['rates']==[.005,.02,.1,.35,.7,.95]
    assert [z['code'] for z in d['rows']]==[f'p{i}' for i in range(6)]+['new','old']
    assert d['cards'] in [[h+str(i),h+str(i+1)] for h in ('j','h') for i in range(0,8,2)]
    tie=lambda i:(d['rows'][i]['success'],-d['rows'][i]['new']/d['rows'][i]['actions'],d['rows'][i]['level'])
    sel=max(range(6),key=tie)
    assert sel==d['winner'] and d['rows'][sel]['level']==d['level']
    assert d['including_endpoints']==d['rows'][max(range(8),key=tie)]['code']
    for part,t,cards in [('confirm',VALID,CARDS[:2]),('test',N,CARDS[2:])]:
        k=d[part]
        assert set(d['records'][part])==set(k['groups'])==set(ENDPOINTS)
        assert set(k['paired'])=={'new_old','high_new','high_old'}
        for code,r in d['records'][part].items():
            assert [b['spec']['card'] for b in r]==cards
            assert all(b['spec']['factor']==.4 and b['spec']['code']==code for b in r)
            assert all(b['spec']['risk']==d['risk'] and b['spec']['old']==d['old'] for b in r)
            if code=='high':assert all(b['spec']['level']==d['level'] for b in r)
            if code!='old':assert all(b['spec']['lock']==d['lock'] and b['spec']['new']==d['model'] for b in r)
            counts=[sum(y) for y in zip(*[b['counts'] for b in r],strict=True)]
            assert counts==k['groups'][code]['counts'] and sum(counts)==t
            assert [b['counts'] for b in r]==k['groups'][code]['by_bank']
            assert counts==[sum(col) for col in zip(*k['groups'][code]['by_task'],strict=True)]
        for p,z in k['paired'].items():
            x,y=p.split('_')
            assert [sum(row) for row in z['matrix']]==k['groups'][y]['counts']
            assert list(map(sum,zip(*z['matrix'])))==k['groups'][x]['counts']
            assert z['saved']==sum(row[0] for row in z['matrix'][1:]) and z['lost']==sum(z['matrix'][0][1:])
            assert z['net']==z['saved']-z['lost']==k['groups'][x]['counts'][0]-k['groups'][y]['counts'][0]
        w=d['reach'][part]
        assert w['old_fail_flagged']+w['old_fail_unflagged']==t-k['groups']['old']['counts'][0]


def report(root,a):
    assert a in (114,115,117,119,120)
    docs={k:json.loads((root/f'bridge{k}{a}.json').read_text()) for k in ARMS}
    for v,d in docs.items():check(d,v,a)
    ref=next(iter(docs.values()))
    for d in docs.values():
        for k in ('grid','old','risk','rates'):assert d[k]==ref[k]
        for part in ('test','confirm'):
            assert d['records'][part]['old']==ref['records'][part]['old']
    old=ref['test']['groups']['old']['counts'][0]
    scored=[(d['test']['groups'][c]['counts'][0],v,c) for v,d in docs.items() for c in ('new','high')]
    best=max(r[0] for r in scored)
    choices='、'.join(ARMS[v]+'（'+ENDPOINTS[c]+'）' for n,v,c in scored if n==best)
    print(f'# 四成噪声续训到 {a:,},000 轮，路由能否提高成功率？\n')
    print(f'这次三组续训中，{choices}的五库成功率最高，为 **{rate(best)}**，失败 {N-best} 局。同卡重测的 113,000 轮原模型为 {rate(old)}，失败 {N-old} 局。净成功差为 {sign(best-old)} 局。')
    assert N==102400 and old==102120
    print(f'\n113,000 轮模型在原机上以 0.4 倍噪声测得 102,148 / 102,400（99.7539%），这是历史起点。上面的最优值比历史起点相差 {sign(best-102148)} 局。统计区间均按同卡复测的 102,120 局成功配对计算。')
    if N-best<=102:print('该点达到单种子 99.9% 的目标。')
    else:print(f'要达到 99.9%，该点还需净减少 {N-best-102} 次失败。')
    print('\n三组从同一模型出发。第一组每个小批前按当前策略梯度二范数有放回抽样并补权。第二组额外按关键度重采初态。第三组再对未结束的高关键度状态分裂。原模型和续训模型都按各自标准差的 0.4 倍出动作。使用原版仿真器、原始五库和原判定，每个条件 102,400 局，对应 37,530 个不同初态。')
    print('\n## 五库成功率和失败类型\n')
    table('训练设置','测试方法','成功率','失败','安全失败','纯超时','挽回','新增失败')
    b=ref['test']['groups']['old']['counts']
    row('113,000 轮同卡对照','全程原模型',rate(old),N-old,b[1],b[2],'—','—')
    for v,d in docs.items():
        for c in ('new','high'):
            n,f,t=d['test']['groups'][c]['counts']
            p=d['test']['paired'][c+'_old']
            row(ARMS[v],ENDPOINTS[c],rate(n),N-n,f,t,p['saved'],p['lost'])
    print('\n挽回指同卡对照失败、本次成功。新增失败指同卡对照成功、本次失败。同一局的差额才计入净增。')
    print('\n## 每种测试方法净增多少局\n')
    table('训练设置','续训减原模型','路由减原模型','路由减续训')
    for v,d in docs.items():
        row(ARMS[v],*(ci(d,k) for k in ('new_old','high_old','high_new')))
    print('\n方括号是同一训练组、同一轮数下，确认库和测试库三种比较、三种结局共 18 项的 95% 同时区间，单位为局。按库和任务分层，在初态内保留全部重复试次，配对重抽 5,000 次。区间只反映评测初态的不确定性。跨训练组挑出的最高值作为描述，各组只有一条训练轨迹。')
    print('\n## 路由怎样选，接管了多少动作\n')
    table('训练设置','关键度阈值','选阈值时最佳方案','确认库净增','测试接管动作','接管过的局','原失败中过线局')
    for v,d in docs.items():
        r=d['records']['test']['high']
        w=d['reach']['test']
        best_code=ENDPOINTS.get(d['including_endpoints'],'按步路由')
        assert w['route_used']==sum(k['used'] for k in r)
        row(ARMS[v],f"{d['level']:.6f}",best_code,sign(d['confirm']['paired']['high_old']['net']),
            rate(sum(k['new'] for k in r),sum(k['actions'] for k in r)),w['route_used'],str(w['old_fail_flagged'])+' / '+str(N-old))
    print('\n每步出动作前，如果关键度严格超过阈值，就用续训模型，否则用原模型。先用两个验证库在六个路由阈值中选成功数最多的，并列时优先让新模型少接管。表中另列允许全程用同一个模型时的最佳方案。确认库是另外两个库，共 40,960 局，净增以全程原模型为参照。确认库和五库都不参与选阈值。')
    print('\n## 各任务相对原模型多成功多少局\n')
    table('训练设置','测试方法',*TASKS)
    base=ref['test']['groups']['old']['by_task']
    for v,d in docs.items():
        for c in ('new','high'):
            vals=[n[0]-b[0] for n,b in zip(d['test']['groups'][c]['by_task'],base,strict=True)]
            assert sum(vals)==d['test']['paired'][c+'_old']['net']
            row(ARMS[v],ENDPOINTS[c],*map(sign,vals))
    print('\n## 同一次试验中路由与原策略的分歧\n')
    table('训练设置','原路径过线局','实测接管局','原失败未过线','未接管却挽回','未接管却新增失败')
    for v,d in docs.items():
        w=d['reach']['test']
        row(ARMS[v],*(w[k] for k in ('old_flagged','route_used','old_fail_unflagged','route_saved_no_switch','route_lost_no_switch')))
    print('\n原路径过线按全程原模型那次记录计算。即使同卡同初态，重新仿真也可能产生差别。上表单列未发生接管却改变成败的试次，整组差值不能全部归因于接管动作。')


if __name__=='__main__':report(Path(sys.argv[1]),int(sys.argv[2]))
