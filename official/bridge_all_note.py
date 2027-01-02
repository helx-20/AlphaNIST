"""Compare all settings without using any of the five test banks to fit a gate."""
import json,hashlib,sys
from pathlib import Path
from bridge_note import row,table,ARMS,ENDPOINTS,N,sign,rate,TASKS,check

CODES=('new','high')


def display(x,k,net=True):
    m=x['stats']['items'][k]
    d=x['paired'][k]['net']
    assert abs(m['pp']*1024-d)<1.e-6
    value=sign(d)+' ' if net else ''
    if m['joint'] is None:return value+'不可估'
    a,b=m['joint']
    return value+f'[{1024*a:+.1f}, {1024*b:+.1f}]'


def generate(x,source):
    assert x['trials']==N and x['draws']==5000 and x['stats']['family']==71
    res=x['paired']
    assert x['ages']==[114,115,117,119,120]
    n0=N-x['old_fail']
    assert N==102400 and n0==102120
    def n(v,c,a):
        return n0+res[f'{a}_{v}_{c}_old']['net']
    def winner(ages):
        scores=[(n(v,c,a),a,v,c) for a in ages for v in ARMS for c in CODES]
        best=max(k[0] for k in scores)
        desc='、'.join(f'{a},000 轮{ARMS[v]}组的{ENDPOINTS[c]}' for m,a,v,c in scores if m==best)
        return best,desc
    b,label=winner([120])
    mx,arg=winner(x['ages'])
    print('# 训练到 12 万轮后，梯度二范数重采样、关键度和分裂各带来多少变化？\n')
    print(f'**终点结果**　{label}的成功率最高，为 **{rate(b)}**，失败 {N-b} 局，比同卡对照净成功差为 {sign(b-n0)} 局，比历史起点相差 {sign(b-102148)} 局。')
    print(f'\n**全程单点**　五个轮次、三种训练方法和两种测试方式中，{arg}最高，成功率 {rate(mx)}，失败 {N-mx} 局。')
    if N-mx<=102:print('在这组固定试次上达到 99.9%。')
    else:print(f'按 102,400 局最多失败 102 局的标准，距离 99.9% 还需净减少 {N-mx-102} 次失败。')
    print(f'\n113,000 轮模型在原机上以 0.4 倍噪声测得 102,148 / 102,400（99.7539%），这是历史起点。逐局配对统一使用本轮同卡复测的 {rate(n0)}，失败 {N-n0} 局。各组使用一条续训轨迹。终点预先指定，过程中最高值是回顾性描述。每个点都在原版仿真器、相同五库和原判定上评测。训练和评测均用各自标准差的 0.4 倍。')
    print('\n## 五个轮次的成功率\n')
    table('数据处理','测试方式',*(f'{a},000 轮' for a in x['ages']))
    for v in ARMS:
        for c in CODES:row(ARMS[v],ENDPOINTS[c],*(rate(n(v,c,a)) for a in x['ages']))
    print('\n每组都在每个小批前按当前策略梯度二范数重新抽样并补权。第二组加了按关键度抽初态，第三组在第二组基础上增加 32 步段首分裂。按步路由会在动作前用关键度决定本步执行原模型还是新模型。每个模型仅用两个单独的验证库选路由阈值，另两个确认库只评分。')
    print('\n## 12 万轮时，哪些改变带来了净增？\n')
    table('比较','挽回','新增失败','净增及同时区间','安全失败变化','纯超时变化')
    def show(label,k):
        p=res[k]
        m=p['matrix']
        d=[sum(r[j] for r in m)-sum(m[j]) for j in range(3)]
        assert d[0]==p['net']==p['saved']-p['lost'] and sum(d)==0
        row(label,p['saved'],p['lost'],display(x,k),sign(d[1]),sign(d[2]))
    for v,t in ARMS.items():
        for k,desc in [('new_old','续训减同卡对照'),('high_old','路由减同卡对照'),('high_new','路由减续训')]:
            show(t+'，'+desc,'120_'+v+'_'+k)
    for a,b,desc in [('fcha','fnhb','增加初态重采样'),('ffhb','fcha','再加分裂')]:
        for c in CODES:show(desc+'，'+ENDPOINTS[c],f'120_{a}_{b}_{c}')
    print('\n挽回指比较对象失败、改后成功。新增失败为相反方向。两者相减等于净增。按步路由各自使用验证选出的阈值，比较的是整个方案。单独比较训练方案时看全程续训这一行。')
    print('\n## 从 115,000 到 120,000 轮还有没有进步？\n')
    table('训练设置','测试方式','净增及同时区间',*TASKS)
    for v,t in ARMS.items():
        for c in CODES:
            k=f'change_{v}_{c}'
            delta=[sum(r[0] for r in m)-sum(m[0]) for m in res[k]['by_task']]
            assert sum(delta)==n(v,c,120)-n(v,c,115)==res[k]['net']
            row(t,ENDPOINTS[c],display(x,k),*map(sign,delta))
    print('\n## 终点之前四个轮次的对照\n')
    table('轮次与训练','续训减同卡对照','路由减同卡对照','路由减续训')
    for a in x['ages'][:-1]:
        for v,t in ARMS.items():
            row(f'{a},000　{t}',*(display(x,f'{a}_{v}_{k}') for k in ('new_old','high_old','high_new')))
    print()
    table('轮次与测试','增加初态重采样','再加分裂')
    for a in x['ages'][:-1]:
        for c in CODES:
            row(f'{a},000　'+ENDPOINTS[c],display(x,f'{a}_fcha_fnhb_{c}'),display(x,f'{a}_ffhb_fcha_{c}'))
    print('\n## 路由接管范围与未接管时的变化\n')
    table('轮次与训练','阈值','接管动作比例','接管局数','未接管却挽回','未接管却新增失败')
    for a in x['ages']:
        for v,t in ARMS.items():
            doc=source[a,v]
            check(doc,v,a)
            y=doc['records']['test']['high']
            d=doc['reach']['test']
            assert all(doc['test']['groups'][c]['counts'][0]==n(v,c,a) for c in CODES)
            row(f'{a},000　{t}',f"{doc['level']:.5f}",rate(sum(i['new'] for i in y),sum(i['actions'] for i in y)),
                d['route_used'],d['route_saved_no_switch'],d['route_lost_no_switch'])
    print('\n同卡重跑仍可能产生差异。未接管组按实际轨迹事后划分，只用于说明哪部分变化不能直接归因于切换动作。')
    t=x['stats']['critical']
    print(f"\n净增单位为局，1,024 局对应 1 个百分点。方括号为全部 71 项成功数差的 95% 同时区间，临界倍数 {t:.4f}。每次按库和任务分层抽初态，保留同一初态的全部重复试次与全部方案，按各层抽中试次数重算比率后等权合并。五库共 37,530 个不同初态，重抽 5,000 次。区间不包含重训种子和重新选择验证库引起的波动。")


if __name__=='__main__':
    root=Path(sys.argv[1])
    x=json.loads((root/'bridgeAll143.json').read_bytes())
    s={}
    for a in x['ages']:
        for v in ARMS:
            f=root/f'bridge{v}{a}.json'
            z=f.read_bytes()
            assert hashlib.sha256(z).hexdigest()==x['files'][f.name]
            s[a,v]=json.loads(z)
    generate(x,s)
