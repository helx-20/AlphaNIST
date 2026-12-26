"""Generate the additional uniform-reference results after recovering the full 16-item family."""
from pathlib import Path
import sys,json
from hashlib import sha256
import numpy as np
from fork_total import SOURCES,ARMS,pack,infer

TITLES=('借道试验','反向扰动试验')
ROWS=(('不分裂','半借，每 8 步 32 份','全借，每 8 步 32 份','半借，每 4 步 16 份','全借，每 8 步 64 份'),
      ('不分裂','独立扰动','反向扰动'))


def verify(folder):
    log=(folder/'refitLog76.json').read_bytes()
    digest=sha256(log).hexdigest()
    parent=json.loads(log)['head']
    per={}
    for mode in ('pilot','formal'):
        trial=mode=='pilot'
        x=json.loads((folder/f'forkTotal76{mode}.json').read_bytes())
        assert x['mode']==mode and x['groups']==(16 if trial else 1152)
        inputs=[]
        rng=set()
        for name in SOURCES:
            rows=x['records'][name]
            payload=(folder/f'{name}76{mode}.json').read_bytes()
            assert sha256(payload).hexdigest()==rows['parent']
            ref=json.loads(payload)
            assert ref['refit']==digest and parent==x['model']
            assert (ref['policy'],ref['table'],ref['center']['sha'])==(x['policy'],x['table'],x['center'])
            assert ref['mode']==mode and ref['count']==(4 if trial else 288)
            assert 0<rows['min']<=rows['max']<=2.+1.e-8
            assert len(rows['measure'])==ref['count']
            rng.update(r['rng'] for r in ref['records'])
            raw=pack(name,ref['measure'],rows['measure'])
            assert rows['references']==raw[:,0].sum()==sum(q['reference'] for q in ref['records'])
            assert rows['candidates']==raw[:,4].sum()==sum(q['new'] for q in ref['records'])
            assert np.all((raw[:,8]/raw[:,0]>=rows['min'])&(raw[:,8]/raw[:,0]<=rows['max']))
            assert np.all(raw[:,8]**2<=raw[:,9]*raw[:,0]*(1.+1.e-11))
            inputs.append(raw)
        assert len(rng)==x['groups']
        per[mode]=rng
        if trial:
            assert x['stats'] is None
            continue
        assert per['pilot'].isdisjoint(rng)
        a=infer(*inputs)
        b=x['stats']
        assert a['reps']==b['reps']==10000 and a['seed']==b['seed']==7625391 and a['family']==b['family']==16
        np.testing.assert_allclose(a['critical'],b['critical'],rtol=1.e-9)
        for label,m in a['items'].items():
            for k,v in m.items():
                np.testing.assert_allclose(v,b['items'][label][k],atol=1.e-10,rtol=1.e-9)
        for tag,d in a['detail'].items():
            for k,v in d.items():
                if k=='arms':
                    assert v==b['detail'][tag][k]
                else:
                    np.testing.assert_allclose(v,b['detail'][tag][k],rtol=1.e-10)
    return x


def rate(q):
    return f'{100*q:+.3f}%'


def joint(row,i):
    a,b,c=[100*row[k][i] for k in ('value','low','high')]
    return f'{a:+.3f}% [{b:+.3f}, {c:+.3f}]'


def render(x):
    s=x['stats']
    print('# 把开局重采样和分裂的成本一起算')
    print()
    compared=[(title,name+'/'+k) for name,names,titles in zip(SOURCES,ARMS,ROWS,strict=True)
              for k,title in zip(names[1:],titles[1:],strict=True)]
    lower=[t for t,k in compared if s['items'][k]['direction']==-1]
    higher=[t for t,k in compared if s['items'][k]['direction']==1]
    if lower:
        print('**原风险表上有 '+str(len(lower))+' 种分裂设置通过与均匀开局、不分裂的对照。** 分别为'+'、'.join(lower)+'。')
    else:
        print('**在原风险表上，这六种分裂设置都未证实总方差低于均匀开局且不分裂。**')
    if higher:
        print('总指标明确更高的有'+'、'.join(higher)+'。')
    if len(lower)+len(higher)<6:
        print('其余设置的方向未定。')
    print()
    print('每行都用实际重采样和分裂后的仿真步数计费。左侧给分裂相对同一开局表的变化，右侧换成均匀抽槽且不分裂的参照。负数表示比该列参照更节省。两种梯度尺度分别计算。')
    print()
    for pos,exp in enumerate(SOURCES):
        d=s['detail'][exp]
        r=x['records'][exp]
        print(f'## {TITLES[pos]}')
        print()
        print('| 原风险表上的做法 | 同表原始 | 同表 Adam | 比均匀，原始 | 比均匀，固定 Adam 分母 |')
        print('|---|---:|---:|---:|---:|')
        for name,label,within in zip(ARMS[pos],ROWS[pos],d['within'],strict=True):
            a,b=('—','—') if name=='none' else tuple(rate(t) for t in within)
            o=s['items'][exp+'/'+name]
            print('|',label,'|',a,'|',b,'|',joint(o,0),'|',joint(o,1),'|')
        print()
        print(f"本组有 {d['reference']:,} 个参照开局，{d['candidates']:,} 个候选开局。均匀概率除以实采概率的范围为 {r['min']:.4f}–{r['max']:.4f}，均值为 {d['ratio_mean']:.5f}，有效参照开局数约 {d['ess']:,.0f}。")
        print()
    print('## 读表')
    print()
    print('借道组的候选开局窗口为 32 步，参照窗口为 64 步。全借表示允许用完刚刚重置且尚未行动的道，实际仍受每次名额限制。反向组两个窗口均为 64 步，独立扰动按两组独立二分对照平均计算。两次模拟的参照开局独立，不能把行间波动归因于某个参数。')
    print()
    print('右侧两列的方括号为 16 项同时 95% 区间，重抽单位是双卡批，每组各 288 批。原始列上端低于零且固定 Adam 列下端不高于零才判有利。两项反过来才判不利。左侧只列点估计，对应区间见各自主试验。每次重抽均核对总成本比等于开局成本比乘以同表分裂成本比。')
    print()
    print('均匀参照按实际开局分布换算，假定给定开局后轨迹的条件分布相同。分裂名单始终来自原表。这里只测冻结的第 72,000 轮策略，固定 Adam 分母只改变梯度各维尺度，不能预测实际更新幅度或成功率。')
    print()
    print('[预先约定](FORK_TOTAL_CN.md) · [借道](LOAN_RESULT_CN.md) · [反向扰动](FORK_MIRROR_RESULT_CN.md) · [十档表](PROPOSAL_JOINT_CN.md) · [分批总量](forkTotal76formal.json) · [复算](fork_total.py)')


if __name__=='__main__':
    render(verify(Path(sys.argv[1])))
