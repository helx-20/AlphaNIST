"""Verify the numerator, common denominator and interval family before presenting the bound."""
from pathlib import Path
import json,sys
import numpy as np
from survivor_bound import K,CODE,calculate,check,CAPS,METRICS
from stream_note import digest,match


def read(root,mode):
    pilot=mode=='pilot'
    f=root/f'cut80{mode}.json'
    a=json.loads(f.read_bytes())
    check(a,mode,None if pilot else digest(root/'cut80pilot.json'))
    t=json.loads((root/f'survivor80{mode}.json').read_bytes())
    assert t['code']==CODE and t['prior']==a['trial'] and t['source']==digest(f)
    assert tuple(t['caps'])==CAPS and tuple(t['metrics'])==METRICS and t['mode']==mode and t['constant']==K
    u=np.array(t['rows'])
    assert u.shape==(a['count'],2,12)
    pairs=np.asarray([r['counts'][2:] for r in a['records']]).reshape(len(u),2,2).sum(1)
    assert np.array_equal(u[:,:,0],pairs)
    assert (u[:,:,:7]%1==0).all() and (u[:,:,1:4].sum(2)<=pairs).all()
    low=u[:,:,1:4]
    assert (u[:,:,4:7]>=low).all() and (u[:,:,4:7]<=low*[334,302,270]).all()
    assert (u[:,:,4:7].sum(2)<=u[:,:,7]*2).all()
    actual=np.array(a['measure'])
    np.testing.assert_allclose(u[:,:,7:10],actual[:,11:17].reshape(len(u),2,3),rtol=1.e-10,atol=1.e-8)
    for key,value in calculate(actual,u).items():
        match(value,t[key])
    return t


def percent(v):
    return f'{100*v:.5f}%'


def note(root,short=False):
    p=read(root,'pilot')
    if short:
        return
    t=read(root,'formal')
    u=t['held']
    band=t['intervals']
    assert band['reps']==10000 and band['seed']==8025130 and t['code']==p['code']
    print('# 只剩一路时，微调保留概率还有多少空间\n')
    b=[a[1] for a in u['bound']]
    print(f"**在这批记录里，每次最多 16 和 32 份时，连续调整保留概率最多再省不分裂原始方差的 {percent(b[0])} 和 {percent(b[1])}。**"
          '比较双方都可按状态决定何时处理剩下的一路，端点方案也可按状态随机选择全留或只保留一半。这里比较两个规则族能做到的最优值，不能据此判断某一条已拟合规则距离最优有多远。\n')
    print('## 从何时开始只剩一路\n')
    print('观察分裂当段末及之后两个 32 步边界。首次只剩一路时，计一次实际剩余步数。后面再到边界不重复计数。相同边界内两路都结束的开局没有这次机会。\n')
    print('|批次|每次上限|分裂对数|首次只剩一路的对数，依边界先后|剩余总步数|占不分裂步数|')
    print('|---|---:|---:|---:|---:|---:|')
    for label,x in [('留出 192 批',u),('全部 288 批',t['all'])]:
        for i,c in enumerate(CAPS):
            n,*m=x['counts'][i]
            r=sum(m[3:])
            h=r/(x['births']*x['cost'])
            np.testing.assert_allclose(h*K,x['bound'][i][0])
            print(f"|{label}|{c}|{n:,}|{' / '.join(f'{j:,}' for j in m[:3])}|{r:,}|{percent(h)}|")
    print(f"\n留出批有 {u['births']:,} 个候选新开局。不分裂平均步数由 {u['ref']:,} 个参照开局估为 {u['cost']:.3f}。"
          '把剩余步数占比乘以 1.5−√2 得到相对连续最优方案的界。换成不分裂分母，本应再乘连续最优方案与不分裂的成本方差乘积比。由于连续方案也能选择全留，其最优乘积不超过完整分裂，所以用完整分裂代入可得保守上界。\n')
    print('## 留出批的上界估计\n')
    print('|上限|分母|用于换算的乘积比|上界|同时 95% 区间|')
    print('|---:|---|---:|---:|---:|')
    for i,c in enumerate(CAPS):
        for k,metric in enumerate(('连续最优本身','不分裂，原始梯度','不分裂，固定 Adam 分母')):
            r=1. if k==0 else u['ratio'][i][k-1]
            lo,hi=band['joint'][i][k]
            assert np.isclose(u['bound'][i][k],r*u['bound'][i][0])
            print(f"|{c}|{metric}|{r:.6f}|{percent(u['bound'][i][k])}|[{percent(lo)}, {percent(hi)}]|")
    print(f"\n留出两段各 96 个双卡批。段内配对重抽 10,000 次，六项最大绝对标准化偏差临界倍数 {band['critical']:.5f}。"
          '区间只反映上界估计的波动。即使区间下端大于零，连续调整的实际收益仍可能为零。\n')
    print('一次决定后走到自然终止，只允许 1/2 到 1 的保留概率。不给两路仍在的决策、反复抽签或实际训练提速设限。'
          '备选策略只在同一批完整轨迹上计算，不改变其他开局的排位。')
    print('\n[上界推导](SURVIVOR_CN.md) · [已拟合的停止规则](FORK_STOP_RESULT_CN.md) · [逐批余步和重抽](survivor80formal.json) · [验证程序](survivor_bound.py)')


if __name__=='__main__':
    note(Path(sys.argv[1]),len(sys.argv)>2)
