"""Within-age decompositions conditional on the *observed* control outcome only."""
import numpy as np
from aim_effects import AGES,METHODS

CODES='PEGIJKL'
assert METHODS==('plain','baseredo','meanredo','aimzero','aimstep','rayzero','raystep')


def cells(raw):
    out={}
    for a in AGES:
        arr=[np.asarray(raw[m,a]['clean']) for m in METHODS]
        assert all(x.shape==arr[0].shape and np.isin(x,(0,1)).all() for x in arr)
        p,j,l=(arr[i].astype(int) for i in (0,4,6))
        out[str(a)]=np.bincount((p*4+j*2+l).ravel(),minlength=8).reshape(2,2,2).tolist()
    return out


def verify(cube,pairs,totals):
    x=np.array([cube[str(a)] for a in AGES])
    assert x.shape==(8,2,2,2) and x.dtype.kind in 'iu' and (x>=0).all()
    group=np.array([[b[m+'_plain']['clean'][k] for m in METHODS[1:] for k in ('increases','decreases')]
                    for b in (pairs[str(a)] for a in AGES)]).reshape(8,6,2)
    assert group.dtype.kind in 'iu' and group.min()>=0
    n=102400
    p=totals[0]
    assert totals.shape==(7,8) and (x.sum((1,2,3))==n).all()
    assert (group[:,:,0]<=(n-p)[:,None]).all() and (group[:,:,1]<=p[:,None]).all()
    np.testing.assert_array_equal(group[:,:,0]-group[:,:,1],(totals[1:]-p).T)
    np.testing.assert_array_equal(x[:,1].sum((1,2)),p)
    for j,m in ((3,x.sum(3)),(5,x.sum(2))):
        np.testing.assert_array_equal(m[:,0,1],group[:,j,0])
        np.testing.assert_array_equal(m[:,1,0],group[:,j,1])
    delta=x[:,:,1,0]-x[:,:,0,1]
    np.testing.assert_array_equal(delta.sum(1),totals[4]-totals[6])
    for i,a in enumerate(AGES):
        jl=pairs[str(a)]['raystep_aimstep']['clean']
        assert x[i,:,0,1].sum()==jl['increases'] and x[i,:,1,0].sum()==jl['decreases']
    return x,group


def report(cube,pairs,totals,frame,line):
    x,y=verify(cube,pairs,totals)
    print('\n## 多救回了多少局，又少丢了多少局？')
    print('\n以同轮不分裂 P 的实测结果为参照。挽回指 P 失败而该组成功，丢失指 P 成功而该组失败。下表是每 102,400 局的八点平均。这里只描述同一测试初态上的结果，不把两次仿真的差异归结到单个动作。')
    frame('组别','挽回','丢失','净增成功')
    for m in 'EIJKL':
        gain,loss=y[:,CODES.index(m)-1,:].mean(0)
        line(m,f'{gain:.3f}',f'{loss:.3f}',f'{gain-loss:+.3f}')
    print('\n再把全维建议 J 与方向建议 L 放在同一批 P 失败局和 P 成功局里比较。两类中的“仅 J”减“仅 L”加总，就是该轮 J−L。两组共同挽回的局只计一次。')
    frame('千轮','P 失败数','共同挽回','仅 J 挽回','仅 L 挽回','仅 J 保住','仅 L 保住','J−L')
    series=np.column_stack((x[:,0].sum((1,2)),x[:,0,1,1],x[:,0,1,0],x[:,0,0,1],x[:,1,1,0],x[:,1,0,1],totals[4]-totals[6]))
    for k,row in zip(AGES,series,strict=True):
        line(k,*row[:-1],f'{row[-1]:+d}')
    u=series.mean(0)
    line('平均',*(f'{v:.3f}' for v in u[:-1]),f'{u[-1]:+.3f}')
    print(f'\nJ 相对 L 的平均差中，P 失败局贡献 {u[2]-u[3]:+.3f} 局，P 成功局贡献 {u[4]-u[5]:+.3f} 局。这项拆分在看过前两个点后补充，未用于判定收益或加速。')
