"""Separate a change in clean success counts into RJ45 and the four remaining tasks."""
import numpy as np


def per_method(c,ids):
    assert ids in ('APCEFGH','PEGIJKL') and c.shape==(3,5,7,8)
    assert c.dtype.kind in 'iu' and (c>=0).all() and (c.sum(0)==20480).all()
    a=c[0].astype(float)
    by_source=np.stack([a[-1],a[:4].sum(0),a.sum(0)],axis=1)
    x=np.arange(8)-3.5
    own=by_source@(x/42)
    rel=own-own[ids.index('P')]
    change=by_source[:,:,4:].mean(-1)-by_source[:,:,:4].mean(-1)
    for arr in (own,rel,change):
        np.testing.assert_allclose(arr[:,0]+arr[:,1],arr[:,2],atol=1.e-10,rtol=0.)
    return own,rel,change


def report(c,ids,legend,frame,line,diffs,stats,effects):
    own,rel,change=per_method(c,ids)
    assert sorted(legend)==list(range(7))
    for key,res in [('slope',own),('shift',change)]:
        actual=np.repeat(res[:,2,None],8,axis=1)
        x=diffs(actual)[:,0]/1024.
        expect=np.array([stats['items'][e+'_'+key]['pp'] for e in effects])
        np.testing.assert_allclose(x,expect,atol=1.e-10,rtol=0.)
    print('\n## 哪些任务影响了上升和回落')
    print('\n下表用每千轮多成功的局数表示斜率。每一行都按同一批 102,400 个测试位置拟合第 73–80 千轮的八点趋势。左三列是各组本身的变化，右三列再减去不分裂组 P 的变化。RJ45 和其余四项的斜率可以相加。正斜率也可能来自早期下跌后的恢复。这里只分解点估计，判断加速仍用上表的同时区间。')
    frame('组别','RJ45','其余四项','合计','比 P 多，RJ45','比 P 多，其余四项','比 P 多，合计')
    for i in legend:
        values=[*own[i],*rel[i]]
        line(ids[i],*(f'{v:+.2f}' if abs(v)>.0001 else '0.00' for v in values))
