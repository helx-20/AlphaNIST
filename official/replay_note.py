"""Build the two pre-registered reports and cross-check them against the paired vector summaries."""
from pathlib import Path
from hashlib import sha256
import numpy as np
import json,sys

SETS={
    'law':(115,('X_P','S_P','X_S'),'RESET_LAWS_CN.md','两种开局重采样表能否降低实际更新的方差'),
    'pick':(116,('W_R','C_R','W_P','C_P','R_P','C_W'),'PICK_DATA_CN.md','按优势选训练片段，重新标准化后还剩多少收益'),
}


def check(rows,items,pair,methods):
    ia,ib=map(methods.index,pair.split('_'))
    # Alternative then reference. Use direct diagonal means, no deletions.
    ix=[ia,ib]
    gram=np.asarray([z['self'] for z in rows]).mean(0)
    cross=np.asarray([z['other'] for z in rows]).mean(0)/(len(rows)-1)
    q=np.asarray([z['shuffle'] for z in rows]).mean(0)[ix]
    w=np.asarray([z['order'] for z in rows]).mean(0)[ix]
    def verify(k,v):
        if pair+'_'+k in items:
            np.testing.assert_allclose(items[pair+'_'+k]['point'],v,atol=5e-11,rtol=1e-9)
    for j,name in ((0,'sweep'),(2,'update')):
        g=cross[j]
        b=g[ib,ib]
        a=g[ia,ia]
        c=(g[ia,ib]+g[ib,ia])/2
        d=a+b-2*c
        x,y=(gram[j]-g).diagonal()[ix]+(w/2 if j==2 else 0.)
        assert x>0 and y>0
        prefix=name+'_'
        for key,t in [('variance',x/y-1),('error',(x+d)/y-1),('shift',d/y),('B',b),('C',c)]:
            verify(prefix+key,t)
        if b>0:
            verify(prefix+'projection',c/b-1)
            verify(prefix+'orthogonal',(a-c*c/b)/y)
        if j==2:
            verify('update_order',(w[0]-w[1])/y)
            verify('update_remainder',((x-w[0])-(y-w[1]))/y)
        else:
            z=y+q[1]
            h=(gram[1]-cross[1]).diagonal()[ix]
            verify('mini_variance',(x+q[0])/z-1)
            verify('mini_error',(x+d+q[0])/z-1)
            verify('mini_shuffle',(q[0]-q[1])/z)
            verify('mini_permuted',h[0]/h[1]-1)


def result(root,label):
    ident,pairs,design,title=SETS[label]
    pick=label=='pick'
    group=label+'Gram'+str(ident)
    src=group+'formal.json'
    doc=label+'Results'+str(ident)+'.json'
    data=(root/src).read_bytes()
    z=json.loads(data)
    p=json.loads((root/doc).read_bytes())
    assert p['source']==sha256(data).hexdigest() and p['paired']==len(z['rows'])==96
    assert p['boots']==10000 and p['seed']==ident*10000+1096
    assert p['family']==len(pairs)*20==len(p['items'])+len(p['missing'])
    assert z['methods']==(list('PRWC') if pick else list('PXS')) and z['part']=='formal'
    pilot=json.loads((root/(group+'pilot.json')).read_bytes())
    for k in ('network','actor','methods','size','labels','target','offset'):
        assert z[k]==pilot[k],k
    assert pilot['part']=='pilot' and len(pilot['rows'])==2
    assert not set(y['index'] for y in z['rows']).intersection(y['index'] for y in pilot['rows'])
    for pair in pairs:
        check(z['rows'],p['items'],pair,z['methods'])
    for v in p['items'].values():
        assert v['se']>0
        spread=p['critical']*v['se']
        np.testing.assert_allclose([v['point']-spread,v['point']+spread],[v['lo'],v['hi']],rtol=1e-10,atol=1e-15)
    def pct(x,d=2):
        s=('%+.*f'%(d,x*100))
        if s[1:].replace('.','').strip('0')=='':
            s='%.2g'%(x*100) if x else '0'
        return s+'%'
    def show(key,d=2):
        row=p['items'].get(key)
        if row is None:
            return '未估出'
        return pct(row['point'],d)+' ['+pct(row['lo'],d)+', '+pct(row['hi'],d)+']'
    def gate(k):
        r=p['gate'][k]
        assert not (r['improves'] and r['worsens'])
        if r['halves']:
            return '至少减半'
        if r['improves']:
            return '改善'
        if r['worsens']:
            return '上升'
        return '未分清'
    def pairname(k):
        return k.replace('_',' 对 ')
    def table(header,rows):
        lines=['| '+' | '.join(header)+' |','| '+' | '.join(['---']*len(header))+' |']
        for r in rows:
            assert len(r)==len(header)
            lines.append('| '+' | '.join(r)+' |')
        return '\n'.join(lines)
    lines=['# '+title]
    keypairs=pairs[:4 if pick else 2]
    entries=[pairname(t)+'为'+show(t+'_update_error')+'（'+gate(t+'_update')+'）' for t in keypairs]
    lines.append('同一个 84,000 轮原库模型，固定奖励、策略、熵系数、学习率调整规则、优势标准化和优化器。以参照组的平均参数更新为目标，**一次更新的均方误差变化**以右组方差为分母。'+'，'.join(entries)+'。')
    if pick:
        lines.append('P 从四个原始时间段随机选一段，两卡选同一段。R 将每卡 16,384 个连续 32 步片段打乱后等概率选 4,096 个。W 给原权重大、优势偏离全池均值多的片段更高的入选概率。C 额外要求未加权优势的一阶和二阶矩在抽签前后期望相同。所有比较都使用相同的候选池，不用评测初态。')
        lines.append('在给定候选池时，每个片段有已知的正入选概率 π。每行原权重 w 乘 1/(4π)，对固定的逐行贡献求和，平均能还原全池的四分之一。每组仍对实际入选的数据重新计算优势标准差和权重总量，后续还要做非线性更新。因此需单独核算平均更新的位移。候选池使用四段模拟数据，结果只比较每次更新，不能直接推成同样步数下的训练收益。')
    else:
        lines.append('P 是第 84 千轮沿用的风险抽样表。X 是在第 72 千轮用初始观测拟合、以固定开局数为目标的混合表。S 是考虑了平均局长的逐初态表。三组只改抽取概率 q，每个初态都有机会抽到，原目标 p 仍为五任务各两成、任务内初态等权。每局从头开始，用原训练代码按 p/q 加权。')
        lines.append('三组使用相同的初始随机流，抽到的初态可能不同。概率比能校正固定策略下逐局求和的期望。固定时长采集、优势标准化和优化器会改变这个关系，因此还要比较平均更新的位移。')
    lines.append('## 对照组的选择和最终更新')
    lines.append('表中每个变化都以右组为参照，负数表示相应的量减少。均方误差变化等于方差变化加上两组平均向量之差的平方，均除以右组方差。各批内用两个独立排列从同一个模型和优化器重放 20 次 Adam 更新，再把测量换回一次真实更新的方差。')
    lines.append(table(('比较','参数方差变化','均方误差变化','均值偏移平方占比','判定'),
        [(pairname(k),show(k+'_update_variance'),show(k+'_update_error'),show(k+'_update_shift',4),gate(k+'_update')) for k in pairs]))
    lines.append('## 从全批梯度到首个小批')
    lines.append('每卡 4,096 道，各取 32 步，双卡合计 262,144 行。每个小批使用四分之一的数据。首个小批的总方差由全批波动与给定数据后的打乱波动相加得到。括号里是同时区间，误差列也计入了均值偏移。')
    lines.append(table(('比较','全批方差','全批误差','首小批方差','首小批误差'),
        [(pairname(k),*(show(k+'_'+m) for m in ('sweep_variance','sweep_error','mini_variance','mini_error'))) for k in pairs]))
    lines.append('## 更新强度和来源')
    lines.append('先把每组的平均更新投到参照组的平均方向上。投影变化为零表示该方向的强度相同。只有参照均值的平方和两组均值的内积下界均为正，才标记方向可辨。末两列之和等于参数方差变化。余项包含数据来源及标准化等因素，不能归给单一成因。')
    lines.append(table(('比较','沿原方向的变化','方向可辨','打乱贡献','其余贡献'),
        [(pairname(k),show(k+'_update_projection'),'是' if p['gate'][k+'_update']['direction'] else '否',show(k+'_update_order'),show(k+'_update_remainder')) for k in pairs]))
    lines.append('## 一次更新实际用到的数据')
    if pick:
        lines.append('标准差倍率是每卡入选数据的原始优势标准差除以同一候选池标准差后再平均。失败次数按入选的终止行计，不能直接解释为模型的失败率。原权重经入选概率校正，下表在最后的权重总量归一化之前计算。')
        lines.append(table(('组','入选失败','平均权重','最大权重','优势均值','优势标准差','标准差倍率'),
            [(k,format(r['fail'],','),format(r['mean_weight'],'.5f'),format(r['max_weight'],'.4f'),format(r['mean_advantage'],'.6g'),format(r['mean_std'],'.6g'),format(r['std_vs_pool'],'.4f')) for k in z['methods'] for r in [p['coverage'][k]]]))
    else:
        lines.append('各组每卡预热 352 步，再取连续 32 步。这里只统计后 32 步的结束记录。抽样表本来就在改变难局出现的频率，不能用这些次数比较成功率。')
        lines.append(table(('组','成功','安全失败','纯超时','平均权重','优势标准差'),
            [(k,*(format(j,',') for j in r['segment'][1:]),format(r['mean_weight'],'.5f'),format(r['mean_std'],'.6g')) for k in z['methods'] for r in [p['coverage'][k]]]))
    lines.append('## 如何判断')
    lines.append('只用正式的 96 个双卡批，另外两批短测排除。以整批为单位配对留一，共用 10,000 次高斯乘子。'+str(p['family'])+' 项中有 '+str(len(p['items']))+' 项可估，双侧 95% 同时区间临界倍数为 '+format(p['critical'],'.5f')+'。均值平方用不同批次的内积估计，因此样本估计偶尔可以为负，不能理解成真实平方为负。')
    lines.append('只有同一尺度的方差和误差区间上端都小于零，才判断该尺度改善。两者上端均低于 −50% 才判减半。'+('W 或 C 必须相对 R、P 都改善才满足训练候选的必要条件。' if pick else '')+'区间只描述一个固定模型上的波动。这里没有比较续训后的五库成功率。')
    lines.append('可复核[预先写下的方案]('+design+')、[短测记录]('+group+'pilot.json)、[逐批内积]('+src+')、[全部区间]('+doc+')和[统计代码]('+label+'_stats.py)。')
    return '\n\n'.join(lines)


if __name__=='__main__':
    print(result(Path(sys.argv[1]),sys.argv[2]))
