"""Rebuild per-checkpoint normal KL from RMS mean motion, then apply common units."""
from pathlib import Path
import hashlib,json,sys
import numpy as np

PINS={'pickRate118.json':'01736da506e841f1226e25246c7152c8da56773fb3d2d3db89b0f7cebdcf31bd',
      'wpickPoint85.json':'9afa4c7408e9d24dc56e4e2050ca8f1b8611277e0dce4c31618c082cb689103e',
      'wpickPoint86.json':'0d6c142aa6b1cfff960c807a310d57bd1b31a8be50fdb500009b784639f80277'}
NAMES={'P':'常规','R':'四倍随机','W':'四倍按优势'}
LOW=float(np.float32(1.e-5))


def at_floor(x):
    t=np.asarray(x)
    assert t.ndim==1 and len(t)>0 and np.isfinite(t).all() and t.min()>=LOW
    hits=t==LOW
    i=np.flatnonzero(hits)
    above=np.flatnonzero(~hits)
    gaps=np.diff(np.r_[-1,above,len(t)])-1
    return dict(count=int(hits.sum()),tail=int(gaps[-1]),longest=int(gaps.max()),
                mean=t.mean(),end=t[-1],high=t.max(),first=int(i[0])+1 if len(i)else None)


def share(x):
    assert x.shape==(8,) and x.sum()>0
    return float(x[3]/x.sum())


def measure(now,prev,start,key='all'):
    s0=np.asarray(start['std'])
    s=np.asarray(prev['std'])
    t=np.asarray(now['std'])
    assert s0.shape==s.shape==t.shape==(8,) and min(s.min(),t.min(),s0.min())>0
    a=now['move'][key]
    d=np.asarray(a['rms_move'])
    assert d.min()>=0 and d.shape==s.shape
    kl=np.log(t/s)+.5*((s*s+d*d)/(t*t)-1)
    np.testing.assert_allclose(kl,np.add(a['mean_part'],a['scale_part']),rtol=1.e-9,atol=1.e-10)
    np.testing.assert_allclose(.5*(d/t)**2,a['mean_part'],rtol=1.e-9,atol=1.e-10)
    fixed=(d/s0)**2
    return dict(share=share(kl),unit=share(fixed),move=np.sqrt(fixed.sum()),
                other=np.sqrt(np.delete(fixed,3).sum()),f4=d[3],std=t[3],
                sd_term=a['scale_part'][3],mean_term=a['mean_part'][3],total=kl.sum())


def rate_check(x,q):
    a=at_floor(x)
    assert a.keys()==q.keys()
    for k,v in a.items():
        if k=='mean':assert np.isclose(v,q[k],rtol=1.e-11,atol=1.e-13)
        else:assert v==q[k]


def verify(root):
    def read(fn):
        v=(root/fn).read_bytes()
        assert hashlib.sha256(v).hexdigest()==PINS[fn]
        return json.loads(v)
    d=read('pickRate118.json')
    s=d['start']
    assert s['age']==84000 and s['steps']==1680020
    assert d['proof']['pipeline']==hashlib.sha256((root/'pick_rate_read.py').read_bytes()).hexdigest()
    tables=[read('wpickPoint'+str(j)+'.json')['training']for j in (85,86)]
    items={}
    for key,name in zip('PWR',('w88plain','b86wpick','b86mixed'),strict=True):
        prev=s
        r=d['series'][key]
        x=r['curve']
        assert len(x)==2000 and len(r['points'])==10
        rate_check(x,r['report'])
        items[key]=[]
        for j,v in enumerate(r['points'],1):
            k=200*j
            assert v['age']==84000+k and v['lr']==x[k-1] and v['steps']==s['steps']+20*k
            rate_check(x[k-200:k],v['rates'])
            if k in (1000,2000):
                ref=tables[k//1000-1]
                assert ref['s84plain84']['sha']==s['model']
                source=ref[name+str(84+k//1000)]
                assert (v['prefix'],v['model'],v['lr'])==(source['log'],source['sha'],source['lr'])
            z=v['move']
            assert [z[b]['rows']for b in ('all','controls','other')]==[5900,2414,3486]
            mids=[measure(v,prev,s,u)for u in ('all','controls','other')]
            np.testing.assert_allclose(np.square(z['all']['rms_move'])*5900,
              sum(np.square(z[k]['rms_move'])*z[k]['rows']for k in ('controls','other')),rtol=1.e-9,atol=1.e-9)
            items[key].append(mids)
            prev=v
    return d,items


def main(root):
    d,table=verify(root)
    w=d['series']['W']
    last=table['W'][-1][0]
    assert w['report']['tail']==857 and w['report']['first']==513
    assert all(z[0]['share']>.97 for z in table['W'][5:])
    assert all(z[0]['unit']<.5 for z in table['W'][5:])
    print('# 按优势选取片段后，第四关节的动作噪声和学习率发生了什么')
    print()
    print('**先看到第四关节的噪声变小，后来才看到学习率连续停在下限。** 三组从同一个 84,000 轮模型继续训练。按优势选片段组到 84,400 轮，第四关节的标准差已从 0.2694 降到 0.1694，前 400 轮没有一轮结束时学习率到下限。第一次记录到下限是第 84,513 轮，从第 85,144 轮到 86,000 轮连续 857 轮都在下限。')
    print()
    print('## 同一批训练记录中，两种变化出现的先后')
    print()
    print('![第四关节标准差和学习率到达下限的时点](pickRate118.png)')
    print()
    print('常规组每轮照常采一批。另两组采集四倍数据，各自取四分之一，使用相同的学习率自适应规则。每轮有 20 次参数更新。下限 0.00001，记录的是该轮结束时的值。即使连续多轮结束在下限，也不能说轮内每次更新都在下限。')
    print()
    print('|组别|2,000 轮中到下限次数|最长连续轮数|平均轮末学习率|85,000 轮标准差|86,000 轮标准差|')
    print('|---|---:|---:|---:|---:|---:|')
    for k in NAMES:
        p=d['series'][k]['report']
        print(f'|{NAMES[k]}|{p["count"]}|{p["longest"]}|{p["mean"]:.8f}|{table[k][4][0]["std"]:.5f}|{table[k][-1][0]["std"]:.5f}|')
    print()
    print('## 噪声缩小时，同样的动作变化会显得更大')
    print()
    print('对固定的 5,900 份历史输入，比较相邻两个相隔 200 轮的模型。先用各自学到的八个动作标准差，计算从前一模型到后一模型的高斯分布 KL 散度。它衡量限幅之前两个动作分布的差异。再统一用起点标准差做单位，只看各维动作均值移动的平方。两列都列出第四维在八维中的占比。')
    print()
    print('|按优势组轮末|近 200 轮到下限|第四维标准差|第四维均值移动量|第四维占分布差异|统一单位后占均值移动平方|')
    print('|---|---:|---:|---:|---:|---:|')
    for v,e in zip(w['points'],table['W'],strict=True):
        z=e[0]
        print(f'|{v["age"]:,}|{v["rates"]["count"]}|{z["std"]:.5f}|{z["f4"]:.4f}|{z["share"]:.2%}|{z["unit"]:.2%}|')
    print()
    print(f'最后 200 轮，第四维动作均值移动的均方根为 {last["f4"]:.4f}，约为它自身末点标准差的 {last["f4"]/last["std"]:.2f} 倍。它占分布差异 {last["share"]:.2%}。统一用起点的尺度后，它只占均值移动平方的 {last["unit"]:.2%}。这两个结果可以同时成立。第四维相对自身噪声变得敏感，不能把分布占比当成训练只修改了这个关节。')
    print()
    print('## 其余七维有没有继续移动')
    print()
    print('下表先把每维均值变化除以 84,000 轮该维标准差，再对七维平方求和，在输入间取均值后开根。值越小，表示两个检查点在同一输入下的七维指令更接近。')
    print()
    print('|组别|84,000 到 84,200|84,800 到 85,000|85,800 到 86,000|')
    print('|---|---:|---:|---:|')
    for k in NAMES:
        print('|'+NAMES[k]+'|'+'|'.join(f'{table[k][j][0]["other"]:.4f}'for j in (0,4,9))+'|')
    print()
    print('原训练在小批上计算带权分布差异，超过阈值时缩小所有参数共用的学习率。第四维的变化可能使这条规则更频繁触发。但这些快照没有保存训练时逐小批的分项，不能据此认定触发原因，也不能判定学习停滞。后续仍按预先约定的成功率比较，不改训练设置。')
    print()
    print('## 复算口径')
    print()
    print('若某一维在前后模型中的标准差是 s 和 t，动作均值移动的均方根为 d，这一维对分布差异的贡献是 ln(t/s) + (s² + d²)/(2t²) − 1/2。动作均值来自各模型自身的观测标准化和网络，尚未做环境限幅。历史输入来自既有训练侧诊断，包含 2,414 份对照和 3,486 份其他状态。同一批输入反复使用，没有把它当作当前训练分布或五库成功率。')
    print()
    print('核过两卡每轮熵系数、学习率、每 200 轮模型的 Adam 步数和学习率，并把 85、86 千轮六份模型摘要和训练日志前缀逐一对回评测。汇总 pickRate118.json，摘要 01736da5。读取和核算脚本为 pick_rate_read.py 和 pick_rate_note.py。')


if __name__=='__main__':
    main(Path(sys.argv[1]))
