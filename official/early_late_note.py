from pathlib import Path
import json
import numpy as np
from early_late import AGES,SEED,SAME,KEYS,CODES,SHIFTS,f
from hundred_source import HERE


def result(d):
    assert d['family']==len(d['items'])==12 and d['draws']==5000 and d['seed']==SEED
    assert tuple(d['methods'])==CODES and tuple(d['ages'])==AGES
    assert tuple(d['shared'])==SAME and tuple(d['labels'])==KEYS and tuple(d['outcomes'])==f.NAMES
    assert tuple(d['tasks'])==tuple(f.TASKS)
    for a,entry in zip(AGES,d['inputs'],strict=True):
        assert entry['models']['MR']==entry['models']['MR1']
        for (name,sha),prefix in zip(entry['panels'],('leadPoint','midwayBoth'),strict=True):
            assert name==prefix+str(a)+'.json' and f.digest(Path(name))==sha
    mr=np.asarray(d['mr'])
    assert mr.shape==(4,5,8,8) and (mr>=0).all() and (mr.sum((2,3))==20480).all()
    assert np.trace(mr[:,SAME],axis1=-2,axis2=-1).sum()==8*20480
    def flag(k):
        return d['items'][k]['direction']
    q='five_success_'
    t={'positive':'有提高','negative':'有下降','undefined':'无法判定','unresolved':'未分出高低'}
    u={'positive':'增大','negative':'减小','undefined':'无法判定','unresolved':'未能分清是否有变化'}
    def fmt(k):
        r=d['items'][k]
        s=f"{r['pp']:+.4f}"
        if r['joint'] is None:
            return s+'（未估）'
        a,b=r['joint']
        assert np.isclose(a,r['pp']-d['critical']*r['se'])
        assert np.isclose(b,r['pp']+d['critical']*r['se'])
        assert r['direction']==('positive' if a>0 else 'negative' if b<0 else 'unresolved')
        return s+f' [{a:+.4f}, {b:+.4f}]'
    out=['# 保留短档与加强晚档的交叉比较','',
         '按[事先登记](EARLY_LATE_CN.md)，在第 85–88 千轮五库平均成功率上，加强晚档的效果如下。','',
         '- 清空第 2–8 步失败档时，成功率'+t[flag(q+KEYS[0])]+'。其余数据选择不变，比较 T24 与 MR。',
         '- 保留第 2–8 步失败档时，成功率'+t[flag(q+KEYS[1])]+'。比较 Z 与 E。',
         '- 两者相减，保留短档后加强晚档带来的增量'+u[flag(q+KEYS[2])]+'。','',
         '加强晚档指第 33 步起的安全失败从提前 8 步、半数重开，改成提前 24 步、八分之七重开。两处变化一起实施。所有评测从头开始。','',
         '## 四点平均变化及 95% 同时区间','',
         '单位为百分点。正数分别表示多成功、少超力。交互项为 (Z−E)−(T24−MR)，它只比较两个直接效果的大小。','',
         '| 评测范围 | 比较 | 成功率提高 | 超力率降低 |','|---|---|---:|---:|']
    names=('T24−MR','Z−E','交互项')
    for tag,title,n in [('five','五库',409600),('same','同卡两库',163840)]:
        c=np.asarray(d['breakdown'][tag]['counts'])
        z=np.asarray(d['breakdown'][tag]['success_and_removed'])
        assert c.shape==(4,8,5) and (c.sum((1,2))==n).all()
        expected=np.einsum('km,mot->kot',SHIFTS,c)
        expected[:,1:]*=-1
        np.testing.assert_array_equal(z,expected)
        for k,key in enumerate(KEYS):
            a=tag+'_success_'+key
            b=tag+'_contact_'+key
            assert np.isclose(d['items'][a]['pp'],z[k,0].sum()*100/n)
            assert np.isclose(d['items'][b]['pp'],z[k,1:6].sum()*100/n)
            out.append(f'| {title} | {names[k]} | {fmt(a)} | {fmt(b)} |')
    out.extend(['','## 五库四点合计多成功和各类少失败的次数','',
                '| 比较 | 成功 | 首步超力 | 2–5 | 6–8 | 9–32 | 33 及以后 | 其他安全 | 超时 |',
                '|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
    z=np.asarray(d['breakdown']['five']['success_and_removed']).sum(-1)
    for name,vec in zip(names,z,strict=True):
        assert vec[0]==sum(vec[1:])
        out.append('| '+name+' | '+' | '.join(f'{x:+d}' for x in vec)+' |')
    out.extend(['','## 同一 MR 模型跨卡核对','',
        '第 1、2、4 库从卡 0 换到卡 1，三库每轮合计 61,440 局。第 3、5 库在两份分析中都用卡 1，逐局复用了同一份记录。','',
        '| 千轮 | 败转成 | 成转败 | 净多成功 | 结局类别改变 |','|---|---:|---:|---:|---:|'])
    for a,matrix in zip(AGES,mr.sum(1),strict=True):
        gain=matrix[1:,0].sum()
        loss=matrix[0,1:].sum()
        out.append(f'| {a} | {gain} | {loss} | {gain-loss:+d} | {matrix.sum()-np.trace(matrix)} |')
    out.extend(['','每对内使用同卡，跨对的设备差异仍可能改变交互项。同卡两库只是五库的子集。重抽按库、任务分层，同一初态的所有试次、模型及轮次一起抽，共 5,000 次。区间只反映评测初态抽样，未计入重复训练的波动。分项计数仅供解释。','',
        '[各项汇总](earlyLate97.json) · [计算](early_late.py)'])
    return '\n'.join(out)


if __name__=='__main__':
    path=Path('earlyLate97.json')
    assert f.digest(path)==f.digest(HERE/path)
    print(result(json.loads(path.read_bytes())))
