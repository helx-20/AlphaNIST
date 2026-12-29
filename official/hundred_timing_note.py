"""Render evaluation time diagnostics. All quantities in the last table are trial counts."""
import sys,json
from pathlib import Path
import numpy as np
from hundred_timing import F,COMP,W,WINDOWS,digest

root=Path(sys.argv[1])
end=int(sys.argv[2])
print('# 五库里失败发生在哪一步')
print()
print('P 沿用原开局库，M 加一倍训练开局，MR 在 M 上加入从安全失败前八步存档重开。评测都从同一批初态开始，不用训练存档。每点 102,400 次。沿用各策略原噪声。正数表示失败增加。')
print()
print('按每个四点窗取均值。各库各任务内以初态槽为单位共同重抽 5,000 次，保留槽内各次、各组、各轮的配对。前两窗共 16 项给出同时 95% 区间，末窗单列 8 项。区间只覆盖五库抽槽误差，不含重训波动。此项用于解释结果，长训判据独立。')
print()
print('安全失败优先于超时，最后一步同时触发也算安全失败。晚期含第 33–375 步。训练时限为 350 步，二者不能逐步等同。')
print()
labels=('1–32 步安全失败','33–375 步安全失败','纯超时','总失败')
for k in ((92,) if end==92 else (92,100)):
    data=json.loads((root/f'hundredTiming{k}.json').read_bytes())
    assert data['end']==k and data['columns']==list(F)
    for name,sig in data['inputs'].items():
        assert digest(root/name)==sig
    s=data['summary']
    assert len(s['items'])==s['family']==8*len(W[k])
    print('## 第 %d–%d 千轮'%(85 if k==92 else 97,k))
    print()
    print('| 千轮 | 组差 | 项目 | 每点差几局 | 百分点 | 同时区间（百分点） |')
    print('|---|---|---|---:|---:|---|')
    def rows():
        for w in W[k]:
            ages=WINDOWS[w]
            for l,r in COMP:
                yield f'{ages[0]}–{ages[-1]}',f'{l}−{r}',f'{w}_{l}_{r}',np.array(data['per_task_counts'][l+'_'+w])-data['per_task_counts'][r+'_'+w]
    for age,pair,tag,d in rows():
        for col,name,n in zip(F,labels,d.sum(0)/4,strict=True):
            info=s['items'][tag+'_'+col]
            assert abs(info['pp']*1024-n)<1e-8
            ci=info['joint']
            interval='未估计' if not ci else '[%+.4f, %+.4f]'%tuple(ci)
            print(f"| {age} | {pair} | {name} | {n:+.2f} | {info['pp']:+.4f} | {interval} |")
    print()
    print('把晚期安全失败拆成两项。每任务每一步，在场量之差乘两组平均当步失败率，另加当步失败率之差乘两组平均在场量。若某组已无在场样本，差额只记入无重叠列。各任务先拆再加。两组到达同一步的状态可以不同，以下是描述分解，不能单独推断该步动作改善。')
    print()
    print('| 千轮 | 组差 | 晚败差（局/点） | 在场量项 | 当步失败率项 | 无重叠 | RJ45 净差 | 其余净差 | 其中全任务末 25 步 |')
    print('|---|---|---:|---:|---:|---:|---:|---:|---:|')
    for age,pair,tag,d in rows():
        p=data['details'][tag]
        allparts=np.array(p['late']['all'])/4
        np.testing.assert_allclose(allparts.sum(),d[:,1].sum()/4,atol=1e-7)
        nums=[d[:,1].sum()/4,*allparts,d[-1,1]/4,d[:-1,1].sum()/4,sum(p['last25']['all'])/4]
        print('| '+age+' | '+pair+' | '+' | '.join(f'{x:+.2f}' for x in nums)+' |')
    if k==92:
        print()
        print('两窗 M 比 P 都减少了前 32 步安全失败。MR 相对 M 的晚期安全失败减少量从每点 80.25 局缩至 17.25 局。RJ45 从少 59.75 局变成多 4 局，其他四项合计从少 20.50 局到少 21.25 局。后窗 MR 相对 M 的总失败区间跨零。分任务和跨窗差值均只看点估计。')
        if end==100:
            print()
