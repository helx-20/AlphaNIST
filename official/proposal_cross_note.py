"""Show paired schedule changes and the measured resource difference."""
from pathlib import Path
import json,sys
import numpy as np
from proposal_cross import primary,read,costs,AGES,labels,STAMP,NAMES,match
from proposal_cross_stats import REPS,SEED,SIZES,KEYS,GROUPS,transform

KIND=('仅重采初态','同时分裂','分裂效果的变化')
UNIT=('八点均值','每千轮斜率','后半减前半')


def validate(data,d,f):
    primary(data,d,f)
    assert data['family']==9 and data['reps']==REPS and data['seed']==SEED
    assert data['clusters']==list(SIZES)
    points=transform(np.array(data['counts'])/1024.)
    live=0
    for name,x in zip(KEYS,points,strict=True):
        row=data['rows'][name]
        assert abs(row['pp']-x)<1.e-10
        s=row['se']
        assert np.isfinite(s) and s>=0
        if s<=1.e-11:
            assert row['joint'] is None
        else:
            c=data['critical']
            assert np.isfinite(c) and c>=0
            assert np.allclose(row['joint'],[x-c*s,x+c*s],atol=1.e-10,rtol=0)
            live+=1
    assert live==data['defined'] and (live>0)==(data['critical'] is not None)


def load(folder):
    data=json.loads((folder/'fixedCross80.json').read_bytes())
    assert data['manifest']==STAMP and data['tasks']==NAMES
    assert data['ages']==list(AGES) and data['labels']==[labels(a) for a in AGES]
    pins={}
    d,f=[read(folder/(k+'Full80.json'),pins) for k in ('sprint','fixed')]
    validate(data['statistics'],d,f)
    match(costs(folder,pins,d,f),data['resources'])
    assert pins==data['files']
    return data


def direction(row):
    iv=row['joint']
    if iv is None:return '退化，不判'
    return '提高' if iv[0]>0 else '降低' if iv[1]<0 else '未分出'


def interval(row):
    iv=row['joint']
    return '—' if iv is None else f'[{iv[0]:+.4f}, {iv[1]:+.4f}]'


def show(x):
    data=x['statistics']
    res=x['resources']
    v=data['rows']
    a,b,c=(v[k+'_mean'] for k in GROUPS)
    print('# 换用固定逐槽表后，两组的表现怎样变化')
    print()
    print(f"**不分裂时，固定表比动态表平均 {a['pp']:+.4f} 个百分点。使用新版分裂时，差值为 {b['pp']:+.4f} 个百分点。** "
          f"两者相减为 {c['pp']:+.4f} 个百分点，同时 95% 区间 {interval(c)}。")
    print()
    print('四条曲线从同一个 72,000 轮模型出发。每条使用 2,097,152,000 个仿真步，按各自原生噪声评测，每点五任务各 20,480 局。'
          '动态表每两千轮按失败风险更新开局概率。固定表用出发时预测的梯度二阶矩和局长设置各初态概率。'
          '两组分裂上限相同，每次每卡至多 40 份，实际分裂数随抽样和排序而变。')
    print()
    print('## 成功率')
    print()
    print('|轮次|动态表不分裂|动态表分裂|固定表不分裂|固定表分裂|不分裂换表差|分裂换表差|两者之差|')
    print('|---:|---:|---:|---:|---:|---:|---:|---:|')
    for i,age in enumerate(AGES):
        r=data['counts'][i]
        print(f'|{age},000|'+'|'.join(f'{n/1024:.3f}%' for n in r)+'|'+'|'.join(f'{u[i]:+.4f}' for u in data['delta'])+'|')
    print()
    print('差值均为固定表减动态表，单位为百分点。最后一列用分裂组的换表差减去不分裂组的换表差，也等于固定表内的分裂效果减去动态表内的分裂效果。')
    print()
    print('## 九项补充比较')
    print()
    print('|比较|指标|差值|同时 95% 区间|方向|')
    print('|---|---|---:|---:|---|')
    for i,key in enumerate(KEYS):
        r=v[key]
        print(f"|{KIND[i//3]}|{UNIT[i%3]}|{r['pp']:+.4f}|{interval(r)}|{direction(r)}|")
    print()
    print('斜率含截距，以每千轮的百分点表示。后半减前半比较 77 至 80 千轮与 73 至 76 千轮的平均差。'
          '37,530 个初态槽在任务内配对重抽 5,000 次，九项共用同一组抽样。'
          '原表成绩在登记前已知，测试库也有复用。每条只训了一次，区间不含重训波动。'
          '本表同时改变了抽样表内容和刷新方式，且开局权重会影响分裂排序，无法分离各自的作用。')
    print()
    print('## 同一分裂上限下的实际成本')
    print()
    print('|轮次（千）|开局表|副本数|消耗步数|占总步数|每份步数|')
    print('|---|---|---:|---:|---:|---:|')
    which=[('76','72 至 76'),('80','76 至 80'),('all','合计')]
    for k,phase in which:
        r=res[k]
        for j,title in enumerate(('动态','固定')):
            print(f"|{phase}|{title}|{r['n'][j]:,}|{r['cost'][j]:,}|{r['share'][j]:.3%}|{r['grid'][j][j]:.2f}|")
    print()
    print('副本步数只计实际运行的部分，含段末尚未终止的副本。以下按两种替换顺序取平均。'
          '总步数的变化拆为数量变化和每份步数变化。后者再拆为任务构成与各任务内平均步数的变化。'
          '每行先合计再计算，合计行不直接累加均值。')
    print()
    print('|轮次（千）|数量变化贡献（步）|每份时长变化贡献（步）|每份变化（步）|其中任务构成|其中同任务内部|')
    print('|---|---:|---:|---:|---:|---:|')
    for k,phase in which:
        r=res[k]
        print(f"|{phase}|{r['number']:+,.0f}|{r['length']:+,.0f}|{r['grid'][1][1]-r['grid'][0][0]:+.2f}|"
              f"{sum(r['mix']):+.2f}|{sum(r['within']):+.2f}|")
    print()
    r=res['all']
    print('|任务|动态表副本数|固定表副本数|动态每份步数|固定每份步数|')
    print('|---|---:|---:|---:|---:|')
    for i,name in enumerate(NAMES):
        print(f"|{name}|{r['copies'][0][i]:,}|{r['copies'][1][i]:,}|{r['mean'][0][i]:.2f}|{r['mean'][1][i]:.2f}|")
    print()
    print('这些是本次训练的实际用量。局长也会受当前策略、被选中的状态和分裂时点影响。'
          '任务内每份步数减少不能直接解释为策略学得更快。')
    print()
    print('[补充分析约定](FIXED_CROSS_CN.md) · [动态表主比较](SPRINT_RESULT_CN.md) · [固定表主比较](FIXED_RESULT_CN.md) · [数据](fixedCross80.json)')


if __name__=='__main__':
    show(load(Path(sys.argv[1])))
