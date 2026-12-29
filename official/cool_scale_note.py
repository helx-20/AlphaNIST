import json,sys
from pathlib import Path
from fixed_five import verify


def read(path):
    d=json.loads(path.read_bytes())
    verify(d)
    assert d['scale']==.6 and d['slots']==37530 and d['trials']==102400
    assert len(d['order'])==len(d['totals'])==10 and len(d['records'])==5
    return d


def result(root,end):
    check=read(root/'coolScaleCheck103.json')
    codes=['P','M','MR']
    ages=[84,88,92,96]
    start,*series=check['order']
    data=check['totals']
    assert data[start]['success']==101793
    if end==100:
        final=read(root/'hundredScaleCheck103.json')
        assert check['order'][:7]==final['order'][:7]
        for i,r in enumerate(check['records']):
            u=final['records'][i]
            assert all(u[x]==r[x] for x in ('seed','slots','bank','initial'))
            for m in final['order'][:7]:
                assert data[m]==final['totals'][m] and u['models'][m]==r['models'][m] and u['logs'][m]==r['logs'][m]
        data={**data,**final['totals']}
        series.extend(final['order'][-3:])
        ages.append(100)
    assert len(data)==1+3*(len(ages)-1)
    assert series[-3:]==[('v103' if end==100 else 'c103')+m+str(end) for m in ('plain','stayfresh','stayback')]
    assert [102400-data[m]['success'] for m in series[2:6:3]]==[450,473]
    print('# 从 99.5605% 那条线继续训练，六成推理噪声下的表现')
    print()
    print('五库每点 102,400 次。P 沿用原库，M 将历史上有成有败的训练初态加一倍，MR 进一步允许从安全失败前八步重开。第 84 千轮是共同起点。以后每四千轮从各自的上一模型接着练，每段清空训练存档，评测始终从原始初态开始。')
    print()
    print('以下只在推理时把各模型自己的八维动作标准差乘以 0.6，模型间的绝对噪声可以不同。括号内是失败数。每点最多失败 102 次才达到 99.9%。')
    print()
    print('| 千轮 | 原库 P | 加一倍 M | 加一倍并重开 MR | MR 安全失败 | MR 纯超时 |')
    print('|---|---:|---:|---:|---:|---:|')
    for j,k in enumerate(ages):
        keys=[start]*3 if j==0 else series[(j-1)*3:j*3]
        fields=[]
        for key in keys:
            d=data[key]
            n=d['success']
            assert n+sum(d['safety'])+sum(d['timeout'])==102400
            fields.append(f'{n/1024:.4f}% ({102400-n:,})')
        print(f'| {k} | '+' | '.join(fields)+f" | {sum(d['safety'])} | {sum(d['timeout'])} |")
    print()
    print('同一批试次反复评测，上述是单次续训、事先指定轮次的描述统计。不据此选择训练轮次或判定长期趋势。')
    print()
    print('[原噪声长训方案](LONG_RUN_CN.md) · [补测说明](HUNDRED_COOL_CN.md) · [96 千轮核验](coolScaleCheck103.json)'+
            (' · [100 千轮核验](hundredScaleCheck103.json)' if end==100 else ''))


if __name__=='__main__':
    assert sys.argv[2] in ('96','100')
    result(Path(sys.argv[1]),int(sys.argv[2]))
