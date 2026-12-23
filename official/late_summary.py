"""Generate the short fixed-suite cause report with explicit denominator checks."""
from pathlib import Path
import json
import hashlib

from trials_index import LABEL
from fixed_five import STAMP,TASKS,verify


def read(root,key):
    path=root/(key+'.json')
    return json.loads(path.read_bytes()),hashlib.sha256(path.read_bytes()).hexdigest()


def check(root):
    x,_=read(root,'lateOutcomes53')
    y,_=read(root,'lateReplay53')
    assert x['exploratory'] and x['manifest']==STAMP and tuple(x['tasks'])==TASKS
    assert x['trials']==102400 and x['labels']==['clean','safety_through_five','later_safety','pure_timeout']
    assert set(x['inputs'])=={'9','10','12'}
    for w,stamp in x['inputs'].items():
        q,d=read(root,'develop'+w)
        verify(q)
        assert d==stamp
        for m in set(q['order']).intersection(x['totals']):
            v=x['totals'][m]
            assert v['counts']==[sum(c) for c in zip(*v['tasks'])]
            t=q['totals'][m]
            for j,(n,e,l,p) in enumerate(v['tasks']):
                assert [n,e+l,p]==[t[k][j] for k in ('by_task','safety','timeout')]
            for k in v['clean_by']:
                assert v['clean_by'][k]==[sum(row['models'][m]['completed_by'][k][j] for row in q['records'])
                                          for j in range(5)]
    a=x['totals']['ordinary']['counts']
    b=x['totals']['latehazard']['counts']
    mat=x['changes']['matrix']
    assert [sum(c) for c in mat]==a and [sum(c) for c in zip(*mat)]==b
    assert x['changes']['net']==b[0]-a[0] and x['changes']['won']==sum(m[0] for m in mat[1:])
    assert x['changes']['lost']==sum(mat[0][1:])
    for i,key in enumerate(x['labels'][1:],1):
        r=x['failure_reduction']['less_'+key]
        assert r['net']==a[i]-b[i]==sum(r['by_task'])
    for m,v in x['totals'].items():
        if m!='latehazard':
            row=x['paired']['latehazard_minus_'+m]
            assert row['net']==b[0]-v['counts'][0]==row['won']-row['lost']
    assert y['diagnostic_only'] and y['source']=='latehazard' and y['windows']==38
    assert y['cutoffs']==[0,1,5,16] and y['retained']==sorted(y['retained'],reverse=True)
    assert [r['seed'] for r in y['workers']]==[66,67]
    d=y['summary']['latehazard']
    assert d['tv']<1e-12 and d['projection']['episodes']==y['eligible']
    for name,r in y['summary'].items():
        z=r['projection']
        assert z['steps']==d['projection']['steps']
        assert abs(z['failed']['raw']-sum(z[k]['raw'] for k in ('through_five','later','timeout')))<1.e-6
        assert r['max_weight']<=4.001 and 0<r['mean_rj45']<1.
    assert [a[i]-b[i] for i in (1,2,3)]==[30,33,22]
    assert [x['changes'][k] for k in ('won','lost')]==[834,749]
    for m,v in [('ordinary',[89590,100487,101304,101330]),('latehazard',[89539,100557,101389,101415])]:
        assert [sum(x['totals'][m]['clean_by'][str(i)]) for i in (100,200,350,375)]==v
    assert [x['totals'][m]['counts'][0]-a[0] for m in ('hazards','delays','afterfive')]==[56,-33,-48]
    assert all(v['macro']['interval'][0]<=0<=v['macro']['interval'][1] for v in x['failure_reduction'].values())
    assert [x['totals']['ordinary']['tasks'][4][k]-x['totals']['latehazard']['tasks'][4][k] for k in (0,3)]==[-58,38]
    for m,expected in [('hazards',[.760,1.790]),('latehazard',[.273,1.856])]:
        p=y['summary'][m]['projection']
        assert [round(p[k]['raw_per_10k'],3) for k in ('through_five','later')]==expected
    return x,y


def interval(q):
    a,b=q['macro']['interval']
    return f"{q['macro']['pp']:+.3f} [{a:+.3f}, {b:+.3f}]"


def render(root):
    x,y=check(root)
    lines=['# 调整开局抽样时，哪些失败记录值得保留','',
           '**第 12 组里，只计第 5 步之后的安全失败，最终比同机普通 PPO 多成功 85 局。** '
           '如果把前 5 步的安全失败也算进去，多成功 56 局。两版直接相差 29 局，'
           '配对区间包含零。只按纯超时抽样和按全部较晚失败抽样分别少成功 33 和 48 局。','',
           '这四版只改变训练期间抽取初态的概率。PPO 仍使用所有有效轨迹、原始二值奖励和目标概率除以抽样概率的权重。'
           '同一对训练进程种子 66、67，从第 53,000 次更新共同起点续训 1,000 次。'
           '测试库固定为 102,400 局。按任务和初态槽配对重抽 5,000 次，95% 区间只衡量评测抽样的波动。'
           '训练只做一次，多个配置反复使用同一测试库，结果只用于筛选。','',
           '## 实际评测','',
           '下表把第 12 组和已有的两种开局抽样法放在一起。最右两列一律用“只计第 5 步后安全失败”减去该行。'
           '成功、安全失败和纯超时按第一次终止计数，安全失败优先。','',
           '| 方法 | 成功 | 前 5 步安全失败 | 后续安全失败 | 纯超时 | 净增成功 | 差值及区间（百分点） |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for m in ('ordinary','hazards','delays','afterfive','latehazard','bandtotal','bytask'):
        v=x['totals'][m]
        title='普通 PPO' if m=='ordinary' else LABEL[m]
        row='基准行 | —' if m=='latehazard' else (lambda q:f"{q['net']:+d} | {interval(q)}")(x['paired']['latehazard_minus_'+m])
        lines.append('| '+title+' | '+' | '.join(f'{i:,}' for i in v['counts'])+' | '+row+' |')
    lines+=['','**少了哪类失败。** 相对普通组，前 5 步安全失败少 30 局，后续安全失败少 33 局，超时少 22 局。'
            '训练时不给早期安全失败额外的抽样分数，评测时这类失败仍然减少。三项单独比较的配对区间都包含零。'
            'RJ45 一项净增 58 局，其中纯超时少 38 局。','',
            '**哪些局发生了变化。** 同一评测条件下，有 834 局从失败变为成功，也有 749 局反向变化。'
            '下表行是普通 PPO 的终局，列是只计较晚安全失败的终局。','',
            '| 普通组终局 | 成功 | 前 5 步安全失败 | 后续安全失败 | 纯超时 |','|---|---:|---:|---:|---:|']
    for label,row in zip(('成功','前 5 步安全失败','后续安全失败','纯超时'),x['changes']['matrix']):
        lines.append('| '+label+' | '+' | '.join(f'{v:,}' for v in row)+' |')
    lines+=['','**更快完成的证据有限。** 100 步内完成的局数从 89,590 降至 89,539，'
            '200 步内从 100,487 增至 100,557，350 步内从 101,304 增至 101,389。'
            '两组最后 25 步内都新增了 26 次成功。','',
            '## 固定训练历史重放抽样规则','',
            '下面只看训练轨迹。把两张卡第一次更新抽样概率后的 38 个窗口固定下来。'
            '分别排除前 0、1、5、16 步后，计入历史的安全失败分别有 '+ '、'.join(f'{i:,}' for i in y['retained'])+' 条。'
            '每次只使用此前已结束的开局，保留能观察满 350 步的 '+f"{y['eligible']:,} 个开局。"
            '每个开局先乘候选抽样概率除以原抽样概率，再把每窗模拟步数归一到原值。'
            '总变差一列给出各次刷新时相对第 12 组较晚安全失败版的概率总变差均值，后面是每万模拟步预计见到的失败。','',
            '| 抽样规则 | 平均总变差 | 前 5 步安全失败 | 后续安全失败 | 纯超时 | 合计 |',
            '|---|---:|---:|---:|---:|---:|']
    for m,r in y['summary'].items():
        p=r['projection']
        title='均匀抽样' if m=='ordinary' else LABEL[m]
        values=' | '.join(f"{p[k]['raw_per_10k']:.3f}" for k in ('through_five','later','timeout','failed'))
        lines.append(f"| {title} | {r['tv']:.2%} | {values} |")
    lines+=['','在同一历史上，去掉前 5 步的安全失败，预计每万步看到的早期安全失败从 0.760 降至 0.273，'
            '后续安全失败从 1.790 升至 1.856，所有失败合计减少。重放只替换本次抽取初态的概率，'
            '后续历史与策略都保持原值，不能据此预言哪种重训方法成功率更高。','',
            '[五库成绩](DEVELOPMENT_CN.md) · [逐局比较](lateOutcomes53.json) · [比较代码](late_outcomes.py) · '
            '[历史重放](lateReplay53.json) · [重放代码](late_replay.py) · [选取规则](ITERATION.md)','']
    return '\n'.join(lines)


if __name__=='__main__':
    print(render(Path(__file__).parent),end='')
