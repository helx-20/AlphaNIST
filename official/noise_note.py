"""Print the predeclared diagnostic. Check totals against both native reports and all seven crossings."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from fixed_five import SEEDS,verify
from global_diversity import NAMES
from replica_choice import check,freeze,CONTROL

LABELS={'w58':'入选 58k','w59':'入选 59k','u58':'均匀 58k','u59':'均匀 59k','old':'官方 54k'}
TABLES={'selected':'入选方法从 58,000 到 59,000',
        'uniform':'均匀 PPO 从 58,000 到 59,000',
        'between':'59,000 轮入选方法相对均匀 PPO',
        'official':'入选终点相对官方 54,000 轮'}
TITLES={'native':'两原版之差','scale_first':'先换标准差','actor_second':'再换均值和归一化',
        'actor_first':'先换均值和归一化','scale_second':'再换标准差','interaction':'交互项'}


def read(folder):
    def load(f,h=None):
        blob=(folder/f).read_bytes()
        if h:
            assert sha256(blob).hexdigest()==h
        return json.loads(blob)
    d=load('noiseEffect63.json')
    raw=verify(d)
    n=load('noiseModels63.json',d['source'])
    choice=load('replicaChoice63.json',d['choice'])
    selected=check(choice)
    assert n['choice']==d['choice'] and n['selected']==d['selected']==selected
    assert n['probe']['n']==9600 and d['bootstrap']==5000
    reports={a:load('catalog'+a+'.json',n['source'][a]) for a in ('58','59')}
    assert all(verify(r)==raw for r in reports.values()) and freeze(reports['59'])==choice
    assert set(n['models'])==set(d['totals']) and len(n['models'])==7
    assert list(d['effects'])==list(TABLES)
    assert d['counts']['old']['clean']==choice['official54']==100823
    assert set(d['counts'])==set(n['probe']['cells'])==set(n['models'])|set(LABELS)
    for k,row in n['models'].items():
        a,b=row['mean'],row['scale']
        assert row['sha']==d['totals'][k]['sha']
        assert row['source_mean']==n['sha'][a] and row['source_scale']==n['sha'][b]
        assert row['gpu']==[v['logs'][k]['gpu'] for v in d['records']]==n['device'][a]
        assert n['probe']['cells'][k]['mean']==n['probe']['cells'][a]['mean']
        assert n['probe']['cells'][k]['std']==n['probe']['cells'][b]['std']
    for k,c in d['counts'].items():
        assert c['clean']+c['safety']+c['timeout']==102400
        if k in d['totals']:
            u=d['totals'][k]
            assert (u['success'],sum(u['safety']),sum(u['timeout']))==(c['clean'],c['safety'],c['timeout'])
        elif k!='old':
            r=reports[k[1:]]
            m=selected if k[0]=='w' else CONTROL
            assert n['sha'][k]==r['training'][m+k[1:]]['sha']
            assert all(r['counts'][m][f]==v for f,v in c.items())
    for g,group in d['effects'].items():
        for item in group.values():
            for metric,e in item.items():
                assert e['net']==sum(e['by_task'])==sum(e['by_bank'])
                assert e['net']==sum(t*d['counts'][k.removesuffix('_'+metric)][metric] for k,t in e['coefficients'].items())
                assert abs(e['macro']['pp']-e['net']/1024)<1.e-10
        for field in group['native']:
            vals={k:v[field]['net'] for k,v in group.items()}
            assert vals['scale_first']+vals['actor_second']==vals['native']
            if g!='official':
                assert vals['actor_first']+vals['scale_second']==vals['native']
                assert vals['interaction']==vals['scale_second']-vals['scale_first']
    return n,d


def effect(x):
    lo,hi=x['interval']
    return f'{x["pp"]:+.3f} [{lo:+.3f}, {hi:+.3f}]'.replace('-','−')


def render(folder):
    spec,d=read(folder)
    name=NAMES[d['selected']]
    print('# 固定动作均值，只换采样标准差会怎样？\n')
    print(f'入选方法为**{name}**。所有组合都在同五库实际运行 102,400 局。'
          '一方提供完整均值网络和观测归一化，另一方只提供八个动作标准差。'
          '这里的 58k、59k 分别是关熵前和关熵后训练一千轮的检查点。'
          '分解针对执行时的噪声，不能把网络参数的变化单独归因于关熵训练。\n')
    print('## 原始模型和互换组合\n')
    print('| 均值及归一化 | 标准差 | 成功率 | 成功 | 安全失败 | 纯超时 | 100 步内成功 | 固定输入预计越界 |')
    print('|---|---|---:|---:|---:|---:|---:|---:|')
    for k in ['w58','sdw58s59','sdw59s58','w59','u58','sdu58s59','sdu59s58','u59',
              'sdw59su','sdu59sw','old','sdoldsw']:
        meta=spec['models'].get(k,dict(mean=k,scale=k))
        c=d['counts'][k]
        p=spec['probe']['cells'][k]['any_arm']
        print(f"| {LABELS[meta['mean']]} | {LABELS[meta['scale']]} | {c['clean']/1024:.3f}% | "
              f"{c['clean']:,} | {c['safety']:,} | {c['timeout']:,} | {c['by100']:,} | {p:.2%} |")
    print('\n末列在同一批 9,600 个存档输入上计算手臂七维至少一维的采样值超过限幅的平均概率。'
          '实际评测先按原标准差随机采动作，随后按 0.9 倍限制裁剪前七维，保留第八维原值。'
          '对七个互换模型逐项核对了非标准差参数、相同输入下的八维均值和采样器读取的标准差。')
    print('\n## 两种替换顺序\n')
    print('表中后三列是成功、安全失败、纯超时各自的局数变化。先换和再换两步相加等于原版差。'
          '交互项是“再换标准差”的成功数变化减“先换标准差”的变化。'
          '官方起点只检查先换成入选终点标准差的顺序。\n')
    for g,title in TABLES.items():
        print('### '+title+'\n')
        print('| 比较 | 成功率差及 95% 区间，百分点 | 成功 | 安全失败 | 纯超时 |')
        print('|---|---:|---:|---:|---:|')
        for k,item in d['effects'][g].items():
            print(f"| {TITLES[k]} | {effect(item['clean']['macro'])} | "+
                  ' | '.join(f'{item[t]["net"]:+,d}' for t in ('clean','safety','timeout'))+' |')
        print()
    print('## 核验范围\n')
    print('每个组合与原评测逐道核对初态、任务、槽号和分母。按表和任务分层，'
          '对 37,530 个不同初态槽共同重抽 5,000 次。所列区间为各项配对区间，未校正多重比较。'
          '同槽共享起点和种子，仿真仍有波动。区间未计入训练和方法筛选的波动。'
          '互换成绩只用于解释单模型结果，不进入训练、排名或阈值选择。\n')
    print('互换模型按提供均值的原模型在各表的卡号运行。官方 54k 在 8741 表复用历史原件，'
          '该表的互换诊断使用原机 0 号卡。具体卡号按以下五张表的顺序列出。')
    print('\n| 均值来源 | '+' | '.join(map(str,SEEDS))+' |')
    print('|---|---:|---:|---:|---:|---:|')
    for k,devices in spec['device'].items():
        print('| '+LABELS[k]+' | '+' | '.join(map(str,devices))+' |')
    print('\n[组合和固定输入](noiseModels63.json) · [分任务明细](noiseEffect63.json) · '
          '[组合构建](noise_cross.py) · [配对计算](noise_effect.py) · [单模型排序](CATALOG_RANK_CN.md)')


if __name__=='__main__':
    render(Path(sys.argv[1]))
