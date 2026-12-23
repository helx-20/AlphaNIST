"""Reconcile each 64k restart with its own donor, the six-way test panel and the earlier matched restart."""
from pathlib import Path
import sys
from grow_progress import here,digest,verify,TASK_NAMES,speed_table
from finish_lock import expand,source,spec,SEEDS
from finish_suite import ORDER,PRIMARY,OUTCOMES,PAIRS,ORIGINS,check_group
from match_note import check as earlier,ci,pp

PARENTS={'growplain':'此前不分裂','growtree':'此前有分裂','mean':'两起点等权均值'}
NAMES={'reset':'B 减 A','split':'C 减 B','total':'C 减 A'}
LABELS=('A 均匀','B 风险初态','C 风险初态加分裂')


def contrasts(data):
    diff=data['contrasts']
    assert set(diff)=={m+'_'+k for m in PARENTS for k in PAIRS}
    assert data['primary']==list(PRIMARY) and data['bootstrap']==5000
    width=data['joint_half_width']
    assert 0<=width<=200
    for i,m in enumerate(ORIGINS):
        keys=ORDER[3*i:3*i+3]
        for name in keys:
            c=data['counts'][name]
            t=data['totals'][name]
            assert c['clean']==t['success'] and c['safety']==sum(t['safety']) and c['timeout']==sum(t['timeout'])
            assert c['clean']+c['safety']+c['timeout']==102400
            assert 0<=c['by100']<=c['by200']<=c['by350']<=c['clean']
        for k,(a,b) in zip(PAIRS,((1,0),(2,1),(2,0)),strict=True):
            left,right=keys[a],keys[b]
            label=m+'_'+k
            for metric in OUTCOMES:
                v=diff[label][metric]
                field='by_task' if metric=='clean' else metric
                sign=1 if metric=='clean' else -1
                by_task=[sign*(x-y) for x,y in zip(data['totals'][left][field],data['totals'][right][field],strict=True)]
                by_bank=[sign*(sum(r['models'][left][field])-sum(r['models'][right][field])) for r in data['records']]
                assert v['by_task']==by_task and v['by_bank']==by_bank
                if metric=='clean':
                    assert v['wins']-v['losses']==v['net']
                    assert 0<=v['wins']<=102400-data['counts'][right]['clean']
                    assert 0<=v['losses']<=102400-data['counts'][left]['clean']
    for name,row in diff.items():
        assert row['clean']['net']==row['safety']['net']+row['timeout']['net']
        for metric in OUTCOMES:
            v=row[metric]
            assert v['net']==sum(v['by_task'])==sum(v['by_bank'])
            assert abs(v['net']/1024-v['pp'])<1.e-10 and -100<=v['interval'][0]<=v['interval'][1]<=100
            assert ('joint' in v)==(name in PRIMARY and metric=='clean')
            if 'joint' in v:
                assert v['joint']==[v['pp']-width,v['pp']+width]
    for k in PAIRS:
        for metric in OUTCOMES:
            m=diff['mean_'+k][metric]
            for field in ('by_task','by_bank'):
                want=[sum(z)/2 for z in zip(*(diff[o+'_'+k][metric][field] for o in ORIGINS),strict=True)]
                assert m[field]==want


def check(root):
    data=here(root,'finish65.json')
    assert data['at']==65000 and data['machine']=='original' and tuple(data['order'])==ORDER
    rows=verify(data)
    contrasts(data)
    old=earlier(root)[0]
    assert verify(old)==rows
    anchors=expand(here(root,'finishParents65.json'))
    stamp=digest(root/'finishParents65.json')
    streams={}
    for j,origin in enumerate(ORIGINS):
        names=ORDER[3*j:3*j+3]
        check_group([data['training'][name] for name in names])
        for n in (40,1000):
            stream=here(root,f'finishStreams65{origin}u{n}.json')
            assert stream['source']==origin and stream['order']==[name[:-2] for name in names]
            assert stream['updates']==n and stream['anchors']==stamp and len(stream['ranks'])==2
            for rank,z in enumerate(stream['ranks']):
                assert z['seed']==SEEDS[rank] and len(z['lengths'])==3
                assert z['common']==min(z['lengths'])>=4096 and z['risk_common']==min(z['lengths'][1:])
                assert 0<=z['common_with_flat']<=z['common']
                for item in ('before','after','actions'):
                    d=z['risk_actions'][item]
                    assert len(d['before_split'])==8 and d['before_split'][0]
                    assert d['first_eight']==sum(d['before_split']) and 0<=d['after_split']<=24
            for name in names:
                key=name[:-2]
                e=anchors[key]
                tag,arm=spec(key,n)
                assert digest(root/(e['job']+'.json'))==e['audit']
                assert data['parents'][origin]==e['prefix']
                assert stream['audits'][key]==digest(root/(tag+'.json'))
                training=here(root,tag+'.json')
                assert training['stem']==tag and training['anchors']==stamp and training['seeds']==list(SEEDS)
                assert training['age']==64000+n and training['updates']==n and training['entropy']==0
                assert training['arm']==arm and training['source']==source(key)==origin
                assert training['initial_lr']==e['lr'] and training['start']==e['actor']
                assert training['classifier']==e['model'] and training['risk']==e['risk']
                assert training['table']==e['table'] and training['ratio']==e['ratio']
                assert len(training['first_score'])==(2 if arm=='tree' else 0)
                assert training['total']['steps']==262144*n and training['solver_faults']==0
                t=data['training'][name]
                if n==40:
                    assert t['pilot']==stream['audits'][key]
                else:
                    assert t['audit']==stream['audits'][key]
                    assert t['sha']==training['model']['sha']==data['totals'][name]['sha']
                    assert t['log']==training['prefix']
                    for field in ('source','code','arm','start','anchors','initial','first','classifier','risk','table','ratio','lr'):
                        assert t[field]==training[field]
                    assert training['method']==key and training['pilot']==t['pilot']
            if n==1000:
                streams[origin]=stream['ranks']
    return data,streams,old['comparisons']['closed']


def signed(n):
    return ('0' if n==0 else f'{n:+,g}').replace('-','−')


def direction(d,k):
    a,b=[d[o+'_'+k]['clean']['net'] for o in ORIGINS]
    if min(a,b)>0:
        return '两个起点都多成功'
    if max(a,b)<0:
        return '两个起点都少成功'
    if a==b==0:
        return '两个起点净差都为零'
    return '两个起点未见一致方向，尚未分清'


def line(label,row):
    v=row['clean']
    joint=ci(v['joint']) if 'joint' in v else '—'
    print('| '+label+' | '+' | '.join(signed(row[k]['net']) for k in OUTCOMES)
          +f" | {pp(v['pp'])} | {ci(v['interval'])} | {joint} |")


def render(data,streams,previous):
    diff=data['contrasts']
    print('# 最后一千轮，改变初态抽样和增加分裂各有多大作用？\n')
    for k,question in [('reset','只改初态抽样'),('split','已有风险初态，再加中途分裂')]:
        values=[signed(diff[o+'_'+k]['clean']['net']) for o in ORIGINS]
        print(f"- **{question}**，{direction(diff,k)}。此前不分裂和此前有分裂的起点，净增成功分别为 {values[0]} 和 {values[1]} 局。")
    print('\n从两条延训的第 64,000 轮分别重启。每个起点保持原策略、优化器、更新后的风险模型和仿真设置，'
          '六组都关熵训练 1,000 轮，使用同一对训练种子 152、153。每组只训练了一次。'
          '即使两个起点同向，也不能证明换训练种子后稳定。\n')
    print('## 六个模型各自的成绩\n')
    print('A 在整个训练库均匀抽取。B 将一半概率分给全库均匀抽样，另一半按首帧的总风险分配。'
          'C 使用与 B 相同的初态表，每 8 步增加一次跨任务的中途分裂机会。三组都用原二值奖励。'
          '每个新模型单独跑固定五库 102,400 局，五任务等权，随机动作，0.9 倍限幅，15 秒。\n')
    speed_table([(PARENTS[origin],LABELS[j],data['counts'][ORDER[3*i+j]])
                 for i,origin in enumerate(ORIGINS) for j in range(3)])
    print('\n## 同一起点内的差值\n')
    print('正数表示多成功或少失败。**B 减 A** 衡量没有分裂时改为风险初态抽样的效果。'
          '**C 减 B** 衡量已用风险初态抽样时增加分裂的效果。'
          '两起点各两项共四项为主比较。C 减 A 是两项之和。没有均匀初态加分裂这一组，不能从这里检验交互。\n')
    print('| 起点与比较 | 净增成功 | 安全失败减少 | 纯超时减少 | 成功率差，百分点 | 逐项 95% 区间 | 四项同时 95% 区间 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    line('58,000，此前不分裂，B 减 A',dict(previous,clean={k:v for k,v in previous['clean'].items() if k!='joint'}))
    for origin,label in PARENTS.items():
        for key,name in NAMES.items():
            line('64,000，'+label+'，'+name,diff[origin+'_'+key])
    print('\n第一行来自[58,000 轮的重启对照](MATCH_EVAL_CN.md)，使用种子 68、69。'
          '模型、阶段、风险表和训练种子都与下方不同，只作参照。两起点均值只涉及 64,000 轮两组，'
          '表示每个起点平均多成功或少失败的局数，可能有半局。\n')
    print('### 配对结果和各任务的净增成功\n')
    print('| 64,000 轮起点与比较 | 败转胜 | 胜转败 | '+' | '.join(TASK_NAMES)+' |')
    print('|---|'+'---:|'*7)
    for origin in ORIGINS:
        for key,name in NAMES.items():
            row=diff[origin+'_'+key]['clean']
            print(f"| {PARENTS[origin]}，{name} | {row['wins']:,} | {row['losses']:,} | "
                  +' | '.join(signed(x) for x in row['by_task'])+' |')
    print('\n按表和任务分层，同一初态槽的所有重复局与六个模型共同重抽 5,000 次，'
          '每次先得到两个起点的差，再算等权均值。逐项区间取第 2.5 和 97.5 百分位，'
          '四项同时区间以四个成功率差相对于原差值的最大绝对偏差的第 95 百分位为半宽。'
          '固定五库曾用于筛选方法，区间只反映给定模型在这些初态槽上的不确定性。\n')
    print('## 训练抽样核验\n')
    print('按每张卡的开局顺序核对抽签值，B、C 的共同部分也逐次核对所选槽。'
          '首批 4,096 局的槽号、权重和观测在 B、C 之间相同。C 首次评分使用所属起点在 64,000 轮更新的分类器。'
          '最后三列比较 B 和 C 首次可能分裂前 8 步，两组的一致批数按每张卡分别计数。\n')
    print('| 起点 | 种子 | 三组共同抽签数 | B、C 共同槽数 | A、B 同槽数 | 采样前随机状态 | 采样后随机状态 | 实际动作 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for origin in ORIGINS:
        for r in streams[origin]:
            a=r['risk_actions']
            print(f"| {PARENTS[origin]} | {r['seed']} | {r['common']:,} | {r['risk_common']:,} | {r['common_with_flat']:,} | "
                  +' | '.join(str(a[k]['first_eight'])+' / 8' for k in ('before','after','actions'))+' |')
    print('\nA、B 同槽数的分母是三组共同抽签数。相同抽签或动作随机状态不保证后续仿真轨迹相同。'
          '这些重启对照不参与选模型，也不替代从 58,000 轮连续训练到 65,000 轮的成绩。\n')
    print('[预定方案](FINISH_CN.md) · [起点](finishParents65.json) · [五库汇总](finish65.json) · '
          '[此前不分裂的抽样核验](finishStreams65growplainu1000.json) · '
          '[此前有分裂的抽样核验](finishStreams65growtreeu1000.json) · [配对计算](finish_suite.py)')


if __name__=='__main__':
    render(*check(Path(sys.argv[1])))
