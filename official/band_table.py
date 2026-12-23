"""Report fixed-history forecasts separately from the PPO endpoint."""
from pathlib import Path
import json
from band_forecast import BANDS,GRID
from state_risk import digest
import numpy as np


NAMES={'bandweak':'安全分，8 局','band':'安全分，32 局',
       'bandfirm':'安全分，128 局','bandtotal':'总风险，32 局'}


def delta(row,name,control,key='brier'):
    return (row[name][key]-row[control][key])*1e6


def report(data):
    assert data['diagnostic_only'] and list(data['arms'])==list(BANDS)
    assert data['grid']=={k:list(v) for k,v in GRID.items()}
    pilot=data['pilot']
    periods=['all'] if pilot else ['all','early','later']
    for x in data['arms'].values():
        assert len(x['workers'])==2
        for w in x['workers']:
            assert len(w['windows'])==(2 if pilot else 19)
        for period in periods:
            row=x[period]
            assert list(row)==['totals','no_bad','prior_bad']
            for m in GRID:
                one,two=[row[s][m] for s in ('no_bad','prior_bad')]
                total=row['totals'][m]
                a,b=one['weighted_starts'],two['weighted_starts']
                assert a>0 and b>0 and np.isclose(a+b,total['weighted_starts'])
                for field in ['failure_rate','log_loss','brier']:
                    np.testing.assert_allclose((a*one[field]+b*two[field])/(a+b),total[field],
                                               rtol=1e-12,atol=1e-15)
    arms=list(data['arms'].values())
    def span(values,digits=1):
        return f'{min(values):+.{digits}f} 至 {max(values):+.{digits}f}'
    def show(m,c,key='brier',subset='totals',period='all'):
        return span([delta(x[period][subset],m,c,key) for x in arms])
    out=['# 哪种历史信息更能预测随后开局的失败',
         '',
         '在第 9 组四条训练轨迹上，我们分别重算了同一批开局的失败概率。'
         '以下数值为四条轨迹上的最小值至最大值。负值表示第一种估计的误差更小。'
         '这些范围描述训练记录之间的差异，不能当成置信区间。',
         '',
         '## 同样借用 32 局历史，改变参照组',
         '',
         '表内为平均概率平方误差（Brier 分数）相对同任务估计的变化，单位为百万分之一。'
         '“尚无失败”只看已纳入历史的开局，不含等待结算的最近 350 步。',
         '',
         '|借用的历史|全部|尚无失败|已有失败|全部的平均对数损失变化，同一单位|',
         '|---|---:|---:|---:|---:|']
    for name,desc in [('cell','同任务同起始类型'),('band','同任务同安全风险档'),
                      ('bandtotal','同任务同总风险档')]:
        out.append('|'+desc+'|'+'|'.join([show(name,'history',subset=k)
                                          for k in ('totals','no_bad','prior_bad')]+[
                                              show(name,'history','log_loss')])+'|')
    out+=['','## 安全风险档和起始类型相比，差异来自哪些开局','',
          '两种估计都借用 32 局。以下是安全风险档减去同起始类型的平方误差，单位为百万分之一。'
          '每类的总体贡献等于类内差乘以该类的加权份额，四舍五入前两项之和等于总差。','',
          '|实际开局抽样|尚无失败份额|已有失败份额|尚无失败贡献|已有失败贡献|总差|',
          '|---|---:|---:|---:|---:|---:|']
    for m,x in data['arms'].items():
        r=x['all']
        share=r['no_bad']['cell']['weighted_starts']/r['totals']['cell']['weighted_starts']
        a=share*delta(r['no_bad'],'band','cell')
        b=(1-share)*delta(r['prior_bad'],'band','cell')
        c=delta(r['totals'],'band','cell')
        assert abs(a+b-c)<1e-7
        out.append(f'|{NAMES[m]}|{share:.2%}|{1-share:.2%}|{a:+.1f}|{b:+.1f}|{c:+.1f}|')
    out+=['','## 保持参照组，改变借用量','',
          '每行以同一参照组的 32 局为基准。对数损失对自信却预测错误的开局更敏感。'
          '两项的差值都乘以一百万。','',
          '|参照组|8 局平方误差变化|8 局对数损失变化|128 局平方误差变化|128 局对数损失变化|',
          '|---|---:|---:|---:|---:|']
    for label,key in [('同任务','task'),('同类型','type'),('安全风险档','safety'),('总风险档','any')]:
        low,base,high=[m for m,(group,k) in GRID.items() if group==key]
        out.append('|'+label+'|'+'|'.join(show(m,base,key) for m in (low,high)
                                           for key in ('brier','log_loss'))+'|')
    if not pilot:
        out+=['','## 在尚无失败的开局中，分档的作用是否随训练变化','',
              '同样借用 32 局，下表为各组相对同任务估计的平方误差变化，单位为百万分之一。','',
              '|参照组|第 1–4 次刷新|第 5–19 次刷新|','|---|---:|---:|']
        for m,desc in [('cell','同类型'),('band','安全风险档'),('bandtotal','总风险档')]:
            out.append('|'+desc+'|'+'|'.join(show(m,'history',subset='no_bad',period=k)
                                               for k in ('early','later'))+'|')
    out+=['','## 分母和基准误差','',
          '每行是一个实际训练配置。最后三列都按开局权重折算，平方误差使用同任务 32 局估计。','',
          '|实际开局抽样|纳入的开局数|尚无失败的份额|失败率|平方误差|','|---|---:|---:|---:|---:|']
    for m,x in data['arms'].items():
        base=x['all']['totals']['history']
        pct=x['all']['no_bad']['history']['weighted_starts']/base['weighted_starts']
        out.append(f"|{NAMES[m]}|{x['starts']:,}|{pct:.2%}|{base['failure_rate']:.3%}|{base['brier']:.6f}|")
    out+=['','## 计算方法','',
          '每张卡各自统计。按开局时刻每 1,600 步划一批，再等 350 步让该批全部结束。'
          '从第 1,950 步首次更新起，用当时已纳入的整批记录预测随后抽到的开局。'
          '保留剩余训练时间至少 350 步的所有开局，避免只算恰好能提前结束的短局。'
          '训练的超时上限为 350 步。','',
          '每种估计都把安全失败和纯超时计为失败。历史半衰期为 300 次更新。'
          '任务失败率先用 100 局中 1 次失败平滑，分组时再向任务均值借用 32 局。'
          '设本槽历史有 N 局、F 次失败，参照组均值为 r，借用 k 局后的概率为 (F+kr)/(N+k)。'
          '风险档按每个任务的初始观测排名，分界在前 1%、5%、10%、25%、50%。'
          '安全分只用于分档，估计的仍是任意失败的概率。','',
          '每局误差乘以均匀目标概率与实际开局概率之比，再除以权重总和。'
          '双卡同组汇总，四条训练轨迹分别报告。不把时间成本或抽样分数当作失败概率。'
          '这里固定训练历史和后续轨迹，改变抽样会影响策略及其未来数据。'
          '预测更准能否提高最终装配成功率，仍由配对训练和测试决定。']
    if not pilot:
        out+=['','[训练轨迹上的分项统计](bandForecast53.json) · [五库成功率](develop9.json) · [8741 分表](bandStudy.json) · '
              '[复算代码](band_forecast.py)']
    return '\n'.join(out)


if __name__=='__main__':
    x=json.loads(Path('bandForecast53.json').read_bytes())
    assert not x['pilot'] and digest(Path('bandStudy.json'))==x['study']
    print(report(x))
