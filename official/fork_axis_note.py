"""Rebuild the split-score holdout report using only the two compact receipts."""
import json,hashlib,sys
from pathlib import Path
import numpy as np

HOLD='4531a2107ef2f2f669b566a36338e66e29cde341d40f38a72841f7f25cfb3df2'
FIT='b7412a8fc3e769a46ba36cf9406b4258a673b4b66d1d6fa4172c55dfd7a73ef1'
LABEL=('原始目标，旧价','原始目标','固定分母目标','共同选中','仅原始目标','仅固定分母目标')
NAMES=('legacy','raw','scaled','common','raw_only','scaled_only')
TASK=('大齿轮','16 mm 插销','12 mm 插销','8 mm 插杆','RJ45')
FIELDS=('gear','peg16','peg12','rod8','rj45')
SCORE=('raw_suffix','raw_full','scaled_suffix','scaled_full')


def verify(z):
    assert z['capacity']==48*z['batches']
    for h in NAMES:
        v=z['observed'][h]
        x=np.asarray(z['task'][h])
        assert x.shape==(5,4) and sum(v[k] for k in FIELDS)==v['n']
        np.testing.assert_allclose(x.sum(0),[v[s] for s in SCORE],rtol=1.e-8,atol=1.e-8)
        np.testing.assert_allclose(x.sum(0)/z['capacity'],z['slots'][h],rtol=1.e-8,atol=1.e-8)
        if h in z['ranks']:
            r=z['ranks'][h]
            assert v['n']==r['obs_taken']<=r['taken']<=z['capacity']
            assert 0<=r['taken']-r['missing']<=v['n']
    for a in ('raw','scaled'):
        for k in z['observed'][a]:
            v=[z['observed'][m][k] for m in (a,'common',a+'_only')]
            assert np.isclose(v[0],v[1]+v[2],atol=1.e-7,rtol=1.e-9)


def render(x,y):
    assert tuple(x['scales'])==SCORE and y['hold']==HOLD
    assert all(x[k]==y[k] for k in ('actor','law','risk','nets','pin','version','cutoff','source','old'))
    h=x['partial']
    v=y['full']
    assert h['n']==117509 and h['validation']==39245 and v['n']==h['n']+h['validation']
    assert h['source']==v['source'] and h['linear']==v['linear']
    s=x['total']
    verify(s)
    for part in x['by_age'].values():
        verify(part)
    assert sum(p['capacity'] for p in x['by_age'].values())==s['capacity']==9216
    for m in NAMES:
        for k,val in s['observed'][m].items():
            assert np.isclose(val,sum(p['observed'][m][k] for p in x['by_age'].values()),rtol=1.e-9,atol=1.e-7)
    t=x['inference']
    assert (t['items'],t['reps'])==(12,5000)
    for a,b in [('raw','legacy'),('scaled','raw'),('scaled','legacy')]:
        r=t['tests'][a+'_minus_'+b]
        for j,k in enumerate(SCORE):
            assert np.isclose(r[k]['value'],s['slots'][a][j]-s['slots'][b][j],rtol=1.e-9,atol=1.e-9)
    out=['# 用哪种梯度给分裂打分？','']
    w=out.append
    def signed(v):
        return f"{v['value']:+.3f} [{v['joint'][0]:+.3f}, {v['joint'][1]:+.3f}]"
    a=t['tests']['scaled_minus_raw']
    w(f"**两种目标有取舍。** 在有双路记录的候选中，用固定 Adam 分母下的收益打分，相对用原始梯度打分，按固定分母计每个预留名额多省 {a['scaled_full']['value']:.2f} 个参考步，按原始梯度计少省 {-a['raw_full']['value']:.2f} 步。两列都包含分裂对共同前缀的影响。")
    w('')
    rank=s['ranks']['scaled']
    w(f"放回全部候选，固定分母目标选中的 {rank['taken']:,} 个来源中，{rank['missing']:,} 个缺少实际分裂数据（{100*rank['missing']/rank['taken']:.1f}%）。这些缺口无法靠已观测集合填补。这里不判全场排名或实训成功率。")
    w('')
    w('## 每个预留名额的实测收益')
    w('')
    w(f"按照[预先写下的口径](FORK_SCALE_CN.md)，以第 72,000 轮的策略和优化器为准。在 {h['n']:,} 个来源上拟合，另留 {h['validation']:,} 个来源。诊断集有 {s['batches']} 个双卡批、每卡 24 个名额。三个名单使用同一份时长预测。只有正分才分裂，空位记零。单个来源的净值为该尺度的梯度方差节省量除以每步参考方差，再减两路平均实际步数。下表按全部 {s['capacity']:,} 个名额平均，数值越大越好。")
    w('')
    w('| 名单 | 已用名额 | 占用步数 | 原始后缀 | 原始完整 | 固定分母后缀 | 固定分母完整 |')
    w('|---|---:|---:|---:|---:|---:|---:|')
    for m,label in zip(NAMES,LABEL):
        obs=s['observed'][m]
        w(f"| {label} | {obs['n']:,.0f} | {obs['d']:,.1f} | "+' | '.join(f'{v:+.2f}' for v in s['slots'][m])+' |')
    w('')
    w('后三行拆分同一套定价口径的两个名单，按共同来源逐个抵消。占用步数使用每份副本两路的平均剩余步数。')
    w('')
    w('### 差值与十二项同时 95% 区间')
    w('')
    w('| 对照 | 原始后缀 | 原始完整 | 固定分母后缀 | 固定分母完整 |')
    w('|---|---:|---:|---:|---:|')
    for key,label in [('scaled_minus_raw','固定分母减原始'),('raw_minus_legacy','原始改价减旧价'),('scaled_minus_legacy','固定分母减旧价原始')]:
        w('| '+label+' | '+' | '.join(signed(t['tests'][key][k]) for k in SCORE)+' |')
    w('')
    w(f"按采集来源、年龄分层，以双卡批为单位配对重抽 {t['reps']:,} 次。共同临界倍数为 {t['critical']:.4f}。只反映这套冻结数据的波动，未计入重新训练打分器及挑选问题的影响。留出批此前用于[任务分析](FORK_TASKS_CN.md)。")
    w('')
    w('## 换了哪些来源')
    w('')
    w('以下为固定分母目标减原始目标。净值按全部预留名额分摊，逐任务相加得到上表的完整收益差。分项只作描述。')
    w('')
    w('| 任务 | 共同 | 仅原始 | 仅固定分母 | 入选差 | 原始完整 | 固定分母完整 |')
    w('|---|---:|---:|---:|---:|---:|---:|')
    for j,f in enumerate(FIELDS):
        c,p,q=[s['observed'][m][f] for m in NAMES[3:]]
        delta=(np.array(s['task']['scaled'][j])-s['task']['raw'][j])/s['capacity']
        w(f"| {TASK[j]} | {c:,.0f} | {p:,.0f} | {q:,.0f} | {q-p:+,.0f} | {delta[1]:+.3f} | {delta[3]:+.3f} |")
    w('')
    w('| 采集 | 第几步 | 预留名额 | 原始完整贡献 | 固定分母完整贡献 |')
    w('|---|---:|---:|---:|---:|')
    for k,p in sorted(x['by_age'].items(),key=lambda kv:(kv[0].split('_')[0],int(kv[0].split('_')[1]))):
        name,age=k.split('_')
        gain=(np.array(p['slots']['scaled'])-p['slots']['raw'])*p['capacity']/s['capacity']
        w(f"| {'早期' if name=='early' else '扩展'} | {age} | {p['capacity']:,} | {gain[1]:+.3f} | {gain[3]:+.3f} |")
    w('')
    w('这些来源在同一年龄内竞争。进入混龄试验后，不同年龄争同一批名额，同一个开局最多选一次。第 24 步的增量不会自动出现在晚于这个时点才开始分裂的方案里。')
    w('')
    w('## 全场重排只核覆盖')
    w('')
    w('| 名单 | 入选 | 与原始目标重合 | 缺双路标签 | 有标签 |')
    w('|---|---:|---:|---:|---:|')
    for m,label in zip(NAMES[:3],LABEL):
        r=s['ranks'][m]
        w(f"| {label} | {r['taken']:,} | {r['intersect']:,} | {r['missing']:,} | {r['taken']-r['missing']:,} |")
    w('')
    w(f"每步参考方差只从拟合批的独立参照道估计。原始从旧价 89.6405 换到 {h['prices'][0]:.4f}，固定 Adam 分母为 {h['prices'][1]:,.2f}。诊断结束后，另用全部 {v['n']:,} 个来源拟合，重新定价为 {v['prices'][0]:.4f} 和 {v['prices'][1]:,.2f}。上表未使用后者。")
    w('')
    w('[诊断汇总](axisHold76.json) · [合并拟合记录](axisLog76.json) · [拟合](fork_axis_fit.py) · [覆盖和统计](fork_axis_hold.py) · [边界测试](test_fork_axis.py)')
    return '\n'.join(out)


if __name__=='__main__':
    def read(name,pin):
        b=(Path(sys.argv[1])/name).read_bytes()
        assert hashlib.sha256(b).hexdigest()==pin
        return json.loads(b)
    print(render(read('axisHold76.json',HOLD),read('axisLog76.json',FIT)))
