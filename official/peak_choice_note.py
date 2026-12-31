"""Report original outcomes, not auxiliary sensor classifications, as the criterion for sampling."""
from pathlib import Path
import json,sys,hashlib

TITLES={'prior':'冻结的原网络','base':'只学原成败','half_any':'一半任一峰','half_run':'一半连续峰',
        'union_any':'完整并入任一峰','union_run':'完整并入连续峰'}
TASKS=['大齿轮','16 毫米销','12 毫米销','8 毫米圆杆','RJ45']


def fmt(x):
    if float(x).is_integer():
        return f'{int(x):,}'
    return f'{x:,.1f}'


def plus(x):
    return f'+{fmt(x)}' if x>0 else fmt(x)


def rows(t,k):
    return t['methods'][k]['table']['-1']['labels']


def show(t,main):
    print('每个任务内取分数最高的一成。表中“原失败”含超力、其他安全失败与纯超时。最后两列是仍然按原规则成功的局数。')
    print()
    print('| 评分方式 | 原失败 | 其中超力 | 纯超时 | 成功中出现峰值 | 成功中出现连续峰值 |')
    print('|---|---:|---:|---:|---:|---:|')
    for k,title in TITLES.items():
        r=rows(t,k)
        assert abs(t['methods'][k]['table']['-1']['mass']-.1*t['n'])<1.e-5
        print('| '+title+' | '+' | '.join(fmt(r[v]['top']) for v in ('failure','contact','timeout','hidden','run'))+' |')
    print('| 全部试次 | '+' | '.join(fmt(rows(t,'base')[v]['n']) for v in ('failure','contact','timeout','hidden','run'))+' |')
    print()
    print('下表与只学原成败相比。新增和移出只算原来确实发生了该结局的试次。并列时按名额比例计数。')
    print()
    print('| 加入的标签 | 结局 | 新增 | 移出 | 净多覆盖 | 同时 95% 区间（局） |')
    print('|---|---|---:|---:|---:|---|')
    for k in ('half_any','half_run'):
        for v,lab in [('failure','总失败'),('contact','超力')]:
            cell=t['paired']['items'][k+'_'+v]
            r=rows(t,k)[v]
            l,h=cell['interval']
            assert abs(cell['net']-r['new']+r['lost'])<1.e-6
            ci=f'[{l:+.2f}, {h:+.2f}]' if cell['variable'] else '本样本没有变动'
            print(f"| {TITLES[k]} | {lab} | {fmt(r['new'])} | {fmt(r['lost'])} | {plus(cell['net'])} | {ci} |")
    print()
    print('实际抽样一半均匀、一半按分数分配。后两列以同一批均匀抽样为基准，方差比 1 表示相同，越小越好。')
    print()
    print('| 评分方式 | 每万抽总失败 | 每万抽超力 | 每局步数 | 权重平方均值 | 总失败方差比 | 超力方差比 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for k,title in TITLES.items():
        q=t['methods'][k]['proposal']
        f=q['failure']
        u=q['contact']
        print(f"| {title} | {10000*f['drawn']:.2f} | {10000*u['drawn']:.2f} | {q['cost']:.2f} | {q['mean_w2']:.3f} | {f['ratio']:.4f} | {u['ratio']:.4f} |")
    q=t['methods']['base']['proposal']
    print(f"| 均匀 | {10000*q['failure']['target']:.2f} | {10000*q['contact']['target']:.2f} | {q['uniform_cost']:.2f} | 1 | 1 | 1 |")
    print()
    print('下表相对只学原成败，前两列增量越大，说明在同等抽数或步数内遇到的原失败越多。最后一列比较回权估计的波动，负值代表方差较低。括号给出本表 12 项的近似 95% 同时区间。')
    print()
    print('| 加入的标签 | 结局 | 每万抽增量 | 每百万步增量 | 同步数方差变化（%） |')
    print('|---|---|---:|---:|---:|')
    for k in ('half_any','half_run'):
        for v,lab in [('failure','总失败'),('contact','超力')]:
            fields=[]
            for m in ('draw','steps','variance'):
                item=t['yield_check']['items'][k+'_'+v+'_'+m]
                lo,hi=item['interval']
                fields.append(f"{item['diff']:+.2f}（{lo:+.2f} 至 {hi:+.2f}）" if item['variable'] else '无法估计')
            print('| '+TITLES[k]+' | '+lab+' | '+' | '.join(fields)+' |')
    print()
    print(f"这组比较固定拟合出的分数，计算每个初态对抽样概率、成本和方差比的影响，包括每层分数归一化随样本变化的影响。同初态的重复试次合在一起，按初态独立赋正负号 10,000 次，取最大绝对标准化变化的第 95 百分位，临界倍数为 {t['yield_check']['critical']:.5f}。")
    if main:
        print()
        print('分任务核对。每格是这一组在该任务前一成中覆盖的原总失败局数。')
        print()
        print('| 任务 | 只学原成败 | 一半任一峰 | 一半连续峰 | 全部原失败 |')
        print('|---|---:|---:|---:|---:|')
        for j,lab in enumerate(TASKS):
            def counts(k):
                return t['methods'][k]['table'][str(j)]['labels']['failure']
            print('| '+lab+' | '+' | '.join(fmt(counts(k)['top']) for k in ('base','half_any','half_run'))+' | '+fmt(counts('base')['n'])+' |')


def note(root):
    def read(name):
        return json.loads((root/name).read_bytes())
    def digest(name):
        return hashlib.sha256((root/name).read_bytes()).hexdigest()
    q=read('peakChoices125.json')
    s=read('peakAudit125formal.json')
    fit=read('peakFit125.json')
    assert q['fit']==digest('peakFit125.json') and fit['archive']==digest('peakAudit125formal.json')
    main=q['primary']
    tr=q['transfer']
    a=s['summary']['train'][0]
    u=s['summary']['test'][0]
    assert a['n']==204800 and u['n']==main['n']==40960 and tr['n']==102400
    assert rows(main,'base')['failure']['n']==u['safety']+u['timeout']
    assert a['hidden']==fit['heads']['any']['labels'][1] and a['twice']==fit['heads']['run']['labels'][1]
    print('# 只给关键度模型加密读数，能否多抽到原规则下的失败')
    print()
    y=[rows(main,k)['failure']['top'] for k in ('base','half_any','half_run')]
    print(f"固定十万轮动态重开策略，留出 40,960 个训练库初态。在同样的 4,096 个名额里，只学原成败覆盖 **{fmt(y[0])} 局**原失败。加入任一次过线后覆盖 **{fmt(y[1])} 局**，加入连续两次过线后覆盖 **{fmt(y[2])} 局**。奖励、终止、动作和测试都保持原规则。")
    print()
    print('## 每局只产生一份额外标签')
    print()
    print(f"训练库拟合部分 204,800 局，其中 {a['success']:,} 局按原规则成功。成功局里有 {a['hidden']:,} 局至少一次超过 50 牛，{a['twice']:,} 局连续两次超过 50 牛。两种标签都只在原成功样本上额外拟合。每次相隔 1.25 毫秒，连续读数可以跨动作，不跨局。")
    print()
    print('关键度只看动作前的初态。用十万轮末网络的冻结特征，先对原三类输出做一次线性校正。令原安全失败与超时概率之和为 p，成功条件下有峰值的概率为 h。两种标签各拟合一个 h，互不影响原成败预测。主表按 p + 0.5 × (1 − p) × h 排序，同时列出完整并入时的 p + (1 − p) × h 作参照。')
    print()
    print('## 训练库留出，原噪声，350 步上限')
    print()
    show(main,True)
    print()
    print('## 五库补录，六成噪声，375 步上限')
    print()
    print('以下另看能否迁移到五库。原网络、两种标签和名单比例都不再调。按库和任务分层，同初态共用平均起点分数。保留初态实际出现次数，10,240 个名额。五库汇总在立项前已经见过，结果作补充。')
    print()
    show(tr,False)
    print()
    print('## 证据能支持到哪一步')
    print()
    print('每个任务内初态随机排序，80 批拟合，16 批留出。本次两部分没有完全相同的初态，也未与五库重叠，既有策略和底层网络可能学过训练库初态。每批五个任务各 512 局，每局保留第一次终止。校验全部动作的末次子步判定与原传感器一致。')
    print()
    print(f"每组四项同时区间各做 10,000 次配对重抽。训练库按任务分层，五库按库和任务分层，每层同初态一起抽。临界倍数分别为 {main['paired']['critical']:.5f} 和 {tr['paired']['critical']:.5f}。区间固定模型、名单边界和试次权重，不包含重新拟合或训练种子的波动。")
    print()
    print('抽样和方差用同一批已记录试次回算。对每个试次 i，记目标概率为 Pᵢ，抽样概率为 Qᵢ，训练时按 Pᵢ/Qᵢ 回权。原失败指示为 Fᵢ，局长为 Tᵢ。同等仿真步数下的渐近方差系数用 E_Q[T] × (E_Q[(PᵢFᵢ/Qᵢ)²] − E_P[F]²) 计算。超力列单独替换指示变量。任务内保留一半均匀份额，故权重至多为 2。')
    print()
    print('这次检验哪些信息适合挑开局，不包含历史加份和读档重开。名单覆盖、预计抽到的失败数、二值指标的方差各回答不同问题。没有用峰值修改正式成败，也不能由这些数字推断策略梯度方差或训练后成功率。')


if __name__=='__main__':
    note(Path(sys.argv[1]))
