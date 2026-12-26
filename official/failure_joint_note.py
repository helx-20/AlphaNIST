"""Human-readable joint diagnostics. Rendering refuses inconsistent parent receipts."""
from pathlib import Path
from hashlib import sha256
import json
import sys
import numpy as np
from failure_joint import read
from failure_stats import LAWS,ENERGIES,AXES,CLASSES,RULES,COMPARISONS

LABEL=dict(ten='十档',slot='逐槽',success='成功',safety='安全失败',timeout='纯超时',
           U='全库均匀',N='不分裂',I='独立二分',M='反向二分')


def fixed(x,n=2):
    return f'{100*x:.{n}f}%'.replace('-','−')


def interval(row,n=2):
    y=row['value']
    lo,hi=row['joint']
    assert lo<y<hi and row['se']>0.
    return f'{fixed(y,n)} [{fixed(lo,n)}, {fixed(hi,n)}]'


def line(*seq):
    print('| '+' | '.join(map(str,seq))+' |')


def header(*seq):
    line(*seq)
    line('---',*['---:']*(len(seq)-1))


def marker(v):
    a,b=v['joint']
    return int(a>0)-int(b<0)


def load(root):
    pilot=json.loads((root/'failureJoint81pilot.json').read_bytes())
    d=json.loads((root/'failureJoint81formal.json').read_bytes())
    pre=set()
    for mode,r in (('pilot',pilot),('formal',d)):
        sig=[r['files'][p+t+s+mode+'.json'] for t in LAWS for p,s in (('mirror','76'),('failure','81'))]
        assert json.loads(json.dumps(read(root,mode,sig),allow_nan=False))==r
        for name in LAWS:
            parent=root/f'mirror{name}76{mode}.json'
            tmp=json.loads(parent.read_bytes())
            used={v['initial'] for v in tmp['records']}
            assert len(used)==len(tmp['records']) and used.isdisjoint(pre)
            pre.update(used)
            if mode=='formal':
                assert tmp['trial']==pilot['files'][f'mirror{name}76pilot.json']
    return d


def size_balance(classes,key):
    """Re-express the published uncentered share in weighted per-episode units."""
    hit=[classes[k] for k in ('safety','timeout')]
    s=classes['success']
    n=sum(h['count'] for h in hit)
    fail2=sum(h['count']*h['weighted_rms'][key]**2 for h in hit)/n
    ratio=s['weighted_rms'][key]/fail2**.5
    boundary=(n/s['count'])**.5
    share=ratio**2/(ratio**2+boundary**2)
    np.testing.assert_allclose(share,s['part'][key],atol=1.e-11,rtol=1.e-10)
    return ratio,boundary,share


def balance(d):
    print('### 成功局的单局梯度要多小，累计贡献才会小于失败局\n')
    print('把梯度先乘以各自的开局权重，再分别对成功局和所有失败局取均方根。若两者之比为 r，'
          '成功与失败各有 S、F 局，则成功局占未中心化二阶矩的比例为 $Sr^2/(Sr^2+F)$。'
          '两类各占一半时，r 等于失败局数除以成功局数后开平方。这里把上面的占比换个单位表示，不新增检验。\n')
    header('开局表','成功局数 / 失败局数','各占一半时的 r','实测 r，原始','实测 r，固定 Adam 分母')
    for t in LAWS:
        c=d['tables'][t]['moments']['classes']
        x,y=[size_balance(c,i) for i in range(2)]
        count=sum(c[j]['count'] for j in CLASSES[1:])
        line(LABEL[t],f"{c['success']['count']:,} / {count:,}",fixed(x[1]),fixed(x[0]),fixed(y[0]))
    print()


def energy(d):
    print('## 成功局的梯度有多大\n')
    print('只看独立预留的普通参照道。每局把所有动作的策略得分乘以各自动作的优势，再沿时间加总成向量。用平方范数的均值开方衡量典型大小，能保留各局方向抵消之前的波动。两张表有各自的开局概率。\n')
    header('开局表与结局','局数','占比','平均步数','原始均方根','固定 Adam 均方根','目标分布下原始均方根')
    for t in LAWS:
        m=d['tables'][t]['moments']
        for j in CLASSES:
            c=m['classes'][j]
            line(LABEL[t]+' · '+LABEL[j],f"{c['count']:,}",fixed(c['share']),f"{c['steps']:.1f}",
                 f"{c['rms'][0]:.3g}",f"{c['rms'][1]:.3g}",f"{c['target_energy'][0]**.5:.3g}")
    print('\n最后一列用开局权重还原到五任务等权、各任务内均匀的目标分布。每个任务的槽数不同，因此它与全库均匀抽槽有区别。下面的占比直接用估计量中的权重平方，分母为同表同列所有参照开局之和。每项方括号为八项同时 95% 区间。\n')
    header('成功局占比','原始','固定 Adam','原始，按步中心化','固定 Adam，按步中心化')
    rows=d['estimates']['success']['rows']
    for t in LAWS:
        line(LABEL[t],*[interval(rows[t+':'+k]) for k in ENERGIES])
    print('\n原始和固定 Adam 两列分别使用原策略梯度和固定分母缩放后的梯度。按步中心化时，先用两份独立估计的每步梯度均值分别扣除局长贡献，再算内积。这两列对应此前冻结试验的指标。单局交叉项可能为负。\n')
    balance(d)
    print('### 平均梯度能否相互抵消\n')
    print('先按结局分别加总带权梯度，取不同双卡批之间的内积，分母用不同批的总局数乘积之和。成功、失败都按全体开局计。前三项之和为总平均向量的平方估计，最后一列为每局带权梯度的平方均值。这些量使用未中心化的向量。\n')
    header('开局表与尺度','成功部分平方','失败部分平方','两倍交叉项','总均值平方','每局二阶矩')
    for t in LAWS:
        for col,lab in [('raw','原始'),('adam','固定 Adam')]:
            vals=d['tables'][t]['moments']['mean'][col]
            line(LABEL[t]+' · '+lab,*[f"{vals[k]:.5g}" for k in ('success','failure','interaction','total','second')])
    print('\n跨批比值只作描述，有限样本估计可能为负，未截断。平均梯度小可能来自方向抵消，不能据此忽略成功局对二阶矩的贡献。')


def efficiency(d):
    print('\n## 失败权重更均匀后，每万步能得到多少有效失败\n')
    print('每个原开局所有失败分支的权重之和记作 Y。出现至少一次失败记为一个失败开局。下表用各自的参照道估计不分裂的情况，再按所有候选道的新开局数折算二分增量。U 以同表参照道换算全库均匀开局，N 为实际表不分裂，I 为独立二分，M 为反向二分。两行 U 分开估计同一个基准。\n')
    header('开局表与分裂','总步数/开局','正权重均值','有效数占比','每万步失败开局','每万步有效失败','成本 × 二阶矩')
    for t in LAWS:
        rows=d['tables'][t]['objective']['primary']
        for r,x in rows.items():
            line(LABEL[t]+' · '+r,f"{x['c']:.2f}",f"{x['conditional_mean']:.4f}",fixed(x['ess_fraction']),
                 f"{x['positive_rate']:.4f}",f"{x['ess_rate']:.4f}",f"{x['failure']:.5f}")
    f=d['mean_square_ratio']
    m=[d['tables'][t]['objective']['primary']['N']['mu'] for t in LAWS]
    print(f'\n每万步有效失败数等于失败开局数乘以有效数占比。两份目标失败率估计为 {fixed(m[0],4)} 和 {fixed(m[1],4)}。同表内各方案使用同一估计，跨表的有效数比会比成本与二阶矩乘积的反比多一个 {f:.5f} 倍的因子。跨表方向按原定的成本与二阶矩乘积判断。\n')
    print('以候选池原道代替预留参照道估计不分裂的情况，检查底数变化是否影响结论。候选池真正执行的副本道不计入这个底数，候选原道在两路配对时仍照常抽动作。\n')
    header('候选原道','开局数','N 每万步有效失败','I 每万步有效失败','M 每万步有效失败','M 比 I 多用步数/开局','M 比 I 多省失败二阶矩/开局')
    for t in LAWS:
        item=d['tables'][t]
        v=item['objective']
        line(LABEL[t],f"{item['candidates']:,}",*[f"{v['sensitivity'][k]['ess_rate']:.4f}" for k in RULES[1:]],
             f"{v['extra_cost']:+.6f}",f"{v['extra_saving']:+.4g}")
    if not all(y['physical'] for t in LAWS for part in ('primary','sensitivity')
               for y in d['tables'][t]['objective'][part].values()):
        print('\n有部分估计超出理论范围。底数和增量来自不同样本，未作截断。')


def compare(d):
    print('\n## 以相同步数比较失败权重和梯度\n')
    print('C 是包含副本开销的平均步数，Q 是 Y 的二阶矩。下表列左项减右项，再除以该表的 U，负值表示左项消耗较小。每个开局表五行、四个指标共 40 项同时区间。梯度都按步中心化。\n')
    head=['C × Q','C × Var(Y)','原始梯度','固定 Adam']
    header('同表比较',*head)
    different=[]
    for t in LAWS:
        rows=d['estimates']['within']['rows']
        for a,b in COMPARISONS:
            name=RULES[a]+'−'+RULES[b]
            tag=t+':'+name.replace('−','-')+':'
            vals=[rows[tag+k] for k in AXES]
            line(LABEL[t]+' · '+name,*[interval(x,3) for x in vals])
            for k in (2,3):
                if marker(vals[0])*marker(vals[k])<0:
                    different.append(LABEL[t]+' '+name+' 的 '+head[k])
    print('\n下表比较相同规则下逐槽表相对十档表的变化。差值用十档表对应方案为分母。12 项单列为一组。\n')
    header('逐槽减十档',*head)
    for r in RULES[1:]:
        vals=[d['estimates']['across']['rows'][r+':'+k] for k in AXES]
        line(LABEL[r],*[interval(x,3) for x in vals])
        for k in (2,3):
            if marker(vals[0])*marker(vals[k])<0:
                different.append(LABEL[r]+'时逐槽减十档的'+head[k])
    if different:
        print('\n按事先约定，以下比较的梯度指标与失败权重的 C × Q 区间分居零两侧。')
        for item in different:print('- '+item)
    else:
        print('\n未发现某项梯度指标与 C × Q 的同时区间分居零两侧。方向尚未分清的项目仍然保留，不能据此认定两个目标等价。')


def render(d):
    print('# 成功局、失败权重与策略梯度\n')
    s=d['estimates']['success']['rows']
    for t in LAWS:
        stats=d['tables'][t]
        raw=stats['moments']['rms_ratio'][0]
        print(f"{LABEL[t]}表中，成功局的原始梯度均方根是失败局的 {fixed(raw,1)}。"
              f"计入开局权重和局数后，成功局占未中心化二阶矩的 {fixed(s[t+':raw']['value'],1)}，"
              f"占按步中心化指标的 {fixed(s[t+':centered']['value'],1)}。\n")
    energy(d)
    efficiency(d)
    compare(d)
    print('\n## 适用范围\n')
    print('使用同一第 72,000 轮策略。按[缩减后的方案](FAILURE_OPT_CN.md)，每张表只用首段 96 个双卡批。每批在两卡各预留 256 个参照道，'
          '3,328 条候选道供排名，512 条道用来实测新增分支。第 352 至 415 步出生的开局跟至首次终止，'
          '按安全失败、成功、纯超时的顺序判定，与重置记录和分支结局逐一校验。'
          '每个入选状态同时测三个后续，两路噪声相反，第三路独立。计价时只按二分，'
          '每对多走的步数以两路剩余时长的平均数计。')
    v=d['estimates']
    crit='、'.join(f"{v[k]['critical']:.5f}" for k in ('success','within','across'))
    print(f"\n各表独立，表内按双卡批配对有放回重抽 {v['reps']:,} 次，种子 {v['seed']}。"
          f"先汇总再取比值，8、40、12 项分别用最大绝对标准化偏差的 95% 分位，临界倍数依次为 {crit}。"
          '不跨组控制。区间仅反映冻结试验的批间变化，不包含不同开局间的梯度协方差、'
          '中心估计不确定性或重训波动。梯度使用未标准化的优势，只计策略项。最终参数变化还受到裁剪、'
          '优势标准化和多次优化器更新的影响。')
    print('\n[成功局比较约定](FAILURE_GRADIENT_CN.md) · [失败权重比较约定](FAILURE_JOINT_CN.md) · '
          '[训练中的失败权重](ROOT_FAILURE_CN.md) · [三路试验](MIRROR_TABLES_CN.md) · [计算结果](failureJoint81formal.json)')


if __name__=='__main__':
    render(load(Path(sys.argv[1])))
