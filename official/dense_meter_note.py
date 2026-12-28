"""Render the predeclared frozen comparison, preserving nonidentified estimates."""
from pathlib import Path
import hashlib,json,sys
from dense_meter_stats import analysis,ARMS


def fmt(r,units='%',digits=2):
    if r is None:
        return '不估计'
    if not r.get('identified',True):
        return f'{r["point"]:.3g}{units}（方向未定）'
    return (f'{r["point"]:+.{digits}f}{units} '
            f'[{r["lo"]:+.{digits}f}, {r["hi"]:+.{digits}f}]')


def describe(z,scale,title):
    params=z[scale]
    a=params['estimates']
    assert params['n']==96 and params['draws']==10000
    assert len(a)+len(params['omitted'])==24 and params['seed']==97841
    print(f'\n### {title}\n')
    print(f'共 {len(a)} 项有估计值，同时区间临界倍数 {params["critical"]:.4f}。'
          '方向未定表示投影的分子或分母下界未超过零，此时倍率和按方向折算的变化只列点估计。')
    print('\n| 范围 | P 方差 | M 方差 | D 方差 | M 比 P | D 比 P | D 比 M |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for j,k in enumerate(('整段','首小批')):
        key=('sweep_','mini_')[j]
        out=[k]+[f'{x:.6g}' for x in params['variance'][j]]
        print('| '+' | '.join(out+[fmt(a[key+'delta_'+s]) for s in ('MP','DP','DM')])+' |')
    print('\n| 范围 | 组 | 与 P 的均值内积 | 投影倍率 | 恢复到 P 同投影后的方差变化 | 均值偏移平方 |')
    print('|---|---|---:|---:|---:|---:|')
    for j,k in enumerate(('整段','首小批')):
        key=('sweep_','mini_')[j]
        print(f'| {k} | P | {fmt(a[key+"signal_P"],"",8)} | 1 | 0 | 0 |')
        for arm in ARMS[1:]:
            row=[k,arm,fmt(a[key+'cross_'+arm],'',8),fmt(a.get(key+'project_'+arm),'',3),
                 fmt(a.get(key+'matched_'+arm)),fmt(a[key+'shift2_'+arm],'',8)]
            print('| '+' | '.join(row)+' |')


def render(root):
    file=root/'denseMeter97.json'
    d=json.loads(file.read_bytes())
    assert d==analysis(root/'denseGram97formal.json')
    print('# 提高成败都有过的初态占比，原 PPO 的策略梯度怎么变\n')
    print('[登记方案](DENSE_PROBE_CN.md) · [三份训练集](DENSE_BANK_CN.md) · '
          '[逐批内积](denseGram97formal.json) · [估计与区间](denseMeter97.json)\n')
    main=d['groups']['settled']['full']['estimates']
    print('固定同一个第 84,000 轮策略。相对原训练数据 P，'
          f'多加一倍样本的 M 整段梯度方差变化 **{fmt(main["sweep_delta_MP"])}**，'
          f'多加七倍的 D 为 **{fmt(main["sweep_delta_DP"])}**。'
          '方差取各组围绕自己均值的协方差迹。区间为同一组分析中的 95% 同时区间，括号内沿用前面的单位。\n')
    assert main['sweep_matched_D']['identified'] and main['sweep_project_D']['lo']<1<main['sweep_project_D']['hi']
    assert main['sweep_matched_D']['lo']<0<main['sweep_matched_D']['hi'] and main['sweep_delta_DP']['hi']<0
    assert main['sweep_delta_MP']['lo']<0<main['sweep_delta_MP']['hi']
    print('D 的波动降幅可以与零区分，M 的区间包含零。'
          f'不过 D 沿 P 平均方向的信号倍率只有 {fmt(main["sweep_project_D"],"",3)}，其区间包含 1。'
          f'把 D 的这一分量调到与 P 相同的强度后，方差变化估计为 {fmt(main["sweep_matched_D"])}。'
          '这个区间很宽，目前不能认定单位信号的波动降低，也未达到原方差减半的目标。\n')
    print('三组都保留原训练集的所有初态。额外样本集中在历史上有时成功、有时失败的初态。'
          '原算法按各自训练集算重要性权重，因此期望梯度也可能改变。'
          '按 P 的方向恢复投影仅是诊断，不会把某组梯度改写后用于训练。')
    print('\n## 仿真记录\n')
    print('96 个独立双卡批次，每组每批 8,192 道各走 384 步。'
          '完成数覆盖整个采集过程，按真实结局计数，未结束的局不计入完成数。'
          '末段优势标准差是各卡各批标准化前的标准差均值。')
    print('\n| 组 | 完成 | 成功 | 安全失败 | 纯超时 | 训练流失败比例 | 末段优势标准差 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for name,arm in zip(ARMS,('plain','mildbag','deepbag'),strict=True):
        facts=d['details'][arm]
        bad,n,won,lost,late=facts['count']
        assert not bad and n==won+lost+late
        print(f'| {name} | {n:,} | {won:,} | {lost:,} | {late:,} | {(lost+late)/n:.3%} | {facts["std"][1]:.5f} |')
    print('\n不同训练流的失败比例只衡量数据构成。成功率结论要看同一套五库。'
          '全部比较使用未更新的同一参数，不能据此估计多步优化后的实际改变量。')
    for period,label in [('settled','主比较，自动重置后的第 353–384 步'),('first','补充，统一时钟下的第 1–32 步')]:
        print('\n## '+label)
        describe(d['groups'][period],'full','全部策略参数')
        describe(d['groups'][period],'mean_only','去掉八个标准差参数的诊断')
    print('\n各段和参数范围各自校正，不跨表挑最优。均值内积和偏移平方以不同批次交叉相乘估计，'
          '负点值原样保留。没有稳定正方向时，不能用恢复投影一列声称降噪。')
    print(f'\n模型摘要 `{d["actor"]}`，结果摘要 `{hashlib.sha256(file.read_bytes()).hexdigest()}`。')


if __name__=='__main__':
    render(Path(sys.argv[1]))
