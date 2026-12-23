"""Render all calibrated thresholds, the separate validation repeat and the locked test."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from fixed_five import STAMP, TASKS
from route_selection import choose

NAMES={
    'poolplain59':'固定风险重采初态',
    'pooltree59':'固定风险重采初态并分裂',
    'flowplain59':'更新风险重采初态',
    'flowtree59':'更新风险重采初态并分裂',
    'histplain59':'分档和逐槽历史',
    'histtree59':'分档和逐槽历史加 2% 分裂',
    'histlight59':'分档和逐槽历史加 0.5% 分裂',
    'flatplain59':'全库均匀 PPO',
}
MODES={'old':'全旧','new':'全新','step':'逐步','start':'仅开局'}
TASK_NAMES=['大齿轮','16 mm 方销','12 mm 方销','8 mm 圆销','RJ45']


def signed(v):
    return f'{v:+.3f}'


def interval(pair):
    return f'[{signed(pair[0])}, {signed(pair[1])}]'


def gain(row,key='interval'):
    return f"{signed(row['pp'])} {interval(row[key])}"


def source(folder,kind,name):
    p=folder/f'route{kind}64-{name}.json'
    return json.loads(p.read_bytes()),sha256(p.read_bytes()).hexdigest()


def benefit_table(benefit):
    common=sum(a['common'] for a in benefit['records'])
    removed=sum(a['excluded_union'] for a in benefit['records'])
    assert common+removed==40960
    print('\n## 首帧分数高时，新策略是否更有优势\n')
    print(f'只看后两张复核表。四种运行共有 {common:,} 个可配对的回合，排除 {removed:,} 个。'
          '每种路由按自己的内点阈值分组，首帧严格高于阈值的用新策略起步。'
          '“赢”指全新成功但全旧失败，“输”反之。最后两列为实际路由相对两端多成功的局数。\n')
    print('| 方案 | 首帧 | 局数 | 全旧失败率 | 全新赢 | 全新输 | 赢减输 | 后续切换过 | 路由比全旧 | 路由比全新 |')
    print('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for k in ('step','start'):
        a=benefit['modes'][k]
        assert a['whole']['n']==common
        for g,title in [('high','高'),('low','低')]:
            r=a[g]
            n=r['n']
            v=r['new_old']
            rate=f'{sum(r["old"][1:])/n:.2%}' if n else '—'
            print(f'| {MODES[k]} | {title} | {n:,} | {rate} | {v["gains"]:,} | {v["losses"]:,} | '
                  f'{v["net"]:+,} | {r["changed"]:,} | {r["actual_old"]["net"]:+,} | {r["actual_new"]["net"]:+,} |')
    def diff(z):
        return f'{z["net"]:+,} 局（{z["pp"]:+.3f} 个百分点）'
    s=benefit['modes']['start']['splice']
    hi=benefit['modes']['start']['high']['actual_new']
    lo=benefit['modes']['start']['low']['actual_old']
    residual=s['actual_minus_splice']
    for f in ('gains','losses','net','n'):
        assert hi[f]+lo[f]==residual[f]
    flips=residual['gains']+residual['losses']
    print('\n仅开局方案若直接用高分组的全新结局、低分组的全旧结局拼接，'
          f'比全旧 {diff(s["vs_old"])}，比全新 {diff(s["vs_new"])}。'
          f'实际重跑比拼接 {diff(s["actual_minus_splice"])}。'
          '拼接用于分解两组的贡献，正式比较采用实际重跑。逐步路由会在后续重新判断，不适用这个等式。')
    print(f'\n实际重跑与拼接之间，{flips:,} 局的成败不同。'
          f'高分组赢 {hi["gains"]:,} 局、输 {hi["losses"]:,} 局，'
          f'低分组赢 {lo["gains"]:,} 局、输 {lo["losses"]:,} 局。相反方向的变化会在净差中抵消。')
    print('\n各组的任务比例可能不同。表中局数仅作描述，段落中的百分点按五任务等权计算。'
          '以上统计不改变任何阈值或路由决定。')


def traffic(routing):
    """Check whether changes in per-episode use reflect more switches or more full episodes."""
    targets=[]
    for mode in ('step','start'):
        data=routing[mode]
        p=data['pooled']
        assert len(data['by_task'])==5
        for k in ('episodes','actions','new','switches','changed','multiple','new_at_start',
                  'to_new','to_old','always_new','never_new'):
            assert sum(v[k] for v in data['by_task'])==p[k]
        for k in ('first_new','first_return'):
            assert sum(v[k]['episodes'] for v in data['by_task'])==p[k]['episodes']
        for v in [p,*data['by_task']]:
            size=v['episodes']
            assert 0<size<=v['actions'] and 0<=v['new']<=v['actions']
            assert abs(v['new']/v['actions']-v['fraction'])<1.e-12
            assert v['always_new']+v['never_new']+v['changed']==size
            assert v['first_new']['episodes']==size-v['never_new']
            assert v['multiple']<=v['first_return']['episodes']<=v['changed']
            assert v['always_new']<=v['new_at_start']<=v['first_new']['episodes']
            assert v['to_old']+v['to_new']==v['switches']>=v['changed']+v['multiple']
            if mode=='start':
                assert v['switches']==0
        targets.append(data['by_task'])
    out=[]
    for title,s,a in zip(TASK_NAMES,*targets,strict=True):
        assert s['episodes']==a['episodes']
        t=s['first_new']
        out.append((title,s['episodes'],s['new_at_start'],t['episodes'],t['median'],
                    s['first_return']['episodes'],s['fraction'],a['new_at_start']))
    return out


def timing_table(routing):
    print('\n### 五个任务分别何时用到新策略\n')
    print('每项 20,480 局。前五个指标来自逐步路由。首次使用的步数从 1 算起，只在用过新策略的回合内取中位数。'
          '最后一列是仅开局方案按自己的阈值选择新策略的局数。\n')
    print('| 任务 | 开局用新 | 至少一步用新 | 首次用新（步） | 切回过旧 | 新动作占比 | 仅开局方案选新 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for title,n,first,ever,at,back,ratio,single in traffic(routing):
        assert n==20480
        when='—' if at is None else f'{at:g}'
        print(f'| {title} | {first:,} | {ever:,} | {when} | {back:,} | {ratio:.2%} | {single:,} |')
    print('\n“至少一步用新”指至少有一步由新策略控制，包含开局就使用的回合。'
          '切回过旧的局数按回合去重，不能将这部分回合与未切换的直接比较来推断切换效果。')


def combined(lock):
    """Check pooled validation counts and both endpoint decisions without reading test outcomes."""
    pooled=lock['pooled']
    selected={}
    for k in MODES:
        v=pooled[k]
        a,b=[lock[t][k] for t in ('early','confirm')]
        assert a['level']==b['level']==v['level']
        for what in ('actions','new','success','total','excluded','switched'):
            assert v[what]==a[what]+b[what]
        totals=[[x+y for x,y in zip(ia,ib,strict=True)] for ia,ib in zip(a['by_task'],b['by_task'],strict=True)]
        assert len(totals)==5 and v['by_task']==totals and all(len(t)==3 and sum(t)>0 for t in totals)
        assert sum(t[0] for t in totals)==v['success'] and sum(map(sum,totals))==v['total']
        assert abs(sum(t[0]/sum(t) for t in totals)/5-v['macro'])<1.e-12
        assert v['total']+v['excluded']==81920
    for k in ('step','start'):
        keys=('old','new',k)
        best=choose([pooled[key] for key in keys])
        assert lock['decision'][k]==best and lock['interior'][k]==pooled[k]
        selected[k],=[key for key in keys if pooled[key]==best]
    return selected


def confirmation_table(lock):
    from route_tables import CONFIRM
    rows=[lock['reports'][str(s)] for s in CONFIRM]
    assert all(sum(row[k]['success'] for row in rows)==lock['confirm'][k]['success'] for k in MODES)
    if any(row[k]['valid']!=20480 for row in rows for k in MODES):
        return
    print('\n两张复核表分别列出，防止两次方向相反的变化在合计中抵消。每行 20,480 局。\n')
    print('| 复核表 | 全旧 | 全新 | 逐步 | 仅开局 | 逐步比全新 | 仅开局比全新 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for seed,row in zip(CONFIRM,rows,strict=True):
        a,b,c,d=[row[k]['success'] for k in MODES]
        print(f'| {seed} | {a:,} | {b:,} | {c:,} | {d:,} | {c-b:+d} | {d-b:+d} |')


def bank_change(result,mode):
    from fixed_five import SEEDS
    assert result['seeds']==list(SEEDS)
    r=result['pairs'][mode+'_minus_new']
    assert (r['candidate'],r['reference'])==(mode,'new')
    effect=r['outcomes']['clean']
    out=[]
    for v,t in zip(r['by_bank'],effect['by_bank'],strict=True):
        assert len(v)==3 and all(len(row)==3 and min(row)>=0 for row in v)
        assert sum(map(sum,v))==20480
        won=v[1][0]+v[2][0]
        lost=v[0][1]+v[0][2]
        assert won-lost==t
        out.append((sum(v[0]),won,lost))
    counts=result['counts']
    assert sum(i[0] for i in out)==counts['new']['success']
    assert sum(i[0]+i[1]-i[2] for i in out)==counts[mode]['success']
    assert sum(i[1] for i in out)==effect['won'] and sum(i[2] for i in out)==effect['lost']
    return out


def changes_table(result):
    a,b=[bank_change(result,k) for k in ('step','start')]
    print('\n### 分表看混合策略和全新的差别\n')
    print('每张表各 20,480 局。“赢”指混合成功但全新失败，“输”指混合失败但全新成功。'
          '两次仿真本身也可能造成成败变化，翻转的局数不能直接归因于路由。\n')
    print('| 测试表 | 全新成功 | 逐步赢 | 逐步输 | 逐步净增 | 仅开局赢 | 仅开局输 | 仅开局净增 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for s,(x,g,l),(y,u,v) in zip(result['seeds'],a,b,strict=True):
        assert x==y
        print(f'| {s} | {x:,} | {g:,} | {l:,} | {g-l:+d} | {u:,} | {v:,} | {u-v:+d} |')


def decision_table(lock):
    selected=combined(lock)
    print('\n## 四张验证表合并后的选择\n')
    print(f'逐步方案与两端一起比较选中**{MODES[selected["step"]]}**，'
          f'首帧方案与两端一起比较选中**{MODES[selected["start"]]}**。'
          '两种混合方案的阈值都在前两张表确定。这里使用四张表的实际仿真成绩，'
          '不计首帧扫描时由两端成绩拼接的预计值。\n')
    print('| 方案 | 阈值 | 新动作 | 成功局 / 有效局 | 成功率 | 相对全新，百分点 |')
    print('|---|---:|---:|---:|---:|---:|')
    for k,title in MODES.items():
        x=lock['pooled'][k]
        lev=f"{x['level']:.9g}" if k in ('step','start') else '—'
        pp=signed(100*(x['macro']-lock['pooled']['new']['macro'])) if k!='new' else '—'
        print(f"| {title} | {lev} | {x['new']/x['actions']:.2%} | {x['success']:,} / {x['total']:,} | "
              f"{x['macro']:.3%} | {pp} |")
    print('\n合并成绩包含用来挑阈值的两张表。另两张复核表的独立比较见上表。'
          '即使某个端点入选，仍按原计划测试已锁定的两个混合方案。')
    return selected


def report(folder,name,final):
    val,_=source(folder,'Validation',name)
    decision,proof=source(folder,'Lock',name)
    assert val['proof']==proof and val['name']==name and val['task_order']==list(TASKS)
    for role in ('old','new'):
        assert val[role]==decision['proof'][role]
    first=decision['interior']['start']['level']
    threshold=val['level']
    assert threshold==decision['interior']['step']['level']
    early=val['early']['rows']
    repeat=val['confirm']['rows']
    best,=[r for r in early if r['level']==threshold and r['mode']=='step']
    assert len(early)==9 and len(repeat)==4
    assert choose(early[2:8])==best
    second=choose([a for a in early[2:8] if a is not best])
    assert second['level']!=threshold
    def margin(r):
        diff=100*(best['macro']-r['macro'])
        if best['total']==r['total']==val['early']['trials']:
            return f"{best['success']-r['success']:+,d} 局（{diff:+.3f} 个百分点）"
        return f"{diff:+.3f} 个百分点（有效局数见表）"
    assert [r['level'] for r in repeat]==[1.,-1.,threshold,first]
    print(f'# 路由验证 · {NAMES[name]}\n')
    print(f'逐步路由在前两张验证表选出的阈值为 **{threshold:.9g}**。'
          f'另两张复核表比全旧策略 {gain(repeat[2]["vs_old"])} 个百分点，'
          f'比全新策略 {gain(repeat[2]["vs_new"])} 个百分点。括号内为按初态配对的 95% 区间。\n')
    print('旧模型为官方 54,000 轮，候选新模型为同起点训练到 59,000 轮的单个检查点。'
          '每步用第 53,000 轮轨迹训练的固定分类器对当前状态打分，五项任务共用一个阈值，严格高于时切换为新策略，否则回到旧策略。'
          '只在开局选择的对照另外定阈值，锁定阈值后都在仿真中实际执行。')
    for key,title in [('early','筛选'),('confirm','复核')]:
        data=val[key]
        print(f'\n## {title}的两张验证表\n')
        print(f'共 {data["trials"]:,} 局，{data["slots"]:,} 个不同初态。'
              '下表的成功率按五任务等权。接管比例按实际使用新策略的动作数计算。')
        print()
        print('| 方案 | 阈值 | 新动作 | 成功局 / 有效局 | 成功率 | 相对全旧，百分点 | 相对全新，百分点 |')
        print('|---|---:|---:|---:|---:|---:|---:|')
        for j,a in enumerate(data['rows']):
            tag=['全旧','全新'][j] if j<2 else MODES[a['mode']]
            if j>=2 and a['mode']=='step' and a['level']==threshold:
                tag+='（入选）'
            level=f"{a['level']:.9g}" if j>=2 else '—'
            band='simultaneous' if key=='early' and a['mode']=='step' and j>=2 else 'interval'
            print(f"| {tag} | {level} | {a['new']/a['actions']:.2%} | {a['success']:,} / {a['total']:,} | "
                  f"{a['macro']:.3%} | {gain(a['vs_old'],band) if j!=0 else '—'} | "
                  f"{gain(a['vs_new'],band) if j!=1 else '—'} |")
        if key=='early':
            print(f"\n入选档比第二名（阈值 {second['level']:.9g}）{margin(second)}，"
                  f"比全旧 {margin(early[0])}。名次按这两张表确定，小幅领先可能受仿真波动影响。")
            print('\n六档由旧策略的动作前风险分位数给出，目标触发步数占比分别为 0.5%、2%、10%、35%、70%、95%。'
                  '按逐步路由成功率择优，平手时优先用较少的新动作，再选较高阈值。六档差值区间使用同批重抽中六档最大绝对偏差的 95% 分位数，两个参照分别计算。'
                  '首帧方案只用两端成败扫描产生候选，再实际仿真。筛选成绩可能偏高。')
        else:
            print('\n复核没有重选阈值。两段都按表、任务、初态槽配对重抽 5,000 次，同一槽上的各次评测一起取样。'
                  '复核表和全旧、全新、首帧对照列的是逐项区间。')
    confirmation_table(decision)
    selected=decision_table(decision)
    benefit,_=source(folder,'Benefit',name)
    assert benefit['name']==name and benefit['proof']==proof and benefit['tasks']==list(TASKS)
    assert [v['seed'] for v in benefit['records']]==val['confirm']['seeds']
    for m in ('start','step'):
        assert benefit['modes'][m]['level']==decision['interior'][m]['level']
    benefit_table(benefit)
    print('\n## 固定五张测试表\n')
    if final:
        result,_=source(folder,'Test',name)
        assert result['validation_lock']==proof and result['manifest']==STAMP
        assert result['selected']==selected
        assert result['models']==decision['proof'] and result['tasks']==list(TASKS)
        print(f'![逐步路由六档筛选和两种路由的复核及五库结果](routeCurve64{name}.png)\n')
        print('同一批 102,400 局，按 37,530 个初态槽重抽。此处保留两种路由实际运行的结果，包含验证时全旧或全新更好的情况。\n')
        print('| 方案 | 成功局 | 成功率 | 安全失败 | 纯超时 | 相对全旧，百分点 | 相对全新，百分点 |')
        print('|---|---:|---:|---:|---:|---:|---:|')
        for k in ('old','new','step','start'):
            x=result['counts'][k]
            diffs=[]
            for ref in ('old','new'):
                if k==ref:
                    diffs.append('—')
                elif k=='old':
                    row=result['pairs']['new_minus_old']['outcomes']['clean']['macro']
                    diffs.append(gain(dict(pp=-row['pp'],interval=[-v for v in reversed(row['interval'])])))
                else:
                    diffs.append(gain(result['pairs'][k+'_minus_'+ref]['outcomes']['clean']['macro']))
            print(f"| {MODES[k]} | {x['success']:,} | {x['macro']:.3%} | {sum(x['by_task']['safety']):,} | "
                  f"{sum(x['by_task']['timeout']):,} | {diffs[0]} | {diffs[1]} |")
        print()
        for k in ('step','start'):
            r=result['routing'][k]['pooled']
            print(f"{MODES[k]}方案在四张验证表合计与两端比较时选中{MODES[result['selected'][k]]}。"
                  f"实际混合测试用新动作 {r['fraction']:.2%}，有 {r['changed']:,} 局切换，{r['multiple']:,} 局切换至少两次。\n")
        print('| 任务 | 全旧 | 全新 | 逐步 | 仅开局 | 逐步相对全旧净增 |')
        print('|---|---:|---:|---:|---:|---:|')
        for i,t in enumerate(TASK_NAMES):
            old,new,step,start=[result['counts'][k]['by_task']['clean'][i] for k in ('old','new','step','start')]
            print(f'| {t} | {old:,} | {new:,} | {step:,} | {start:,} | {step-old:+d} |')
        changes_table(result)
        timing_table(result['routing'])
        print('\n区间反映给定两版模型的评测波动，不包含训练随机性的影响。五张表此前用于方法筛选，'
              '这些路由阈值只从验证表确定。')
    else:
        print('阈值已锁定，测试成绩待五张表完成。')
    links=['Validation','Benefit','Lock','Screen','Start']+(['Test'] if final else [])
    print('\n'+' · '.join(f'[{k}](route{k}64-{name}.json)' for k in links))


if __name__=='__main__':
    assert len(sys.argv)==4 and sys.argv[3] in ('validation','final')
    report(Path(sys.argv[1]),sys.argv[2],sys.argv[3]=='final')
