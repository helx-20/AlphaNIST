"""Readable count tables for the fixed, pre-reset pose replay."""
from pathlib import Path
import json,sys
import numpy as np
from pose_plot import NAMES
from pose_replay import digest


def row(*cols):
    print('| '+' | '.join(map(str,cols))+' |')


def head(*cols):
    row(*cols)
    row('---',*['---:']*(len(cols)-1))


def rate(v,n):
    return f'{100*v/n:.1f}%' if n else '—'


def mid(d,k):
    a=d[k+'_q']
    return f'{a[1]:.2f}' if a else '—'


def pretable(t):
    rows=t['pre_end']
    return [rows[0][0],sum(rows[0][1:]),sum(x[0] for x in rows[1:]),sum(sum(x[1:]) for x in rows[1:])]


def report(base):
    f=base/'poseCheck104.json'
    audit=json.loads(f.read_bytes())
    d=json.loads((base/'poseFeatures104.json').read_bytes())
    assert d['source']==digest(f)
    assert d['mode']=='separate_replay'
    force,oob,late=(d[k]['total'] for k in ('force','outside','timeout'))
    pops=[force,oob,late]
    t=d['transition']
    u=t['matrix']
    assert np.array_equal(np.sum(u,axis=1),[101952,339,56,53])
    assert np.array_equal(np.sum(u,axis=0),[d['success_count'],*[x['n'] for x in pops]])
    assert sum(x['n'] for x in pops)==d['total']['n']
    a,b,c,e=pretable(force)
    assert a+b+c+e==force['n']
    print('# 超力前一帧，工件对准了吗？')
    print()
    print(f"**新回放的 {force['n']} 次超力中，前一帧有 {c+e} 次横向或倾角超出对准范围，{a+b} 次两项都达标**。达标只说明两项姿态落在成功判据内，仍要看深度、速度和接触情况。")
    print()
    print(f"原五库 102,400 局成功 101,952 次，成功率 99.5625%。余下 448 次中，339 次超力，56 次越界，53 次纯超时。原记录缺少终止前的姿态。按相同初态、道号、模型、设备和种子补录时，有 {audit['totals']['different']:,} 局长度或终止标志改变。其中 {audit['totals']['different_outcome']} 局的终止标志改变，其余仅局长改变。因此下文保留原成绩，把有逐帧记录的新一轮试验单独分析。新一轮成功 {d['success_count']:,} 局，失败 {d['total']['n']} 局。")
    print()
    print('![补录试验中五个任务的失败类型及超力前对准情况](pose104.png)')
    print()
    print('第 84–88 千轮在每个任务内，将一倍额外初态份数按历史成败分歧大小分配，每局从头走。第 88–92 千轮才允许从上次安全失败前八步重开。评测从原始初态开始，推理标准差乘 0.6。下文只分析这一个检查点。')
    print()
    print('## 在原来失败的试次上复现了多少？')
    print()
    head('原记录 → 补录','成功','超力','越界','纯超时','合计')
    for label,line in zip(('成功','超力','越界','纯超时'),u,strict=True):
        row(label,*line,sum(line))
    print()
    head('原记录超力','同一步同标志','仍超力但步数或其他标志变了','变为其他失败','转为成功')
    for key,title in [('first','首步'),('later','第二步及以后'),('original_force','合计')]:
        row(title,*t[key])
    print()
    print(f"另有 {t['added']} 次补录时新增的超力。下表统一按补录帧计算。即使同一步同标志，原记录也不能证明中间轨迹完全相同。两次试验的差异来源尚未确定。")
    print()
    head('超力子集','次数','前一帧达标','达标率')
    for title,v in [('原超力且同一步同标志',d['overlap']['repeated']),('其中排除首步',d['overlap']['repeated_later']),
                    ('其余补录超力',d['overlap']['different']),('其中原来未超力',d['overlap']['added']),('补录超力合计',force)]:
        row(title,v['n'],v['pre'][0],rate(v['pre'][0],v['n']))
    print()
    rev=json.loads((base/'poseRevisit104.json').read_bytes())
    impact=json.loads((base/'poseImpact104.json').read_bytes())
    assert rev['ref']==impact['source']==digest(base/'poseFeatures104.json')
    print()
    head('步号','原超力','补录超力','原超力同一步同标志','原超力转成功')
    for stage,x in zip(('1','2–8','9–32','33 起'),rev['stages'],strict=True):
        row(stage,x['prior'],x['again'],x['movement'][0],x['movement'][3])
    print()
    print('最后两列按原超力步号分组。原记录中首步超力的 33 次，初态就能直接判定，有 12 次横向与倾角均达标。33 步起两次统计的超力数只差两次，原来的 144 次却只有一次在同一步、以相同的终止标志复现。交集明显偏向早期，不能用它代表原来的 339 次。')
    print()
    print('每批 2,560 道中，首次出现一个道终止步数或标志不一致，都在前 3 步内。整批种子和初始观测摘要一致，无法据此确认整条轨迹相同。')
    assert max(rev['first_terminal_change'])<=3
    print('## 发生在第几步？')
    print()
    head('条件','第 1 步','2–8 步','9–32 步','33–100 步','101 步起','合计')
    for title,z in zip(('接触力超限','工件越界','纯超时'),pops,strict=True):
        row(title,*z['ages'],z['n'])
    print()
    start=d['slices']['first']
    print(f"首步超力 {start['n']} 次。起始标签为已装配的有 {start['tags'][1]} 次，接近装好的有 {start['tags'][2]} 次，实际起步时横向和倾角都达标的有 {start['pre'][0]} 次。标签描述初态的生成方式。")
    print()
    print('## 超力时，偏离发生在哪一步？')
    print()
    print('横向距离须小于 2.5 毫米，绕横纵两轴的欧拉角绝对值相加须小于 0.025 弧度，约 1.43°。两者都满足记作对准。相对目标装配点的有符号高度还要小于 1 毫米才满足装配条件。第一步以前读初始位姿，其余各步取上次动作结束时的状态。')
    print()
    head('超力前 → 超力时','对准 → 对准','对准 → 偏','偏 → 对准','偏 → 偏','合计')
    for label,v in zip(NAMES,[*d['force']['by_task'],force],strict=True):
        row(label,*pretable(v),v['n'])
    print()
    print(f"有 {b} 次前一帧两项达标，终止时才偏。两帧相隔 40 毫秒，单步内是受力导致歪斜，还是先歪斜再受力，记录不能区分。{force['terminal_success']} 次同时满足装配条件并超力，按安全优先计失败。")
    print()
    head('超力前一帧','达标','仅横向超限','仅倾角超限','均超限','横向中位数（毫米）','倾角中位数（度）','力中位数（牛）')
    for label,v in zip(NAMES,[*d['force']['by_task'],force],strict=True):
        row(label,*v['pre'],mid(v,'dx'),mid(v,'tilt'),mid(v,'force'))
    print()
    print('上表的力是触发终止时的工件间接触力，位置与角度取前一帧。名义入口比装配点高 20、9、9、9、13 毫米，顺序与表格相同。')
    print()
    print(f"把初态到超力前一帧全部算入，{force['ever_in']} 次曾在入口高度或更低处对准，随后有 {force['in_lost']} 次到超力前一帧已经偏离。另有 {force['no_close']} 次此前未在该范围内对准且超力前一帧仍偏。单看槽号或终止标志看不出这一区别。")
    print()
    print('## 成功的同一起点在相近高度会不会也偏？')
    print()
    print('同一库、同一任务、同一初态的其他成功试次，取首次进入超力前一帧高度上下 1 毫米的状态。保留起始姿态，排除成功终点。每个失败试次先在可比成功道中均分，再按失败试次等权。对准比例只用高度可比的子集。')
    print()
    head('超力试次','全部','没有同槽成功','有成功但无匹配高度','可比','超力侧对准','成功侧对准')
    for label,v in zip((*NAMES,'排除第一步'),[*d['force']['by_task'],force,d['slices']['later']],strict=True):
        u=v['match']['1']
        row(label,v['n'],v['n']-u['sibling'],u['sibling']-u['n'],u['n'],
            rate(u.get('pre_ok',0),u['n']),rate(u.get('sibling_ok',0),u['n']))
    print()
    head('高度误差范围（不计第一步超力）','可比','超力侧对准','成功侧对准','横向中位数，超力 / 成功（毫米）','倾角中位数，超力 / 成功（度）')
    for mm,item in d['slices']['later']['match'].items():
        if not item['n']:
            continue
        def pair(k):
            return f"{item[k][1]:.2f} / {item['sibling_'+k][1]:.2f}"
        row('±'+mm+' 毫米',item['n'],rate(item['pre_ok'],item['n']),rate(item['sibling_ok'],item['n']),pair('dx'),pair('tilt'))
    print()
    print('首步以前的状态可能在成功道上正好匹配到共同起点。即使排除首步，两道动作、到达高度的次序、速度和接触历史也可以不同。这里不能把对准比例的差直接当作修好偏差后可以救回的局数。')
    print()
    print('## 超力之前，传感器有没有提前给出信号？')
    print()
    print('下面是看过结果后的补充分析。只看第二步及以后的超力试次，每 40 毫秒读一次传感器，第一条读数在第一次动作后。表内各阈值用来描述力随时间的变化，原有 50 牛终止线不变。')
    print()
    head('首次读数超过','直到超力这一步才超过','提前 1–4 步','提前至少 5 步','合计')
    for k,g in impact['cuts'].items():
        x=g['later']
        row(k+' 牛',x['last_action_later'],x['prior_one_four'],x['prior_five_plus'],x['n'])
    print()
    print('只比相同高度，可能把还没接触的成功道与已经受力的失败道放在一起。改为分别找到两道第一次读数超过同一阈值的时刻，各取这一步动作前的位姿。仍然排除首步超力。对同初态的每次超力，先平均所有越过该阈值的成功道，最后在可比的超力试次间取中位数。')
    print()
    head('首次超过','能配对的超力次数','横向偏差中位数（毫米），超力 / 成功','两轴倾角和中位数（度），超力 / 成功')
    for k,g in impact['cuts'].items():
        def measure(field):
            return ' / '.join(f"{v[field][1]:.2f}" for v in g['arms'])
        row(k+' 牛',g['pairs'],measure('median_dx'),measure('median_tilt'))
    print()
    print('成功试次也可能带着偏差开始接触。首次超过 5 牛时，能配对的超力试次在这一步动作前偏离更多。此比较排除了没有合适对照的超力试次，且两组高度、速度和抓持状态可以不同。单帧间的力峰值也可能未被读到。')
    print()
    print('## 越界和超时')
    print()
    print(f"越界 {oob['n']} 次，工件根节点沿环境竖直轴低于 −50 毫米的有 {oob['floor']} 次，沿 x、y 轴越界分别有 {oob['x_oob']}、{oob['y_oob']} 次。各轴可重叠。越界时工件标称抓取点与夹爪中心的距离中位数为 {mid(oob,'grip')} 毫米，{oob['gap20']} 次至少 20 毫米。")
    print()
    print(f"超时 {late['n']} 次。最后一帧只有深度未达标的有 {late['depth_only']} 次，横向或倾角仍偏的有 {late['n']-late['end'][0]} 次。末秒高度变化范围小于 1 毫米的有 {late['stable_z']} 次，其中 {late['stable_aligned']} 次在这一秒始终对准。另从抓取角度看，末秒一直相距至少 20 毫米的有 {late['last25_gap20']} 次，各项可重叠。高度范围小不能单独说明卡死。")
    print()
    print(f"作为参照，全部 {d['success_count']:,} 次成功中，有 {d['success_grasp_max20']:,} 次至少一帧两点间距达到 20 毫米。20 毫米只作描述，不能单凭这个距离判定掉件。")
    print()
    head('任务','超时','终点只差深度','末秒高度范围 <1 毫米','末秒间距始终 ≥20 毫米','终点高度中位数（毫米）')
    for lab,v in zip(NAMES,[*d['timeout']['by_task'],late],strict=True):
        row(lab,v['n'],v['depth_only'],v['stable_z'],v['last25_gap20'],mid(v,'last_z'))
    print()
    print('## 复核范围')
    print()
    print(f"按原设备、初态、种子和模型重放 40 批，共读取 {audit['totals']['steps']:,} 帧动作后、重置前的数据。这批回放没有通过与原文件完全一致的检查。逐帧重算超力、越界和装配条件，核回第一次终止。原文件没有每帧状态，无法验证浮点轨迹逐帧相同。")
    print()
    print('[判断口径](POSE_PLAN_CN.md) · [原五库](RETURN_CROSS_SCALE_CN.md) · [回放校验](poseCheck104.json) · [分任务汇总](poseFeatures104.json) · [分段核对](poseRevisit104.json) · [接触读数](poseImpact104.json) · [回放交叉核对](pose_again.py) · [姿态计算](pose_features.py)')


if __name__=='__main__':
    report(Path(sys.argv[1]))
