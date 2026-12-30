"""Render from validated public aggregates only."""
from pathlib import Path
import json,sys

TASK=('大齿轮','16 毫米销','12 毫米销','8 毫米杆','RJ45')
CONTROL=('随机','已装配','接近装好','拾取','已抓近孔','已抓取','接近抓取')
KIND=('装配件超力','工件越界','关节速度超限','纯超时')


def table(head,rows):
    print('| '+' | '.join(head)+' |')
    print('| '+' | '.join(['---']*len(head))+' |')
    for r in rows:
        assert len(head)==len(r)
        print('| '+' | '.join(map(str,r))+' |')
    print()


def range_(a):
    return str(a[0]) if a[0]==a[1] else '%d–%d'%tuple(a)


def main(here):
    d=json.loads((here/'caseOriginal119.json').read_bytes())
    h=json.loads((here/'caseHistory119.json').read_bytes())
    x=d['scaled']
    y=d['native']
    rows=h['rows']
    ncheck=len(h['inputs'])
    assert ncheck==67 and len(h['records'])==335 and h['prior']==d['records']
    assert len(set(h['records']+h['prior']))==405
    def lost(r):
        return not r['history']['outcomes'][0]
    def allfirst(r):
        return r['current']['first_contact']+r['history']['first_contact']==81*r['attempts']
    no=sum(r['attempts'] for r in rows if lost(r))
    notsolved=sum(int(lost(r)) for r in rows)
    assert (no,notsolved)==(37,11) and sum(r['attempts'] for r in rows if allfirst(r))==9
    assert x['total']['n']==396 and y['total']['n']==785 and x['ready']==2047
    assert x['first']['n']==35 and x['goal']['n']==x['already_first']==2 and not x['all_initial_out']
    assert x['goal']['first_force']==2 and x['goal']['slots']==1 and x['total']['end_goal']==10
    assert x['by_kind'][0]['end_goal']==10 and x['any_overlap']==0
    print('# 十万轮剩余失败核查（一）哪些初态反复失败')
    print()
    print('动态重开组在六成推理噪声下完成 102,400 次试验，成功 102,004 次，成功率 99.6133%。396 次失败涉及 314 个初态。把同一初态的其他记录都找出来，有 359 次失败对应的初态曾经成功过，37 次仍找不到成功记录。最值得查的是两处大齿轮，729 次记录都在第一步超力。')
    print()
    print('这 37 次是优先排查名单。即使假设全部修好，其他试次不变，仍有 359 次失败，成功率为 99.6494%，距离 99.9% 还需少失败 257 次。这是假设计算，原始成绩全部保留。')
    print()
    print('## 用同一初态的其他尝试核对')
    print()
    print('先在十万轮七组策略的两档噪声里查同库同槽，按表中的顺序归类，每次失败只记一次。相同策略和噪声下通过，说明至少有一次可以完成。换动作仍可能遇到复位或接触问题。')
    print()
    keys=['n','other_try_same_A','other_model_same_noise_only','opposite_noise_only','no_success']
    table(['结局','失败次数','同组另次成功','同档他组才成功','只原噪声有成功','均未成功'],
          [[name]+[g[k] for k in keys] for name,g in zip((*KIND,'合计'),x['by_kind']+[x['total']],strict=True)])
    print('再向前查 67 组记录，包含 84 千轮两档、85–99 千轮四条续训线原噪声、92 千轮五组六成噪声。13 个初态中有两处 8 毫米杆找到成功记录，共覆盖 8 次失败，其余 11 处未找到。各组共享初态和部分随机条件，记录次数不能作为相互独立的证据。')
    print()
    print('## 十三处逐例核查')
    print()
    print('编号依次按库和槽排序。终止步和结局覆盖每个初态的全部 81 组记录，首列次数仅计十万轮动态组六成噪声。越界发生在首个动作之后，102,400 次起点均在规定范围内。')
    print()
    def one(r):
        e=r['current']
        q=r['history']
        totals=[a+b for a,b in zip(e['outcomes'],q['outcomes'],strict=True)]
        assert sum(totals)==r['attempts']*81
        bounds=[min(e['span'][0],q['span'][0]),max(e['span'][1],q['span'][1])]
        result='、'.join(k+str(v) for k,v in zip(['成功','超力','越界','超速','超时'],totals,strict=True) if v)
        return ['%02d'%r['id'],TASK[r['task']],CONTROL[r['tag']],r['attempts'],range_(bounds),result]
    table(['编号','任务','起点标签','本组失败','终止步','全部记录'],map(one,rows))
    print('02 和 06 起点横向偏差、倾角几乎为零，高度差约 2.6 和 1.6 毫米，均超过 1 毫米成功阈值。03 的十万轮记录 84 次都在第 8 步超力，但早期有 10 次成功。07 主要超时，早期也曾成功。12 的终止步跨度大，需要核对抓取与移动过程。其余多在很早的几步越界，应查初始支撑和运动轨迹。')
    print()
    print('## 区分起点、终点和动作噪声')
    print()
    table(['任务','失败','超力','越界','超速','纯超时','其中首步超力'],
          [[t,r['n'],*r['by_type'],r['first_force']] for t,r in zip(TASK,x['by_task'],strict=True)])
    print('2,047 次试验在出动作前已经满足几何成功条件。其中 2 次在第一步超力，来自同一个 8 毫米杆初态。另按终点看，10 次超力同时达到几何目标。现行规则在首个控制步后才判成功，且安全失败优先。这两种统计可能有交集。超速是关节速度越过执行器软限值，与求解器报错分开记。')
    print()
    both=sum(d['matched'][t][i][j] for t in range(5) for i in range(1,5) for j in range(1,5))
    assert both==132
    print(f'同一组原噪声有 785 次失败。换成六成噪声，原失败中有 {785-both} 次转成成功，也有 {396-both} 次原成功转为失败，{both} 次两档都失败。按同一试次位置配对只能描述结局变化，不能认定其中哪一档控制更接近真实硬件。')
    print()
    print('依据是 405 份原始评测记录。核验模型、记录摘要、槽序、任务、初始观测摘要、位姿和终止标志。补录只为查原因，另行标明与原记录是否对得上。所有评测初态与训练分析分离。')


if __name__=='__main__':
    main(Path(sys.argv[1]))
