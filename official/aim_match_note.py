"""Check archived summary moments before reporting paired differences on matched inputs."""
from pathlib import Path
from math import sqrt
import json,sys
from aim_match import DOMAINS,PAIRS,check,digest
from aim_panel import label,ARMS,LOCK,AGES
from aim_motion import INPUT,BASE


LABEL={'all8':'八维原始均值','axis8':'只看建议轴','executed7':'七关节限幅后期望'}
TASK=('大齿轮','16 毫米方销','12 毫米方销','8 毫米圆杆','RJ45')


def read(root,a):
    d=json.loads((root/f'aimMotion{a}.json').read_bytes())
    original=json.loads((root/f'aimPoint{a}.json').read_bytes())
    assert original['seal']==d['seal']==LOCK and original['ages']==[a]
    assert d['inputs']==INPUT and d['initial']==BASE and d['age']==a and d['samples']==9600
    assert d['code']==digest(root/'aim_motion.py') and d['response']['code']==digest(root/'aim_match.py')
    assert list(d['rows'])==list(ARMS)
    for m,row in d['rows'].items():
        assert row['label']==label(m,a) and row['sha']==original['totals'][row['label']]['sha']
    return check(d['response']['pairs'],d['rows'])


def line(*cols):
    print('| '+' | '.join(map(str,cols))+' |')


def header(*cols):
    line(*cols)
    line('---',*(['---:']*(len(cols)-1)))


def render(rows):
    assert tuple(rows)==AGES
    p=print
    p('# 目标本身和两次训练的差，是否指向同一个动作？')
    p()
    p('把同样的 9,600 个历史输入交给各组策略与 72 千轮起点策略，每个任务 1,920 个。评估的是同输入下的动作，不用五库结局，也不代表各策略自己走到这些状态的概率。')
    p()
    p('J−I 比较全维反馈的正目标与零目标，L−K 比较只反馈建议方向的正目标与零目标。G−E 作参照，G 使用每步重算的建议，未受起点目标约束。三对都按动作敏感度选源。')
    p()
    p('## 怎样读表')
    p()
    p('用每维起点标准差作单位。记正目标组、对照组相对起点的均值变化为 a、b，起点建议为 u。三种距离都是先逐输入算向量长度平方，再取所有输入的均值并开方。')
    p()
    p('- **起点到目标**是建议长度的均方根，表示相同输入下维持起点均值的误差。正组到目标比它小，才表示逐输入的目标误差总体下降。')
    p('- **正组到目标**用 a−u，直接回答正组到了哪里。**对照到目标**用 b−u，两列都对同一个正目标计算。')
    p('- **组差到建议**用 (a−b)−u。两组若都多移动了同一段，这一列可能为零，正组仍离目标很远。')
    p('- **沿建议倍率**为 Σ⟨a−b,u⟩ / Σ‖u‖²。它是带符号的共同倍率，等于两个单组倍率之差。倍率等于 1 也可能有很大的正交位移。')
    p()
    p('建议轴一表对每个输入分别投影，零向量投影记零。限幅后只算七关节，先用各策略自身标准差计算高斯动作在标准 0.9 限幅后的期望。此处建议也用同样的限幅，把起点均值加建议前后的期望相减，噪声保持起点值。')
    for dom in DOMAINS:
        p()
        p('## '+LABEL[dom])
        p()
        header('千轮','组差','起点到目标','沿建议倍率','正组到目标','对照到目标','组差到建议','同向占比')
        for a,table in rows.items():
            for pair in PAIRS:
                m=table[pair][0][dom]
                line(f'[{a}](aimMotion{a}.json)',pair[0]+'−'+pair[1],f"{sqrt(m['target2']):.4f}",
                     f"{m['coefficient']:+.3f}",*(f'{sqrt(m[k]):.4f}' for k in
                         ('actual_error2','control_error2','delta_error2')),f"{m['same']/m['n']:.2%}")
    p()
    p('同向只计组差与建议内积严格为正的输入，分母包含建议恰好为零的输入。')
    p()
    p('## 第 80 千轮，按任务核对')
    p()
    p('全维反馈和 G−E 采用八维原始均值，方向反馈采用逐输入投影。末两列对三组都按七关节限幅后期望计算。')
    p()
    header('任务','组差','起点到目标','沿建议倍率','正组到目标','对照到目标','组差到建议','限幅后倍率','限幅后组差到建议')
    for j,task in enumerate(TASK,1):
        for pair in PAIRS:
            m=rows[80][pair][j]['axis8' if pair=='LK' else 'all8']
            c=rows[80][pair][j]['executed7']
            line(task,pair[0]+'−'+pair[1],f"{sqrt(m['target2']):.4f}",f"{m['coefficient']:+.3f}",
                 *(f'{sqrt(m[k]):.4f}' for k in ('actual_error2','control_error2','delta_error2')),
                 f"{c['coefficient']:+.3f}",f"{sqrt(c['delta_error2']):.4f}")
    p()
    p('这是[反馈训练](AIM_TRAIN_CN.md)的描述性核对。相同的起点或种子不保证后续状态和动作完全相同。不能从两次训练的差推断单个状态的因果效应，也不能据此改动[五库判断](AIM_RESULT_CN.md)。')
    p()
    p('[同输入比较](aim_match.py) · [合成测试](test_aim_match.py) · [报告复算](aim_match_note.py) · [直接执行建议](AIM_TARGET_RESULT_CN.md)')


if __name__=='__main__':
    root=Path(sys.argv[1])
    render({a:read(root,a) for a in AGES})
