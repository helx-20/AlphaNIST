"""Readable endpoint decomposition. All counts come from the checked trial family."""
from pathlib import Path
import json,sys,hashlib
import numpy as np
from pick_late_noise_stats import decomposed,AGES,PARTS,SEED,ORDER
LABELS=('成功率总差','网络及观测归一化','八维噪声','两种替换顺序之差')
WORDS={'positive':'上升','negative':'下降','unresolved':'尚未分出','undefined':'无法估计区间'}


def row(*s):
    print('| '+' | '.join(map(str,s))+' |')


def header(*s):
    row(*s)
    row(*['---']*len(s))


def ci(v):
    a=v['joint']
    suffix=' [{:+.4f}, {:+.4f}]'.format(*a) if a else ' [不可估]'
    return f"{v['pp']:+.4f}"+suffix


def render(q):
    v=q['items']
    assert q['seed']==SEED and q['draws']==5000 and q['family']==len(v)==12
    counts=np.asarray(q['counts'])
    assert counts.shape==(3,5,len(ORDER)) and np.all(counts.sum(0)==20480)
    table,ways=decomposed(counts.astype(float))
    for k,r in v.items():
        np.testing.assert_allclose(table[k],r['tasks_by_outcome'])
        np.testing.assert_allclose(table[k].sum(1),r['total_by_outcome'])
        np.testing.assert_allclose(table[k][0].sum()/1024,r['pp'],atol=1.e-10)
    for k,d in ways.items():
        r=q['direct'][k]
        assert r['won']-r['lost']==int(d[0].sum())
    print('# 按优势选片段的收益，网络和噪声各变化多少')
    print()
    print('两组均采四倍训练片段，用四分之一更新。W 按优势离差选并校正入选概率，R 随机选。'
          '比较 8.5、8.6 万轮与 9.1、9.2 万轮两个窗口。两个窗口都用两点平均，成功率差按 W 减 R 计算。')
    print()
    print(f"成功率差从 {v['total_early']['pp']:+.4f} 变到 {v['total_late']['pp']:+.4f} 个百分点。"
          f"网络项变化 {ci(v['network_change'])}，{WORDS[v['network_change']['direction']]}。"
          f"噪声项变化 {ci(v['noise_change'])}，{WORDS[v['noise_change']['direction']]}。"
          '单位均为百分点，方括号为 95% 同时区间。')
    print()
    print('## 将变化拆成两部分')
    print()
    print('只在评测副本中互换八维标准差，网络带着自己的观测归一化。先换网络、先换噪声两条路径各占一半。'
          '前两项贡献相加等于总差。最后一行衡量换网络时使用 W 噪声和 R 噪声的差别，单独列示。')
    print()
    header('分项，百分点','前期','后期','后期减前期')
    for k,n in zip(PARTS,LABELS,strict=True):
        row(n,*(ci(v[k+'_'+a]) for a in ('early','late','change')))
    print()
    print('## 每轮实际成功局数')
    print()
    print('每格 102,400 次。第一字母指网络，第二字母指噪声。WW、RR 是两组原始模型。')
    print()
    header('千轮','WW','WR','RW','RR','同 R 噪声换网络','同 W 噪声换网络')
    for age,n in zip(AGES,counts[0].sum(0).reshape(4,4),strict=True):
        row(age,*(f'{i:,}' for i in n),f'{n[1]-n[3]:+d}',f'{n[0]-n[2]:+d}')
    print()
    print('## 每次评测平均相差的局数')
    print()
    print('前五列为各任务多成功多少局，后两列为多失败多少局。每行七列合计为零。小数来自两种顺序与两点取平均。')
    print()
    header('窗口与分项','大齿轮','16 毫米销','12 毫米销','圆杆','RJ45','安全失败','纯超时')
    for a,m in [('early','前期'),('late','后期'),('change','变化')]:
        for k,n in zip(PARTS[:3],LABELS[:3],strict=True):
            d=table[k+'_'+a]
            assert d.sum()==0
            row(m+' '+n,*(f'{z:+.2f}' for z in [*d[0],*d[1:].sum(1)]))
    print()
    print('## 核对与解释范围')
    print()
    print('沿用[比较方案](PICK_LATE_NOISE_CN.md)。早期复核[原互换实验](PICK_NOISE_RESULT_CN.md)，末期重读两个原生模型和同轮两份评测副本。'
          '每份副本在 9,600 份固定输入上的动作均值不变，八维标准差均与指定来源逐位一致。只衡量评测时的替换，训练过程中探索对网络的影响仍在网络项里。')
    print()
    m='不可估' if q['critical'] is None else f"{q['critical']:.6f}"
    print(f"按库和任务分 25 层，37,530 个初态在层内整组重抽 5,000 次，种子 118912。同一初态所有重复试次和所有组、轮次保留配对。"
          f"各层按抽中试次数计算比例再等权平均。12 项同时临界值为 {m}。区间反映评测初态抽样误差，未涵盖重新训练的不确定性。")
    print()
    print('[逐项数据](pickLateNoiseCheck118all.json) · [配对计算](pick_late_noise_stats.py) · [原件核对](pick_late_noise_report.py)')


def main(root):
    z=json.loads((root/'pickLateNoiseCheck118all.json').read_bytes())
    assert z['trials']==102400 and z['slots']==37530 and z['stages']==['t91','t92']
    assert len(z['first'])==len(z['order'])==8
    for f,h in z['files'].items():
        assert Path(f).name==f and hashlib.sha256((root/f).read_bytes()).hexdigest()==h
    render(z['analysis'])


if __name__=='__main__':
    main(Path(sys.argv[1]))
