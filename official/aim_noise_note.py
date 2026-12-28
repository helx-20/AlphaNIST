"""Matched-scale inference with paired endpoints, distinct from training attribution."""
from pathlib import Path
import sys,json
import numpy as np
from aim_noise_stats import NAMES,FOUR,TWO,AGES,ORDER,decode
from state_risk import digest

TITLES=('原噪声的回调组减常规组','固定常规组噪声，比较网络','固定回调组噪声，比较网络',
        '网络差随噪声变化','两种顺序平均的网络项','两种顺序平均的噪声项',
        '回调组网络，换用回调组噪声','常规组网络，换用回调组噪声',
        '建议目标减只回拉','建议目标减只分裂','只回拉减只分裂','只分裂减常规组',
        '建议目标下分裂的额外变化','无反馈下分裂的变化','加回拉后分裂收益的变化',
        '加建议后分裂收益的变化','只回拉时分裂的变化','不分裂时建议减只回拉','不分裂时建议减常规组',
        '原噪声下建议目标组分裂的变化','原噪声的分裂差减同噪声的分裂差')
LABEL=dict(zip(NAMES,TITLES,strict=True))


def verdict(v):
    return {'positive':'确认提高','negative':'确认降低','unresolved':'尚未分出方向'}[v['direction']]


def rate(y):
    return f"{100.*y/102400:.3f}%"


def metric(d):
    a,b=d['joint']
    return f"{d['pp']:+.4f} [{a:+.4f}, {b:+.4f}]"


def render(root):
    path=root/'aimNoiseFull93.json'
    data=json.loads(path.read_bytes())
    for n,h in data['files'].items():
        assert digest(root/n)==h
    st=data['analysis']
    assert [tuple(r) for r in data['cell_order']]==list(ORDER)
    assert st['order']==data['cell_order'] and st['stats']['family']==21
    assert st['seed']==93261228 and st['reps']==5000
    scores=st['stats']['items']
    assert set(scores)==set(NAMES)
    c=np.array(st['counts'])
    assert c.shape==(3,5,40)
    successes={k:int(n) for k,n in zip(ORDER,c[0].sum(0),strict=True)}
    def sigma(name,a):
        j=ORDER.index((name,a))
        v=np.asarray(data['native_scales'][data['order'][j]])
        assert v.shape==(8,)
        return float(v[:7].mean())
    print('# 回调训练后，网络变化与动作噪声各贡献了多少')
    print()
    print('**'+('固定两组各自的噪声比较，回调组网络都领先。' if st['network_win'] else '尚未同时证实回调组网络在两种噪声下都领先。')+'**')
    print('全维建议回调组 J 减常规不分裂组 P，四个检查点平均差为 '+metric(scores['native'])+' 个百分点。固定 P 的噪声，网络差为 '+metric(scores['network_P'])+'。固定 J 的噪声，网络差为 '+metric(scores['network_J'])+'。')
    print()
    print('两种替换顺序平均，网络项为 '+metric(scores['network'])+'，噪声项为 '+metric(scores['noise'])+' 个百分点。网络项包含观测归一化。噪声和网络可以相互影响，这个平均值只是一种对称分法。')
    print()
    print('前两个检查点都用 P 的噪声时，保留建议目标、单独打开分裂的变化为 '+metric(scores['J_J0'])+' 个百分点，'+verdict(scores['J_J0'])+'。')
    print()
    print('![回调后的总差、网络项和噪声项](aimNoise93.png)')
    print()
    print('## 保留原网络，互换同轮八维噪声')
    print()
    print('P 与 J 取各自策略的均值和归一化。括号前为网络，括号内为标准差来源。最后两列列出前七维即七关节的平均标准差，评测实际替换全部八维。')
    print()
    print('| 千轮 | P(P) | J(P) | P(J) | J(J) | P 标准差 | J 标准差 |')
    print('|---:|---:|---:|---:|---:|---:|---:|')
    for a in AGES:
        y=' | '.join(rate(successes[k,a]) for k in ('pp','jp','pj','jj'))
        print(f"| {a} | {y} | {sigma('pp',a):.5f} | {sigma('jj',a):.5f} |")
    print()
    print('## 四点与两点比较')
    print()
    print('差值及 95% 同时区间均为百分点。每个点有 102,400 局，逐点列以成功局数差表示，顺序平均可为半局。原噪声是每组实际学出的噪声。')
    for group,ages in ((FOUR,AGES),(TWO,AGES[:2])):
        print()
        print('### '+('四个检查点' if group==FOUR else '两个早期检查点'))
        print()
        print('除互换和原噪声对照外，统一用同轮 P 的八维噪声。')
        print()
        print('| 差值 | '+' | '.join(f'{a} 千轮' for a in ages)+' | 均差及区间 |')
        print('|---|'+'---:|'*(len(ages)+1))
        for name in group:
            vals=np.asarray(st['detail'][0][name]).sum(0)
            assert abs(vals.mean()/1024.-scores[name]['pp'])<1.e-11
            print('| '+LABEL[name]+' | '+' | '.join(f'{x:+.1f}' for x in vals)+' | '+metric(scores[name])+' |')
    print()
    print('## 成功与失败类型')
    print()
    print('下表是四个点每点平均局数差，按库、任务汇总。正值表示该类局数增加。')
    print()
    print('| 变化 | 成功 | 安全失败 | 纯超时 |')
    print('|---|---:|---:|---:|')
    for key in ('native','network_P','network_J','network','noise','J_I','J_E'):
        x=[np.asarray(v[key]).sum(0).mean() for v in st['detail']]
        assert abs(sum(x))<1.e-8
        print('| '+LABEL[key]+' | '+' | '.join(f'{v:+.2f}' for v in x)+' |')
    print()
    print('## 两次净增相同，也可能是不同的局')
    print()
    print('在同一初态、同一道上比较。挽回指原先失败、替换后成功，丢失指原先成功、替换后失败。两者之差才是净增。前两列都只换噪声，后两列都只换网络和观测归一化。每格依次列挽回、丢失和净增。')
    print()
    print('| 千轮 | 常规网络换噪声 | 回调网络换噪声 | 常规噪声换网络 | 回调噪声换网络 |')
    print('|---|---:|---:|---:|---:|')
    tab=decode(st['cross'],c)
    for key,row in tab.items():
        np.testing.assert_array_equal(row['net'].T,np.asarray(st['detail'][0][key]))
    for i,a in enumerate(AGES):
        def cell(key):
            u,v,z=(tab[key][k][i].sum() for k in ('saved','lost','net'))
            return f'{u:,} / {v:,} / {z:+,}'
        print('| '+str(a)+' | '+' | '.join(cell(k) for k in ('noise_P','noise_J','network_P','network_J'))+' |')
    print()
    print('下面列出固定两种噪声时更换网络的净增。每格依次为常规噪声、回调噪声，同一行中不同任务的变化可能互相抵消。')
    print()
    print('| 千轮 | 大齿轮 | 16 毫米方销 | 12 毫米方销 | 8 毫米圆杆 | RJ45 |')
    print('|---|---:|---:|---:|---:|---:|')
    for i,a in enumerate(AGES):
        u,v=(tab[k]['net'][i] for k in ('network_P','network_J'))
        print('| '+str(a)+' | '+' | '.join(f'{xx:+,} / {yy:+,}' for xx,yy in zip(u,v,strict=True))+' |')
    print()
    print('## 核对范围')
    print()
    print(f"共核对 40 个策略与噪声组合的 200 份五库逐局记录。各组沿用同一批 37,530 个初态槽和逐库卡号。按 25 层、初态槽配对重抽 5,000 次，21 项共同的临界倍数为 {st['stats']['critical']:.5f}。")
    print()
    print('本项只在推理时改标准差，训练期间探索变化对网络的影响仍在。主试验继续使用原噪声。区间只覆盖固定模型上的测试初态抽样，未覆盖训练种子、开发测试集复用和后续选择。')
    print()
    print('[比较方案](AIM_NOISE_CN.md) · [逐组证据与统计](aimNoiseFull93.json) · [全维与方向反馈](AIM_RESULT_CN.md) · [关闭分裂的对照](AIM_SOLO_RESULT_CN.md)')


if __name__=='__main__':
    render(Path(sys.argv[1]))
