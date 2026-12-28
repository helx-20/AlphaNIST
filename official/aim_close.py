"""Render only observed checkpoints after training on modified advantages stopped."""
from pathlib import Path
import json
import sys


def table(header,rows):
    print('| '+' | '.join(header)+' |')
    print('|---|'+'---:|'*(len(header)-1))
    for row in rows:
        assert len(row)==len(header)
        print('| '+' | '.join(map(str,row))+' |')
    print()


def render(v):
    ages=range(73,81)
    codes='PEGIJKLS'
    pts=v['points']
    t={}
    for a in ages:
        p=pts[str(a)]
        cells=[k for k in codes if a in v['span'][k]]
        assert len(p['order'])==len(cells) and p['trials']==102400
        names=dict(zip(cells,p['order'],strict=True))
        c={k:p['totals'][n]['success'] for k,n in names.items()}
        for k,n in names.items():
            x=p['totals'][n]
            assert c[k]==sum(x['by_task'])==102400-sum(x['safety'])-sum(x['timeout'])
        for lr,d in p['differences'].items():
            x,y=lr
            assert c[x]-c[y]==d['recovered']-d['lost']==d['success_safety_timeout'][0]
            assert sum(d['success_safety_timeout'])==0
        t[a]=c
    assert sum(map(len,t.values()))==51
    def avg(k):
        return sum(t[a][k] for a in ages)/8192
    print('# 动作反馈实验停训后汇总')
    print()
    print(f'第 73,000–80,000 轮八个检查点，常规不分裂组 P 的平均成功率为 **{avg("P"):.3f}%**，全维目标反馈 J 为 **{avg("J"):.3f}%**，方向目标反馈 L 为 **{avg("L"):.3f}%**。相对 P 分别为 {avg("J")-avg("P"):+.3f} 和 {avg("L")-avg("P"):+.3f} 个百分点。J、L 同时采用分裂和额外的优势项，这些差值不能归因于只变训练数据。')
    print()
    print('按只改数据的要求，停止了仍在进行的四条反馈训练。I、K 的最后训练记录分别为第 77,832、77,884 轮。关闭分裂的 J₀、I₀ 分别到 73,623、72,128 轮。只保留已经产出的整千轮模型，缺测不补齐。[原登记](AIM_TRAIN_CN.md)的 132 项比较及八点判据无法完成。下表只描述这批模型，没有把短窗口当作原计划的检验。')
    print()
    print('## 每组成功局数')
    print()
    print('各格为五库 102,400 局、原训练所得的推理噪声。P 采用常规重采样。按动作敏感度选源分裂的 E 不加反馈，G 加线性项。全维回拉 I、J 及方向回拉 K、L 分别以起点或建议位置为目标。J₀ 采用与 J 相同的额外反馈，关闭分裂。')
    print()
    table(['千轮',*codes[:-1],'J₀'],[[a,*[f"{t[a][k]:,}" if k in t[a] else '—' for k in codes]] for a in ages])
    print('## 逐局配对')
    print()
    print('每一行在共同的轮次上统计。挽回、丢失及三类差值均为每个检查点的平均局数。安全失败和纯超时为左组减右组，负数表示这类失败减少。')
    print()
    comp=[]
    for x,y in ('JP','LP','JE','LE','JI','LK','SP','JS'):
        shared=[a for a in ages if x in t[a] and y in t[a]]
        d=[pts[str(a)]['differences'][x+y] for a in shared]
        def perkey(seq):
            return sum(seq)/len(d)
        mean=[perkey(w[k] for w in d) for k in ('recovered','lost')]
        mean+=[perkey(w['success_safety_timeout'][j] for w in d) for j in range(3)]
        title=(x+'−'+y).replace('S','J₀')
        label=f'{shared[0]}–{shared[-1]}' if len(shared)>1 else str(shared[0])
        comp.append([title,label,*(f'{u:.1f}' for u in mean[:2]),*(f'{u:+.1f}' for u in mean[2:]),f'{mean[2]/1024:+.3f}'])
    table(['比较','千轮','挽回','丢失','成功','安全失败','纯超时','成功差（百分点）'],comp)
    print('## 把模型变化与动作噪声变化分开')
    print()
    print('按[噪声互换方案](AIM_NOISE_CN.md)，在同轮 P 和 J 之间交换八维动作标准差。均值策略与归一化一起换。两种替换顺序各得到一对贡献，再按两种顺序平均，逐行加回总成功差。交互项为换 J 噪声后的模型差减用 P 噪声的模型差。单位为局。')
    print()
    parts=v['parts']
    def partsrow(a):
        r=parts[str(a)]
        assert r['total']==t[a]['J']-t[a]['P']==r['average_model']+r['average_scale']
        assert r['model_at_J']-r['model_at_P']==r['scale_at_J']-r['scale_at_P']==r['interaction']
        return [a,*(f'{r[k]:+.1f}' for k in ('total','model_at_P','model_at_J','average_model','average_scale','interaction'))]
    table(['千轮','总差','P 噪声下模型差','J 噪声下模型差','模型平均贡献','噪声平均贡献','交互'],[partsrow(a) for a in (74,76,78,80)])
    model,noise=[sum(r[k] for r in parts.values())/4 for k in ('average_model','average_scale')]
    print(f'四个同轮检查点平均，模型贡献 {model:+.1f} 局，噪声贡献 {noise:+.1f} 局。这里只能拆分已训练出的模型在这套评测上的表现。训练中两者共同变化，不能据此推断改动某一项会得到相同的训练结果。')
    print()
    print('[逐局复核与计数程序](aim_partial.py) · [分任务转移、摘要和互换记录](aimPartial93.json) · [后续只改数据的比较](DENSE_BANK_CN.md)')


if __name__=='__main__':
    render(json.loads((Path(sys.argv[1])/'aimPartial93.json').read_bytes()))
