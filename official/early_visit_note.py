"""Training-only recurrence, with slot, step and weighted denominators."""
from pathlib import Path
import sys
import numpy as np
from dense_stage_note import heading,row,read,TASKS

ORDER=['plain','mildbag','deepbag','backplain','backmild','backdeep']

def pct(x):
    return f'{x*100:.3f}%'

def early(k):
    return sum(k[1:3])

def first_table(a,b):
    print('## 哪些初态随后仍有早期安全失败\n')
    print('以未改库、不重开的原续训为准。早期指从初态出发的前 32 次动作，安全失败按发生时刻计，超时另计。按历史 76–84 千轮的每个初态归类，冻结分类后，分别查两个后续窗口。所有 262,144 个初态在每个窗口都至少完成一次。两张卡按步号、进程号、道号定首次，最晚的首次起步分别是第 %d 和 %d 步（从零计），距离 128,000 步窗口的末尾均超过完整一局的 350 步上限。' % (b['last']['80'],b['last']['82']))
    print('\n每个初态只看第一次完整重访，可以减少频繁抽到困难初态造成的影响。所有重访按各初态实际完成局数合并计算。加份列是 M 组给这类初态增加的训练份数，后两窗的复现率仍来自原库 P。\n')
    heading(['历史','初态数','加份','84–88 首访','88–92 首访','84–88 所有重访','88–92 所有重访'])
    for k,n in enumerate(('全成功','全失败','成败都有，早败 0 次','成败都有，早败 1 次','成败都有，早败 ≥2 次','成败都有，早败 ≥1 次','未加份','已加份','合计')):
        cells=[v['groups'][-1][k] for v in a['windows'].values()]
        assert all(x['unseen']==0 and x['slots']==cells[0]['slots'] and x['extra']==cells[0]['extra'] for x in cells)
        row([n,cells[0]['slots'],cells[0]['extra'],*[f"{early(x['first'])} · {pct(early(x['first'])/x['slots'])}" for x in cells],
             *[pct(early(x['all'])/x['all'][0]) for x in cells]])
    print('\n前五行互斥，后四行补充汇总。M 在每个任务内将历史成败都有的初态按成败混合程度分配整数份数，部分低分初态仍只保留原份。')
    print('\n## 对齐历史局数和失败数后，记录失败时间是否仍有用\n')
    print('仅在历史成败都有的初态中，按任务、完成局数、总失败数完全相同分层。层内分别算从未早败和曾早败两类。只保留两类都有的层，按该层两类合计初态数加权。各列依次为「从未早败 / 曾早败」。等槽率先算每个初态在后窗完整局中的早败率，再对初态取平均。两个窗口在同一条训练曲线上，不能当独立复训。\n')
    heading(['任务','分层数','两类初态数','84–88 首访','88–92 首访','84–88 等槽率','88–92 等槽率'])
    for i,task in enumerate([*TASKS,'合计']):
        v=[w['matched'][i] for w in a['windows'].values()]
        assert v[0]['slots']==v[1]['slots']
        row([task,v[0]['strata'],' / '.join(map(str,v[0]['slots'])),
             *[' / '.join(map(pct,w[k])) for k in ('first','equal_slot') for w in v]])
    print('\n同层内，既有加份分数完全相同，失败时刻仍能分出不同风险。这里检验的是再出错的可能性。能否通过学习纠正、值不值得加份，要由实训对照判断。')

def share(z,name):
    def ratio(m):
        return pct(z[2,m]/z[:,m].sum()) if z[:,m].sum()>0 else '—'
    row([name,ratio(0),ratio(2),ratio(4),ratio(9),ratio(10),ratio(8)])

def weights(root,a,b):
    print('\n## 73 个历史全败初态在实训中有多大影响\n')
    print('以下各列都给这 73 个初态在相应总量中的占比。P、M、D 对应原库、加一倍、加七倍。R 代表允许从安全失败前八步重开。前六行包括重开局，后三行只保留从原始初态走的局。重开局仍按原始初态归属，早败时刻要加回恢复时已有的局龄。仿真步数含段末还没走完的部分。失败权重分别按原重要性比、训练记录中的归一权重求和。\n')
    heading(['84–88 组别','仿真步数','失败数','早败数','早败原权重','早败归一权重','所有失败归一权重'])
    x={tag:np.array(b['arms'][tag]) for tag in ORDER}
    for tag,v in x.items():
        z=v.sum((0,1))
        assert z.shape==(3,11) and z[:,0].sum()==1048576000
        f=read(root/('exposure97'+('back' if tag.startswith('back') else 'base')+'4000.json'))['arms'][tag]
        assert b['pins'][tag]==f['source']['sha']
        for d,u in ((f,z.sum(0)),(f['history']['failure_only'],z[2])):
            assert [d['steps'],d['completed'],d['total'],d['safety']]==u[:4].tolist()
            assert np.isclose(d['raw']['mass'],u[7]) and np.isclose(d['loss']['mass'],u[8])
        if tag=='plain':
            w=a['windows']['80']['groups'][-1]
            assert z[2,4]==early(w[1]['all']) and z[:,4].sum()==early(w[-1]['all'])
            assert z[:,1].sum()==w[-1]['all'][0]
    for name,t in zip(['P','M','D','PR','MR','DR'],ORDER,strict=True):
        share(x[t].sum((0,1)),name)
    for name,t in zip(['PR','MR','DR'],ORDER[3:],strict=True):
        share(x[t][0].sum(0),name+' 仅从头')
    print('\n大齿轮占这 73 个初态中的 54 个。它们在原库两个窗口分别完成 86,563、89,171 局，成功 0、19 局。它们虽然极难，也不能由前一个窗口断定必败。计数、步数、权重均不能直接代替梯度方差。')
    for s,n,h in (('80',86563,0),('82',89171,19)):
        g=a['windows'][s]['groups'][0][1]
        assert g['slots']==54 and g['all'][0]==n and n-sum(g['all'][1:])==h

def report(root):
    b=read(root/'earlyWeight97.json')
    a=read(root/'earlyVisit97.json',b['source'])
    assert a['groups']==['never','always','none_early','one_early','many_early','any_early_mixed','no_extra','has_extra','all']
    assert list(a['windows'])==['80','82']
    assert b['fields']==['steps','complete','failed','safety','early','local32','early8','raw_failure','loss_failure','raw_early','loss_early']
    print('# 历史早期安全失败能否在同一训练初态上重现\n')
    print('**历史总失败数相同的初态，曾在前 32 步发生安全失败的一组，后续两个窗口首访早败率都更高。** 另有 73 个历史全败初态，在原库续训第一个窗口占早败次数 29.49%、早败归一权重 3.60%、仿真步数 0.095%。不能从次数直接推算删掉它们能省多少训练。这里仅分析训练数据，未读测试初态。\n')
    first_table(a,b)
    weights(root,a,b)
    print('\n[历史和首访](early_visit.py) · [逐槽汇总](earlyVisit97.json) · [步数与权重](early_weight.py) · [六组原数](earlyWeight97.json) · [原加份规则](DENSE_BANK_CN.md)')

if __name__=='__main__':
    report(Path(sys.argv[1]))
