"""Human-readable early validation summary. All differences in percentage points."""
from pathlib import Path
import json
import sys
from onset_bundle import PIN,digest
from onset_stats import METHODS,MODES,BETAS,STEPS,AGES,PAIRS

N=40960
METHOD=('二范数','再选初态','再加分裂')
MODENAME={'new':'单模型','high':'固定接管'}
LABEL=('关熵','小熵','原熵')
PAIRTITLES=('关熵与起点','小熵与起点','原熵与起点','关熵减原熵','小熵减原熵','关熵减小熵')


def key(m,c,t,p):
    return f'{m}_{c}_{t}_{p}'


def row(*a):
    print('| '+' | '.join(map(str,a))+' |')


def head(*a):
    row(*a)
    row(*['---']*len(a))


def read(root):
    doc=json.loads((root/'onset144.json').read_bytes())
    assert doc['trace']==digest(root/'betaPath144_114.json') and doc['implementation']==PIN
    assert doc['episodes']==N and len(doc['files'])==182 and len(doc['stats'])==91
    assert len(doc['unique'])==10 and doc['banks']==[2458200,2458300]
    assert doc['reps']==5000 and doc['seed']==1444201 and doc['threshold']==.24924233555793762
    x=doc['paired']['items']
    assert len(x)==doc['paired']['family']==216
    s=doc['stats']
    old=s['base']['counts'][0]
    for name,q in s.items():
        assert len(q['counts'])==3 and sum(q['counts'])==N
        assert q['counts'][0]==sum(q['task_success'])==sum(q['bank_success'])==old+q['saved']-q['lost']
        for i,k in enumerate(('o0','o1')):
            h=doc['files'][('base_old' if name=='base' else name)+'_'+k]
            assert len(h)==6 and all(len(a)==64 for a in h[:3])
            assert 0<=h[3]<=N//2 and 0<=h[4]<=h[5]
    for m,arms in METHODS.items():
        for c in MODES:
            for t in STEPS:
                y={b:s[v+str(113000+t)+'_'+c]['counts'][0] for v,b in zip(arms,BETAS,strict=True)}
                y['base']=old
                for p in PAIRS:
                    l,r=p.split('_')
                    assert abs(x[key(m,c,t,p)]['pp']-100*(y[l]-y[r])/N)<1e-10
            for p in PAIRS:
                change=x[key(m,c,1000,p)]['pp']-x[key(m,c,200,p)]['pp']
                assert abs(change-x[key(m,c,'change',p)]['pp'])<1e-10
    return doc


def cell(item):
    if item['joint'] is None:
        return f"{item['pp']:+.3f}（区间不可估）"
    l,r=item['joint']
    return f"{item['pp']:+.3f} [{l:+.3f}, {r:+.3f}]"


def report(d):
    s=d['stats']
    old=s['base']['counts'][0]
    items=d['paired']['items']
    print('# 关熵后前 1,000 轮的变化')
    print()
    print(f'113,000 轮起点在两个验证库成功 {old:,} / 40,960 局，成功率 {100*old/N:.4f}%。训练和测试都乘 0.4 倍噪声。下面每 200 轮看一次，三档分别是关熵、小熵 0.0024 和原熵 0.006。')
    def tally(c,t,p):
        stats=[items[key(m,c,t,p)]['direction'] for m in METHODS]
        return stats.count('negative'),stats.count('positive')
    for c in MODES:
        a,b=tally(c,1000,'off_base')
        e,f=tally(c,1000,'off_full')
        print()
        print(f'{MODENAME[c]}到第 1,000 轮，三种数据方法中，关熵相对起点有 {a} 种明确下降、{b} 种明确上升。与保留原熵相比，有 {e} 种明确更低、{f} 种明确更高。其余未分出。这里用全部 216 项的同时区间判断。')
    print()
    print('## 两种测试方式的成功率')
    print()
    print('单模型全程用新策略。固定接管只在每一步动作前的关键度超过 0.249242 时用新策略。两个验证库不参与选模型或调阈值。这里的验证曲线和正式五库评测分开读。')
    for c in MODES:
        print()
        head(MODENAME[c],'熵系数',*[str(t)+' 轮' for t in STEPS])
        for title,(m,arms) in zip(METHOD,METHODS.items(),strict=True):
            for b,v in zip(LABEL,arms,strict=True):
                row(title,b,*[f"{100*s[v+str(113000+t)+'_'+c]['counts'][0]/N:.4f}%" for t in STEPS])
    print()
    print('## 最早能看出下降的时点')
    print()
    print('逐组列出相对起点的同时区间上端第一次低于零的时点，单位为续训轮数。未见表示这五个时点都没有明确下降。首次检出之后仍有可能回升。')
    print()
    head('测试方式','数据方法',*LABEL)
    for c in MODES:
        for title,m in zip(METHOD,METHODS,strict=True):
            row(MODENAME[c],title,*[next((str(t) for t in STEPS if items[key(m,c,t,p)]['direction']=='negative'),'未见') for p in PAIRS[:3]])
    print()
    print('## 关熵和小熵对原熵的影响')
    print()
    print('表中为成功率差，单位是百分点，括号内是同时 95% 区间。末列用第 1,000 轮的组间差减第 200 轮的组间差，正值表示相对表现改善。')
    for p,label in zip(PAIRS[3:5],PAIRTITLES[3:5],strict=True):
        print()
        head(label,'数据方法','200 轮','1,000 轮','差值变化')
        for c in MODES:
            for title,m in zip(METHOD,METHODS,strict=True):
                row(MODENAME[c],title,*[cell(items[key(m,c,t,p)]) for t in (200,1000,'change')])
    print()
    print('## 同一批初态中挽回和丢失的局数')
    print()
    print('在第 1,000 轮，挽回指起点失败、现在成功。丢失指起点成功、现在失败。安全失败含超力、越界等，纯超时单列。')
    print()
    head('测试','数据方法','熵','挽回','丢失','净成功','安全失败','纯超时')
    for c in MODES:
        for title,arms in zip(METHOD,METHODS.values(),strict=True):
            for b,v in zip(LABEL,arms,strict=True):
                q=s[v+'114000_'+c]
                row(MODENAME[c],title,b,q['saved'],q['lost'],f"{q['saved']-q['lost']:+d}",*q['counts'][1:])
    print()
    print('## 怎样读区间')
    print()
    print(f"每套库固定一张卡，覆盖 {sum(d['unique']):,} 个不同初态。每个库和任务内成组重抽初态，保留该初态所有试次和所有模型的配对，再合并为总成功数除以总试次。5,000 次重抽共用种子 1444201。按 216 项标准化偏差绝对值的最大值取 95% 分位数，临界倍数为 {d['paired']['critical']:.5f}。")
    print()
    print('同一档熵在不同数据方法中的结果属于不同训练。种子编号相同，动作序列可能不同。区间只反映这批初态的差异。全 216 项和逐库计数在同版 onset144.json 中，含关熵与小熵的直接比较。')


if __name__=='__main__':
    report(read(Path(sys.argv[1])))
