"""Plot paired comparisons using only checked reports."""
from dataclasses import dataclass
import math
from pathlib import Path
import sys

import trials_index as source


@dataclass(frozen=True)
class Result:
    wave: int
    label: str
    first: int
    second: int
    estimate: float
    low: float
    high: float
    passed: bool


def checked(raw):
    p=raw['plan']
    data=raw['result']
    n=data['trials_per_model']
    assert n==81920
    pair=data['net_success']
    assert len(pair)==2
    for j,x in enumerate(pair,1):
        r=data['contrasts'][f'pair{j}']['macro']
        assert abs(r['pp']-x*100/n)<1e-10
    total=data['contrasts']['pooled']['macro']
    delta=total['pp']
    lo,hi=total['interval']
    assert all(math.isfinite(x) for x in (delta,lo,hi)) and lo<=hi
    assert abs(delta-sum(pair)*50/n)<1e-10
    assert data['passed']==(min(pair)>0 and lo>0)
    label=source.LABEL[p['method']]
    if p['wave'] in (30,31):
        label=f"第 {p['repeat_of']} 组原样复现"
    return Result(p['wave'],label,*pair,delta,lo,hi,data['passed'])


def rows(root=source.ROOT):
    source.run(root)
    out=[]
    extra={n:source.read(root,k)[0] for n,k in [(30,'confirmRepeat53'),(31,'confirmSecond53')]
           if (root/(k+'.json')).is_file()}
    for w,(_,key) in source.STUDIES.items():
        if not (root/(key+'.json')).exists():
            continue
        out.append(checked(source.read(root,key)[0]))
        for repeat in extra.values():
            if repeat['plan']['repeat_of']==w:
                out.append(checked(repeat))
    assert set(extra)=={r.wave for r in out if r.wave in (30,31)}
    assert len({r.wave for r in out})==len(out)>0
    return out


def plot(lines,out):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    plt.rcParams.update({"font.family":["Noto Sans CJK JP","DejaVu Sans"],"axes.unicode_minus":True})
    from matplotlib.ticker import MultipleLocator,FuncFormatter
    fg='#153449'
    neutral='#385873'
    muted='#4f6a7d'
    winner='#067265'
    fig=plt.figure(figsize=(12.6,2.48+.515*len(lines)),facecolor='white')
    h=fig.get_figheight()
    def title(x,inches,t,size=10,c=fg,**kw):
        fig.text(x,1-inches/h,t,fontsize=size,color=c,va='center',**kw)
    title(.036,.29,'五任务成功率相对普通 PPO 的变化',18,weight='bold')
    title(.036,.685,'每一行用两对新的训练种子和四个新的测试库。每个模型评测 81,920 局，方法和普通 PPO 的训练预算相同。',11,muted)
    x=.394
    width=.374
    top=1.32
    ax=fig.add_axes([x,(h-top-.515*len(lines))/h,width,.515*len(lines)/h])
    lim=max(.21,max(max(abs(r.low),abs(r.high)) for r in lines)*1.045)
    step=.1 if lim<.31 else .2 if lim<.61 else .4
    ax.set_xlim(-lim,lim)
    ax.set_ylim(len(lines)-.5,-.5)
    ax.spines[:].set_visible(False)
    ax.set_yticks([])
    ax.set_axisbelow(True)
    ax.grid(axis='x',lw=.7,color='#d6e0e6')
    ax.axvline(0,color='#6b8793',lw=1.2,zorder=1)
    def fmt(v,prec):
        return ('{:+.'+str(prec)+'f}').format(v).replace('-','−') if v else '0'
    ax.xaxis.set_major_locator(MultipleLocator(step))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v,i: fmt(v,1)))
    ax.tick_params(axis='x',colors=muted,length=0,labelsize=10,pad=6)
    for xx,name,where in [(.036,'组别和方法','left'),(.352,'两对净增局数','right'),
                          (x+width/2,'平均增益及 95% 区间（百分点）','center'),
                          (.857,'增益','right'),(.957,'判定','right')]:
        title(xx,1.09,name,11,muted,ha=where)
    for i,r in enumerate(lines):
        y=top+.515*(i+.5)
        color=winner if r.passed else neutral
        if r.wave in (30,31) or r.passed:
            ax.axhspan(i-.48,i+.48,color='#eaf6f2' if r.passed else '#f0f4f7',zorder=-2,lw=0)
        number=f'{r.wave:02d}' if r.wave not in (30,31) else '◇'
        title(.036,y,number,10,muted)
        title(.071,y,r.label,11,fg)
        title(.352,y,fmt(r.first,0)+' / '+fmt(r.second,0),10.5,fg,ha='right')
        ax.plot([r.low,r.high],[i,i],lw=2.4,color=color,solid_capstyle='round')
        ax.scatter(r.estimate,i,s=65,marker='D' if r.wave in (30,31) else 'o',
                   color=color,edgecolors='white',linewidths=.9,zorder=3)
        title(.857,y,fmt(r.estimate,3),11,color,ha='right')
        title(.957,y,'通过' if r.passed else '未通过',11,color if r.passed else muted,
              ha='right',weight='bold' if r.passed else 'normal')
    title(.036,h-.47,'通过条件为两对净增局数都大于零，平均增益的区间下限也大于零。原样复现独立判定。',10,muted)
    title(.036,h-.18,'区间按初态槽配对重抽，只反映已训练策略的测试波动，未包含训练波动或多次筛选的影响。',10,muted)
    fig.savefig(out,dpi=135)
    plt.close(fig)


if __name__=='__main__':
    records=rows()
    plot(records,Path(sys.argv[1]))
    print('RESULTS_PLOT',len(records))
