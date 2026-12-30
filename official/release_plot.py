"""Use all traces to show force range, a representative drop and the observed arm gap."""
from pathlib import Path
import json,sys,numpy as np
from case_cut_plot import plt,font,INK,SLATE,GEAR,HAND,BASE,BAD,SOFT


def plot(dest):
    a=json.loads(Path(__file__).with_name('releasePath120.json').read_text())
    c=[x for x in a['records'] if x['initial']==55]
    assert len(c)==6
    r=[y for x in c for y in x['results'].values()]
    assert len(r)==48 and all(y['hit_step']==8 for y in r)
    s=c[0]
    assert s['case']==12
    v=s['results']['replay']
    x=np.arange(9)
    z=[s['obj'][2],*v['z']]
    gap=[v['start_mm'],*v['gap']]
    fig=plt.figure(figsize=(12.6,5.9),facecolor='white')
    def note(x,y,txt,sz=11,c=INK,w=False):
        fig.text(x,y,txt,va='center',fontproperties=font(sz,w),color=c)
    note(.04,.93,'55 号圆杆掉下去以后，移开手臂也会超力',18,INK,True)
    note(.04,.847,'左图取 F012 模型补录。右图包含 6 个试次，每个试次有 4 条模型记录和 4 条不让手臂主动移动的记录。',11.8,SLATE)
    note(.065,.763,'圆杆根点高度和抓取偏差（毫米）',12,INK,True)
    note(.566,.763,'第 8 步的接触力（牛）',12,INK,True)
    ax=fig.add_axes([.069,.243,.388,.425])
    ax.grid(axis='y',color=SOFT)
    for yy,cl,t in [(z,GEAR,'距桌面高度'),(gap,HAND,'手与抓取点的距离')]:
        ax.plot(x,yy,color=cl,lw=2.6,marker='o',ms=4,label=t)
    ax.set(xlim=(-.18,8.18),ylim=(0,405),xticks=x,yticks=[0,100,200,300,400])
    ax.legend(frameon=False,prop=font(10),loc='upper right')
    ax.set_xlabel('控制步',fontproperties=font(10),color=SLATE)
    ay=fig.add_axes([.599,.243,.35,.425])
    ay.axvline(50,c=BASE,ls='--',lw=1.4)
    ay.text(57,.34,'超力线 50',fontproperties=font(10),color=BASE)
    for j,(name,labels) in enumerate([('模型操作',a['paths'][:4]),('原位松爪',['open_saved']),('原位合爪',['close_saved']),('移开松爪',['open_raised']),('移开合爪',['close_raised'])]):
        p=[z['results'][q]['peak'] for z in c for q in labels]
        ay.scatter(p,4-j+np.linspace(-.2,.2,len(p)),s=21,c=HAND if not j else BAD,lw=0,alpha=.78)
        ay.text(3,4-j,f'{len(p)} 条',va='center',fontproperties=font(9.4),color=SLATE)
    ay.set(xlim=(0,241),ylim=(-.55,4.55),xticks=[0,50,100,150,200],yticks=range(5))
    ay.set_yticklabels(['移开合爪','移开松爪','原位合爪','原位松爪','模型操作'],fontproperties=font(10.7))
    for a0 in (ax,ay):
        a0.spines[['top','right','left']].set_visible(False)
        a0.spines['bottom'].set_color(SOFT)
        a0.tick_params(length=0,pad=5,colors=SLATE)
    note(.04,.105,'前 6 步圆杆竖直下落约 284 毫米。第 8 步即 0.32 秒时，48 条记录都读到 193–221 牛之间的接触力。',11.2,INK)
    note(.04,.045,'每条记录只统计首次终止前及终止时的观测。模型记录含第一步指令减半的对照，这些都是同一初态的重复检查。',10.3,SLATE)
    fig.savefig(dest,dpi=123)
    plt.close(fig)


if __name__=='__main__':
    plot(sys.argv[1])
