"""One original-noise trajectory per training arm and two paired comparisons."""
import sys
from pathlib import Path
from opposed_native_note import check,load,TEXT,REF,AGES,METRICS
from opposed_chart import plt,style,COLOR,SHAPE,INK,SUB,GRID,Line2D,MaxNLocator,FuncFormatter
import numpy as np


def make(a):
    c=check(a)
    rates=c[0].sum(0)/1024.
    plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':11,'axes.unicode_minus':False,
                         'text.color':INK,'axes.labelcolor':SUB,'axes.titlecolor':INK})
    f=plt.figure(figsize=(14.2,8.6),facecolor='white')
    f.text(.054,.928,'两路使用相反的动作噪声，成功率涨得更快吗？',size=19,weight='bold')
    f.text(.054,.883,'同一起点 72,000 轮  /  保持开熵和动态风险重采样  /  每组每千轮用 2.62 亿仿真步',size=11,color=SUB)
    order=['sprint','plain','opposed']
    handles=[Line2D([0],[0],marker=SHAPE[m],label=TEXT[m],color=COLOR[m],lw=2.3,
                    markersize=7,markeredgecolor='white',markeredgewidth=1) for m in order[::-1]]
    f.legend(handles=handles,loc='upper right',bbox_to_anchor=(.971,.966),ncol=3,
             frameon=False,handlelength=1.7,columnspacing=1.2,fontsize=10.8)
    for i,label in enumerate(['五项平均成功率（%）','反向配对减去各对照（百分点）']):
        ax=f.add_axes([.078+.48*i,.515,.39,.269])
        style(ax)
        ax.set_title(label,loc='left',pad=15,size=13.5,weight='bold')
        ax.grid(axis='y',color=GRID,lw=.8)
        ax.set_xlim(72.67,80.33)
        ax.set_xticks(AGES)
        ax.set_xlabel('训练轮次（千轮）',labelpad=7)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        if i:
            ax.yaxis.set_major_formatter(FuncFormatter(lambda x,j:'0' if abs(x)<1.e-9 else f'{x:+.2f}'))
            ax.axhline(0,c=SUB,lw=.85,zorder=1)
        else:
            ax.yaxis.set_major_formatter(FuncFormatter(lambda x,j:f'{x:.2f}'))
        for j,m in enumerate(REF if i else order):
            y=rates[-1]-rates[j] if i else rates[j]
            ax.plot(AGES,y,marker=SHAPE[m],color=COLOR[m],lw=2.25,ms=7.4,mec='white',mew=1.1)
        ax.margins(y=.16)
    f.text(.054,.375,'八点配对结果',fontsize=14,weight='bold')
    f.text(.202,.375,'横线为同时 95% 区间，正值表示反向配对表现更好。三列分别定标。',color=SUB,fontsize=11)
    for j,(k,title) in enumerate(zip(METRICS,['平均差（百分点）','斜率差（百分点 / 千轮）','后四点差减前四点差（百分点）'],strict=True)):
        left=.144+.285*j
        ax=f.add_axes([left,.148,.242,.135])
        style(ax)
        ax.set_title(title,loc='center',pad=8,size=11.6,weight='bold')
        ax.set_ylim(-.5,1.95)
        ax.axvline(0,c='#a6b4be',lw=1,ls='--')
        ax.set_yticks([])
        data=[a['items'][m+'_'+k] for m in REF]
        span=max([abs(x) for r in data for x in r['joint'] or [r['pp']]]+[1.e-4])*1.09
        ax.set_xlim(-span,span)
        ax.set_xticks([-span,0,span],[f'{-span:.3f}','0',f'{span:+.3f}'])
        for i,(m,r) in enumerate(zip(REF,data,strict=True)):
            y=1-i
            col=COLOR[m]
            if not j:
                ax.text(-1.18*span,y,'比'+TEXT[m],ha='right',va='center',color=col,weight='bold',size=11)
            if r['joint'] is not None:
                ax.hlines(y,*r['joint'],lw=2.4,color=col)
            ax.plot(r['pp'],y,marker=SHAPE[m],mec='white',ms=8,color=col)
            ax.text(.5,(y+.93)/2.45,f"{r['pp']:+.4f}",ha='center',va='center',color=col,
                    transform=ax.transAxes,fontsize=10.5,backgroundcolor='white')
    f.text(.054,.041,'每点同一组五库共 102,400 局。使用各模型自己的推理噪声。区间只反映测试初态的抽样变化，每组只训练一次。',
           fontsize=10.5,color=SUB)
    return f


if __name__=='__main__':
    fig=make(load(Path(sys.argv[1])))
    fig.savefig(sys.argv[2],dpi=165,facecolor='white',metadata={'Software':'AlphaNIST'})
