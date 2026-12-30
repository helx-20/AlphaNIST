"""Use the externally checked, anonymous traces. Only initial and measured sample positions are shown."""
from case_cut_plot import plt,INK,SLATE,font,GEAR,BAD,HAND,BASE,Rectangle
import numpy as np,sys,json
from pathlib import Path
from matplotlib.lines import Line2D

HERE=Path(__file__).resolve().parent


def chart(r,dest):
    fig=plt.figure(figsize=(12.8,7.35),facecolor='white')
    def note(x,y,s,size=12,c=INK,emph=False):
        fig.text(x,y,s,color=c,va='center',fontproperties=font(size,emph))
    note(.04,.94,'同样报越界，工件离开允许区域的过程有三种',21,INK,True)
    note(.04,.873,'取三个初态的代表试次。横轴是已执行的步数，纵轴是工件根点到当次越界线的有向距离，负值表示越界。',12,SLATE)
    for x,col,txt,sty in [(.044,INK,'原模型补录','-'),(.243,BASE,'手臂原位，松爪或合爪','--'),(.522,GEAR,'移开手臂，松爪或合爪',':')]:
        fig.add_artist(Line2D([x,x+.042],[.808,.808],transform=fig.transFigure,lw=2.7,color=col,ls=sty))
        note(x+.049,.807,txt,11.5,col,True)
    note(.825,.807,'单位为毫米',11,SLATE)
    rows=[next(v for v in r['rows'] if v['rare']==k) for k in [1,8,12]]
    assert [v['case'] for v in rows]==[35,175,179]
    infos=[('横移越过零线','四个对照都在第 11 步越界','工件根点仍在桌面投影内',12,(-22,93),[0,3,6,9,12]),
           ('移臂后留在范围内','手臂原位时齿轮首步大幅横移','移开后 24 步内未越界',24,(-60,307),[0,6,12,18,24]),
           ('后段缓慢越过零线','四个对照只观察到第 24 步','补录到第 202 步才越界',208,(-6,62),[0,50,100,150,200])]
    for j,(q,labels) in enumerate(zip(rows,infos)):
        title,cap,cap2,end,ylim,bins=labels
        x=.059+j*.322
        ax=fig.add_axes([x,.277,.26,.386])
        note(x,.722,'F%03d  '%q['case']+title,13.4,INK,True)
        ax.axhspan(ylim[0],0,facecolor='#fce5e8',zorder=-2)
        ax.axhline(0,color=BAD,lw=1.2)
        ax.set_xlim(-end*.02,end)
        ax.set_ylim(*ylim)
        ax.set_xticks(bins)
        ax.tick_params(labelsize=10,colors=SLATE,length=3)
        ax.grid(axis='y',alpha=.22,color=SLATE,lw=.7)
        ax.spines[['top','right']].set_visible(False)
        for name in ('left','bottom'):
            ax.spines[name].set_color('#b7c7d2')
        if j==2:
            ax.axvspan(0,24,color='#d9ede9',alpha=.6,zorder=-1)
        for name in ['policy']+r['modes']:
            v=q[name]
            if v['side']:
                assert v['side']==['y-' if j==1 else 'x-']
            y=np.array(v['path']+v['extra'])
            t=np.r_[np.arange(len(v['path'])),np.arange(25,v['n']+1,8)]
            if t[-1]!=v['n']:
                t=np.append(t,v['n'])
                y=np.vstack((y,v['last']))
            yy=y[:,1]+675 if j==1 else y[:,0]
            assert np.all((yy>=ylim[0])&(yy<=ylim[1]))
            assert len(t)==len(y) and bool(yy[-1]<0)==bool(v['side'])
            if name=='policy':
                ax.plot(t,yy,color=INK,lw=2.6,marker='o',ms=3.2 if j<2 else 2.2)
                ax.plot(t[-1],yy[-1],marker='o',ms=7,color=BAD,markeredgecolor='white',zorder=9)
            elif name.endswith('_saved'):
                ax.plot(t,yy,color=BASE,lw=1.9,ls='--',alpha=.97)
            else:
                ax.plot(t,yy,color=GEAR,lw=2.6,ls=':',alpha=.95)
        if j==1:
            ax.axhline(675+r['table']['low'][1],color='#868f9b',lw=.9,ls='--')
            ax.text(22,675+r['table']['low'][1]-13,'桌沿',ha='right',va='top',fontproperties=font(10),color=SLATE)
        if j==2:
            ax.text(31,55,'对照到此为止',color=GEAR,fontproperties=font(10))
            ax.plot([24,29],[55,55],color=GEAR,lw=.9)
        note(x,.191,cap,11.5,INK,True)
        note(x,.139,cap2,11,SLATE)
    note(.04,.058,'左、右图按 x 方向计，中图按 y 方向计。部分曲线重合。右图第 25 步起每八步取一点，另保留末步。所有轨迹止于首次终止或对照时限。',10.5,SLATE)
    fig.savefig(dest,dpi=150,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    chart(json.loads((HERE/'caseEdge119.json').read_bytes()),sys.argv[1])
