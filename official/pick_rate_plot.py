"""Two aligned clocks. No interpolation of unlogged minibatch rates."""
from pathlib import Path
import sys,numpy as np
from pick_rate_note import verify,LOW
from case_cut_plot import plt,font,INK,SLATE,GEAR,HAND,BASE,BAD,SOFT


def main(out):
    d,_=verify(Path(__file__).resolve().parent)
    f=plt.figure(figsize=(12,6.65),facecolor='white')
    def label(x,y,s,fs=10.7,c=SLATE,strong=False):
        f.text(x,y,s,va='center',fontproperties=font(fs,strong),color=c)
    label(.043,.941,'第四关节的动作噪声先下降，学习率随后连续到达下限',17.2,INK,True)
    label(.043,.864,'■  按优势选片段',11.5,GEAR,True)
    label(.232,.864,'●  同样采四倍再随机选',11.5,HAND,True)
    label(.481,.864,'▲  常规采集',11.5,BASE,True)
    label(.694,.864,'底色为最后连续触及下限的 857 轮',10.7)
    ax=f.add_axes([.10,.525,.858,.235])
    ay=f.add_axes([.10,.188,.858,.224])
    label(.046,.798,'第四关节的动作标准差，每 200 轮一个点',11.6,INK,True)
    label(.046,.462,'每 50 轮中，轮末学习率在下限的比例',11.6,INK,True)
    for k,c,m,s in [('P',BASE,'^',6),('R',HAND,'o',4),('W',GEAR,'s',4)]:
        y=d['series'][k]
        sd=[d['start']['std'][3]]+[a['std'][3] for a in y['points']]
        v=(np.asarray(y['curve'])==LOW).reshape(40,50).mean(1)*100
        ax.plot(np.linspace(84,86,11),sd,lw=2.15,ls='--' if k=='P' else '-',marker=m,ms=s,color=c)
        if k=='W':
            ay.bar(84+np.arange(40)*.05+.025,v,width=.044,color=c,alpha=.93)
        else:
            idx=np.flatnonzero(v)
            ay.scatter(84+idx*.05+.025,v[idx],c=c,marker=m,s=43,zorder=5)
    for i,a in enumerate([ax,ay]):
        a.set(xlim=(83.985,86.024),xticks=np.arange(84,86.05,.2))
        a.axvspan(85.144,86,facecolor='#d9eaf4',alpha=.61,zorder=-2)
        a.set_axisbelow(True)
        a.spines[['top','right','left']].set_visible(False)
        a.spines['bottom'].set_color(SOFT)
        a.tick_params(labelsize=9.8,length=0,pad=6,colors=SLATE,labelbottom=i>0)
        a.grid(axis='y',color=SOFT,linewidth=.85)
    ax.set(ylim=(-.004,.31),yticks=[0,.10,.20,.30])
    ax.text(85.945,.05,'0.0122',ha='right',color=GEAR,fontsize=10.5)
    ay.set(ylim=(0,104),yticks=[0,50,100],yticklabels=['0%','50%','100%'])
    label(.043,.084,'横轴为千轮。两组对照仅在出现下限时标点。每轮有 20 次更新，图中只观察每轮最后一次。',10.4)
    f.savefig(out,dpi=123)
    plt.close(f)


if __name__=='__main__':
    main(sys.argv[1])
