"""Render the early-window training and matched historical-input diagnostics."""
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import FuncFormatter
from matplotlib.lines import Line2D
from focus_drift_note import HERE,verified


def plot(dst):
    x=verified(HERE)
    ch='/usr/share/fonts/opentype/noto/NotoSansCJK-'
    font=lambda n,b=False:FontProperties(fname=ch+('Bold' if b else 'Regular')+'.ttc',size=n)
    ink='#172F46'
    sub='#52697E'
    colors={'E':'#216BA5','F':'#1A9079','G':'#BD4529','H':'#9D5A98'}
    markers={'E':'o','F':'s','G':'o','H':'D'}
    def line(ax,t,y,k):
        h=k in 'FH'
        ax.plot(t,y,color=colors[k],marker=markers[k],ms=4.5 if h else 5.2,markerfacecolor='white' if h else colors[k],
                markeredgewidth=1.25,linewidth=1.9,linestyle=(0,(4,2)) if h else '-',label=k)
    fig=plt.figure(figsize=(13.2,8.5),facecolor='white')
    gs=fig.add_gridspec(2,2,left=.073,right=.97,top=.772,bottom=.135,wspace=.187,hspace=.52)
    ax=[fig.add_subplot(gs[t]) for t in range(4)]
    def label(a,b,c,n=11,color=sub,bold=False):
        fig.text(a,b,c,fontproperties=font(n,bold),color=color,va='center')
    label(.051,.945,'动作建议反复参与训练，200 轮后策略已明显偏移',20,ink,True)
    label(.052,.891,'共同起点 72,000 轮    /    左图用实际训练记录，右图用相同的 9,600 个历史输入    /    横轴为续训轮数',11)
    names=['按动作敏感度分裂','另加两路成败差','另加线性动作项','风险分裂加线性项']
    handles=[Line2D([0],[0],color=colors[k],lw=2.,ls='--' if k in 'FH' else '-',marker=markers[k],
                    markerfacecolor='white' if k in 'FH' else colors[k],markersize=5) for k in x]
    fig.legend(handles,[k+'   '+s for k,s in zip(x,names,strict=True)],ncol=4,loc='center',bbox_to_anchor=(.5,.835),
               frameon=False,prop=font(10),labelcolor=ink,columnspacing=3.)
    titles=['训练中安全成功的比例','限幅后的七关节动作距离','G 组先超时，再出现更多安全失败','重算的动作建议仍有向外分量的比例']
    for i,a in enumerate(ax):
        a.set_xlim((72,1028) if i%2==0 else (-25,1025))
        a.set_xticks([100,200,400,600,800,1000] if i%2==0 else [0,200,400,600,800,1000])
        a.tick_params(axis='both',labelsize=10,colors=sub,length=0,pad=5)
        a.set_axisbelow(True)
        a.yaxis.grid(True,color='#DFE7EE',linewidth=.8)
        for sp in a.spines.values():
            sp.set_visible(False)
        a.set_title(titles[i],loc='left',pad=13,color=ink,fontproperties=font(12.5,True))
        if i!=1:
            a.yaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v:.0f}%'))
        if i%2==0:
            a.axvspan(400,500,facecolor='#FEF0DC',zorder=-2)
    for k,(w,d) in x.items():
        line(ax[0],[z['at'] for z in w],[100*z['success']/z['done'] for z in w],k)
        line(ax[1],[0]+list(d),[0]+[v['original']['executed7']['motion'] for v in d.values()],k)
        line(ax[3],list(d),[100*v['angles']['current']['outward'] for v in d.values()],k)
    ax[0].set(ylim=(67.,101.),yticks=[70,80,90,100])
    ax[1].set(ylim=(-.6,13),yticks=[0,3,6,9,12])
    ax[3].set(ylim=(35.,95.),yticks=[40,50,60,70,80,90],xlim=(180,1025),xticks=[200,400,600,800,1000])
    w=x['G'][0]
    for name,color,tag in (('safety','#BD4529','安全失败'),('timeouts','#D58A16','纯超时')):
        ax[2].plot([r['at'] for r in w],[100*r[name]/r['done'] for r in w],lw=2.1,marker='o',ms=5,color=color,label=tag)
    ax[2].set(ylim=(-1,31),yticks=[0,10,20,30])
    ax[2].legend(loc='upper left',ncol=1,frameon=False,prop=font(10),labelcolor=ink)
    ax[2].annotate('9.70%',(500,9.7),xytext=(442,15.8),ha='center',color='#985C0B',fontsize=10,
                   arrowprops=dict(arrowstyle='-',color='#B57111'))
    ax[1].annotate('G、H 约 6.6',(200,6.64),xytext=(144,10.2),fontproperties=font(10,True),ha='center',color=ink,
                   arrowprops=dict(arrowstyle='-',color=sub,shrinkB=5))
    ax[3].text(612,74,'G、H 末点约 84%',fontproperties=font(10,True),color=ink)
    label(.052,.066,'距离按起点各关节的噪声标准差折算。向外表示建议与已有位移的内积为正。E、F 只在离线分析时计算该建议。',10)
    label(.052,.031,'训练比例以每 100 轮结束的轨迹为分母，包含副本。浅色带标出第 401–500 轮。五库测试另报。',10)
    fig.savefig(dst,dpi=154,metadata={'Software':'AlphaNIST'})
    plt.close(fig)


if __name__=='__main__':
    assert len(sys.argv)==2
    plot(Path(sys.argv[1]))
