"""Compare intact commands, first-arm halving and the unchanged repeat on one axis."""
from pathlib import Path
import sys,json,numpy as np
from case_cut_plot import plt,font,INK,SLATE,GEAR,HAND,BASE,BAD,SOFT


def main(dest):
    d=json.loads(Path(__file__).with_name('liftFrames120.json').read_bytes())['series']
    fig=plt.figure(figsize=(12.8,6.35),facecolor='white')
    def note(x,y,t,size=11,c=INK,bold=False):
        fig.text(x,y,t,va='center',fontproperties=font(size,bold),color=c)
    note(.038,.932,'工件落下后还能再抬起，抬起后也可能超时',18,INK,True)
    note(.038,.855,'纵轴为工件根点高度，单位毫米。两图的横轴都按原始步号截取，每步 0.04 秒。',11.5,SLATE)
    note(.038,.782,'━  原策略',11.5,SLATE,True)
    note(.166,.782,'┄  原策略重复',11.5,HAND,True)
    note(.323,.782,'━  只减半第一步的手臂指令',11.5,GEAR,True)
    for i,(name,start,end,xt,yt,title) in enumerate((
        ('363',16,72,[16,24,32,40,48,56,64,72],[0,10,20,30,40,50],'圆杆 F363　同一起点，只有一条最终装好'),
        ('97',300,375,[300,315,330,345,360,375],[0,20,40,60,80],'16 毫米销 F097　两次抬升，只有一次成功'))):
        h=.064+.495*i
        note(h,.689,title,12.6,INK,True)
        ax=fig.add_axes([h,.255,.4,.386])
        for j,c in [(0,SLATE),(2,HAND),(1,GEAR)]:
            x=d[name][j]
            z=x['z'][start-1:end]
            t=np.arange(start,start+len(z))
            assert min(z)>=-1 and max(z)<yt[-1]+4
            ax.plot(t,z,color=c,lw=2.5 if j==1 else 1.85,linestyle='--' if j==2 else '-')
            if x['code']==0:
                ax.scatter(t[-1],z[-1],color=c,s=44,edgecolors='white',lw=.8,zorder=4)
                ax.annotate('成功',xy=(t[-1],z[-1]),xytext=(-28,-28) if i==0 else (5,-14),
                            textcoords='offset points',fontproperties=font(10.5,True),color=c)
        ax.set(xticks=xt,yticks=yt,xlim=(start-.8,end+1),ylim=(-1.5,yt[-1]+4))
        ax.set_axisbelow(True)
        ax.grid(axis='y',color=SOFT)
        ax.spines[['top','right','left']].set_visible(False)
        ax.spines['bottom'].set_color(SOFT)
        ax.tick_params(labelsize=10,colors=SLATE,length=0,pad=5)
    note(.064,.153,'首步减半时，圆杆第 20 步比起点低约 256 毫米。',11,INK)
    note(.064,.094,'手和圆杆在第 47–59 步共同上升，第 72 步成功。',11,INK)
    note(.559,.153,'原策略重复时，第 348 步成功。首步减半后，',11,INK)
    note(.559,.094,'第 345 步已经抬升，直到第 375 步仍未装好。',11,INK)
    fig.savefig(dest,dpi=121)
    plt.close(fig)


if __name__=='__main__':
    main(sys.argv[1])
