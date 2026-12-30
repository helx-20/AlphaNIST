"""Aggregate same-lane versus cross-lane pairs without treating pairs as independent."""
from pathlib import Path
import json,sys,numpy as np
from case_cut_plot import plt,font,INK,SLATE,GEAR,HAND,BASE,BAD,SOFT
from matplotlib.patches import Rectangle


def plot(dest):
    src=Path(__file__).resolve().parent
    doc=json.loads((src/'switch120formal.json').read_bytes())
    rec=[a for a in doc['rows'] if a['kind']=='varied']
    brief=json.loads((src/'switchLane120.json').read_bytes())
    assert len(rec)==26
    rec.sort(key=lambda t:(-t['force'][0],t['trial']))
    fig=plt.figure(figsize=(12.4,6.65),facecolor='white')
    def note(x,y,txt,sz=11,c=INK,w=False,ha='left'):
        fig.text(x,y,txt,va='center',fontproperties=font(sz,w),color=c,ha=ha)
    note(.038,.936,'同一开局、同一条首指令，换到另一个仿真道就可能越过 50 牛',19,INK,True)
    note(.038,.86,'26 条首步超力记录中，12 条在全部八道都超力，13 条只在部分道超力，另 1 条在这八道均未超力。',11.8,SLATE)
    i=[t['trial'] for t in rec].index(7)
    ax=fig.add_axes([.06,.153,.383,.595])
    note(.06,.782,'每行一条指令，每格一条仿真道',12,INK,True)
    m=[(0,'原样'),(-1,'原道再做一次'),(2,'臂指令减半')]
    for j,(k,txt) in enumerate(m):
        for y,t in enumerate(rec):
            for x,f in enumerate(t['N'][k]):
                ax.add_patch(Rectangle((9*j+x,y),.945,.88,fc=BAD if f>50 else '#dcebe9',ec='none'))
        ax.text(j*9+3.96,27.5,txt,fontproperties=font(10.2),va='center',ha='center',color=SLATE)
    ax.add_patch(Rectangle((-.18,i-.14),26.3,1.16,fc='none',ec=HAND,lw=1.65))
    ax.text(26.47,i+.47,'F007',fontproperties=font(9.8,True),ha='left',color=HAND,va='center')
    ax.set(xlim=(-.32,26.35),ylim=(26.05,-.25))
    ax.axis('off')
    note(.54,.782,'例 F007  ·  RJ45 接头首步接触力（牛）',12,INK,True)
    ax=fig.add_axes([.585,.313,.361,.393])
    for i2,(k,mark,col) in enumerate([(0,'o',BAD),(-1,'D',HAND),(2,'s',GEAR)]):
        ax.scatter(np.arange(8)+(i2-1)*.19,rec[i]['N'][k],c=col,marker=mark,s=45,edgecolor='white',linewidth=.65,zorder=5)
    ax.set(ylim=(-9,203),xlim=(-.68,7.68),xticks=np.arange(8),yticks=[0,50,100,150,200])
    ax.set_xticklabels(list('ABCDEFGH'))
    ax.tick_params(length=0,pad=6,labelcolor=SLATE,labelsize=10)
    ax.spines[:].set_visible(False)
    ax.grid(axis='y',lw=.8,color=SOFT)
    ax.axhline(50,color=BAD,ls='--',lw=1.3)
    for x,t,col in [(.586,'● 原样',BAD),(.683,'◆ 原道再做一次',HAND),(.84,'■ 臂指令减半',GEAR)]:
        note(x,.222,t,10.7,col)
    note(.54,.152,'同一条指令，3 道超力，5 道未超力。两次都是 A、C、E 超力。',10.9,INK,True)
    note(.038,.043,'左图红格表示超力，浅色格表示未超力。每行八道的顺序在三次试验中相同，不同行可使用不同的仿真道。',10.5,SLATE)
    fig.savefig(dest,dpi=124,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    plot(sys.argv[1])
