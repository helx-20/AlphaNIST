"""Show all 7 observed conditions; markers for ranges refer to the 115 archived paths."""
from pathlib import Path
import json,sys,numpy as np
from case_cut_plot import plt,font,INK,SLATE,HAND,GEAR,BASE,BAD
from fall_check import INDEX,D,digest

ROOT=Path(__file__).resolve().parent


def chart(out):
    f=ROOT/'caseEdge119.json'
    assert digest(f)==D
    a=json.loads(f.read_bytes())
    b=json.loads((ROOT/'fall120.json').read_bytes())
    fig=plt.figure(figsize=(12,6.8),facecolor='white')
    def note(x,y,t,k,c=INK,heavy=False):
        fig.text(x,y,t,va='center',fontproperties=font(k,heavy),color=c)
    note(.042,.937,'越界发生前，工件先从空中落下',21,INK,True)
    note(.042,.861,'按初始离桌高度排序。每个控制步 40 毫秒，横向移动按离开起点的水平距离计算。',12,SLATE)
    for x,s,col,txt in [(.042,'◆',HAND,'预计触桌'),(.238,'●',GEAR,'首次横移超过 1 毫米'),(.529,'■',BAD,'越过工作区下限')]:
        note(x,.772,s,14,col,True)
        note(x+.026,.772,txt,11.5,col,True)
    ax=fig.add_axes([.236,.204,.713,.494])
    ax.set(xlim=(-.45,17.5),ylim=(6.55,-.55),xticks=np.arange(18),yticks=[])
    ax.set_axisbelow(True)
    ax.grid(axis='x',color='#dee6eb',linewidth=.65)
    ax.spines[:].set_visible(False)
    ax.tick_params(axis='x',pad=6,length=0,colors=SLATE,labelsize=10.5)
    note(.042,.708,'初态',11,SLATE,True)
    note(.115,.708,'离桌高度',11,SLATE,True)
    for j,(i,group) in enumerate(sorted(b['rows'].items(),key=lambda x:x[1][0]['height'])):
        sub=[v for row in a['rows'] if row['rare']==int(i[1:]) for v in [row[k] for k in b['modes']]]
        step=group[0]['k']
        z=group[0]['height']
        assert len(sub)==len(group)*5
        note(.042,.204+.494*(6.55-j)/7.1,i,11,INK,True)
        note(.115,.204+.494*(6.55-j)/7.1,f'{z:.1f} 毫米',11,SLATE)
        ax.plot([0,max(r['n'] for r in sub)],[j,j],lw=1.2,color='#bdcbd4')
        ax.scatter([step],[j-.132],marker='D',c=HAND,s=57,zorder=4)
        for attr,s,col,off in [('first_move','o',GEAR,.132),('n','s',BAD,0)]:
            pts=sorted(set(r[attr] for r in sub))
            ax.plot([min(pts),max(pts)],[j+off,j+off],lw=2,color=col)
            ax.scatter(pts,np.full(len(pts),j+off),marker=s,c=col,s=54,zorder=4)
    note(.915,.121,'控制步',10.5,SLATE)
    note(.042,.057,'23 次原试次，每次有一条策略补录和四条对照。一个标记可代表多条轨迹。预计触桌按自由下落推算，没有直接测量桌面接触力。',10.3,SLATE)
    fig.savefig(out,dpi=130,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    chart(sys.argv[1])
