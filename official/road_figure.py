"""Make checkpoint variation visible without conflating it with paired evaluation error."""
from pathlib import Path
import sys
import numpy as np
from road_result import NAME,read,CODES
from road_history_plot import font,plt,INK,SUB,GRID,COL
COL['P']='#64758a'


def plot(d,w,wins,path):
    scaled=d['scaled']
    ages=np.array(d['ages'])
    xlim=(ages.min()-.6,ages.max()+.6)
    ymax=np.ceil((wins.max()/1024+.01)*10)/10
    ymin=np.floor((wins.min()/1024-.01)*10)/10
    fig=plt.figure(figsize=(12,7.5),facecolor='white')
    def text(x,y,t,n,b=False,c=INK,align='left'):
        fig.text(x,y,t,fontproperties=font(n,b),color=c,ha=align)
    label='六成推理噪声' if scaled else '原推理噪声'
    text(.025,.935,'十万轮后的五库表现  ·  '+label,20,True)
    text(.025,.884,'每点 102,400 局，使用相同初态。'+('每四千轮测一次。' if scaled else '浅色为每千轮评测，粗线为四点平均。灰色区域是续训前的四点。'),11,c=SUB)
    text(.157,.81,'成功率',13,True)
    text(.705,.81,'与起点相比多成功多少局',13,True)
    z=w[0].sum(0)
    ys=np.array([.684,.477,.27])
    for j,m in enumerate(CODES):
        y=ys[j]
        color=COL[m]
        text(.026,y+.01,NAME[m],13,True,color)
        text(.026,y-.034,f'{z[-1,j]/1024:.4f}%',12,False,SUB)
        a=fig.add_axes([.16,y-.076,.475,.158])
        a.set(xlim=xlim,ylim=(ymin,ymax),yticks=[ymin,ymax])
        a.set_yticklabels([f'{t:.1f}%' for t in (ymin,ymax)],fontsize=8)
        for v in a.spines.values():
            v.set_visible(False)
        a.tick_params(length=0,pad=5,colors=SUB)
        if scaled:
            a.set_xticks(ages)
            a.set_xticklabels(ages if j==2 else [],fontsize=9)
            a.plot(ages,wins[:,j]/1024,color=color,marker='o',ms=5,lw=2.2)
        else:
            g=ages.reshape(-1,4)
            a.axvspan(96.4,100.5,color='#f2f5f9')
            a.set_xticks(g.mean(1))
            a.set_xticklabels([str(h[0])+'–'+str(h[-1]) for h in g] if j==2 else [],fontsize=9)
            a.plot(ages,wins[:,j]/1024,color=color,alpha=.46,marker='o',ms=3.5,lw=1.3)
            for k,h in enumerate(g):
                a.plot([h[0]-.3,h[-1]+.3],[z[k,j]/1024]*2,lw=3,color=color,solid_capstyle='round')
                if k>0:
                    a.axvline(h[0]-.5,color=GRID,lw=.9)
        a.grid(axis='y',color=GRID)
        u=d['items'][m+'_gain']
        p=u['pp']*1024
        lo,hi=np.asarray(u['joint'])*1024
        text(.705,y+.02,f'{p:+.2f}',17,True,color)
        text(.705,y-.028,f'[{lo:+.2f}, {hi:+.2f}]',11,False,SUB)
    text(.395,.113,'训练轮次（千轮）',10,False,SUB,'center')
    text(.025,.047,('右侧比较 116 与 100 千轮的单点。' if scaled else '右侧比较末四点与起点四点的平均成功局数。')+'括号为 18 项同时 95% 区间，未计入换训练种子的差异。',10,c=SUB)
    fig.savefig(path,dpi=145)
    plt.close(fig)


if __name__=='__main__':
    mode,out=sys.argv[1:]
    _,d,w,wins=read(Path(__file__).resolve().parent,mode)
    plot(d,w,wins,out)
