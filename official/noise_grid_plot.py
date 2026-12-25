"""Plot audited success counts and mutually exclusive failure types on three aligned axes."""
from pathlib import Path
import math,json,sys
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter,StrMethodFormatter

from fixed_five import verify
from noise_grid import key,GRID,NAMES


def draw(data,path,dpi=165):
    verify(data)
    levels=data['levels']
    full=levels==list(GRID)
    assert levels in ([0,5],[0,3,5],list(GRID)) and (full or dpi<100)
    x=[i/5 for i in levels]
    m=['o','r']
    t=data['totals']
    values={}
    for arm in m:
        cells=[t[key(arm,i)] for i in levels]
        values[arm]=[[z['success']/1024 for z in cells],
                     [sum(z['safety']) for z in cells],
                     [sum(z['timeout']) for z in cells]]
        assert all(a*1024+b+c==102400 for a,b,c in zip(*values[arm]))
    top=max(v for items in values.values() for row in items[1:] for v in row)
    ytick=400 if top<=1600 else math.ceil(top/400)*100
    ink='#102F43'
    gray='#526776'
    palette=['#2959B5','#007767']
    mpl.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False,
                         'lines.solid_capstyle':'round','axes.linewidth':0})
    fig=plt.figure(figsize=(14.8,7.35),facecolor='white')
    def text(x,y,s,fs=13,c=ink,b=False,ha='left'):
        fig.text(x,y,s,ha=ha,va='center',fontsize=fs,color=c,weight='bold' if b else 'normal')
    def rule(x,x2,y,c='#D6E3E9',width=1.1):
        fig.add_artist(Line2D([x,x2],[y,y],lw=width,color=c,transform=fig.transFigure))
    text(.04,.928,'推理噪声如何影响成功率和两类失败',23,ink,True)
    text(.961,.927,'AlphaNIST    /    84,000 轮    ·    开熵模型',14,ink,True,'right')
    text(.04,.851,'横轴为动作标准差倍率。0 直接执行动作均值，1 保留训练所得噪声。',13,gray)
    for j,(title,u,col) in enumerate(zip(['风险重采样（不分裂）','官方 PPO'],[.631,.862],palette[::-1])):
        rule(u,u+.034,.851,col,2.6)
        fig.add_artist(Line2D([u+.017],[.851],color=col,marker='s' if j==0 else 'o',ms=9,
                              mec='white',mew=1.1,transform=fig.transFigure))
        text(u+.042,.851,title,12.4,col,True)
    rule(.04,.96,.792)
    labels=['五任务平均成功率','安全失败（局）','纯超时（局）']
    for j,pos in enumerate([.086,.403,.719]):
        text(pos,.727,labels[j],15.2,ink,True)
        ax=fig.add_axes([pos,.285,.245,.37])
        ax.set_xlim(-.043,1.043)
        ax.set_xticks([0,.2,.4,.6,.8,1.],labels=['0','0.2','0.4','0.6','0.8','1'])
        ax.tick_params(length=0,pad=7,colors=gray,labelsize=11.7)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#D9E5EB',lw=1)
        ax.spines[:].set_visible(False)
        if j==0:
            bottom=math.floor(min(min(v[j]) for v in values.values())*2)/2
            ax.set_ylim(bottom,100.063)
            ax.set_yticks([i/2 for i in range(round(bottom*2),201)])
            ax.yaxis.set_major_formatter(PercentFormatter(100,1))
        else:
            ax.set_ylim(-ytick*.03,ytick*4.11)
            ax.set_yticks([ytick*i for i in range(5)])
            ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
        for h,k in enumerate(m):
            z=values[k][j]
            ax.plot(x,z,c=palette[h],lw=2.4,marker=('o','s')[h],ms=8 if h else 9,
                    mec='white',mew=1.05,linestyle='-' if len(x)==6 else 'none')
            if j==0:
                best=z.index(max(z))
                if full:
                    assert levels[best]==data['selection']['groups'][k]['chosen']
                ax.plot(x[best],z[best],mfc='none',mec=palette[h],marker='o',ms=14,mew=1.25)
    rule(.04,.96,.193)
    for j,k in enumerate(['r','o']):
        z=values[k][0]
        b=z.index(max(z))
        u=[.04,.418][j]
        who=['重采样','官方'][j]
        text(u,.128,f'{who}最高    {z[b]:.3f}%     ·     {x[b]:g} 倍噪声',14.4,palette[1-j],True)
    text(.96,.128,'每个点 102,400 局',13.5,ink,True,'right')
    text(.04,.060,'每组单独缩放自身的八维标准差。两类失败互斥，时限 15 秒。各组最高值仅在已测倍率内比较。',11.7,gray)
    fig.savefig(path,dpi=dpi,metadata={'Software':'AlphaNIST'})
    plt.close(fig)


if __name__=='__main__':
    draw(json.loads(Path(sys.argv[1]).read_bytes()),Path(sys.argv[2]),int(sys.argv[3]))
