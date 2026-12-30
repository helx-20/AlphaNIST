"""Per-start counts under a fixed stochastic policy, including a return-to-origin check."""
import json,sys
from pathlib import Path
from matplotlib.patches import Rectangle
from case_cut_plot import plt,font,INK,SLATE,GEAR,HAND,BASE,BAD,SOFT


def plot(dest):
    d=json.loads(Path(__file__).with_name('wrist120formal.json').read_bytes())
    fig=plt.figure(figsize=(12.5,5.65),facecolor='white')
    def note(x,y,txt,sz=11,c=INK,w=False,ha='left'):
        fig.text(x,y,txt,va='center',fontproperties=font(sz,w),color=c,ha=ha)
    note(.038,.925,'只挪手腕起点，检查模型能否自己装好',19,INK,True)
    note(.038,.837,'十万轮模型，六成动作噪声。每格 32 次，保留同一道和同一串噪声，模型根据新观测重新出动作。',11.8,SLATE)
    note(.038,.72,'原先的结局',11,INK,True)
    xx=[.285,.436,.587,.738,.889]
    for u,s in zip(xx,['原位','上移 3 毫米','上移 4 毫米','横移 0.25 毫米','放回原位']):
        note(u,.72,s,11,INK,True,'center')
    for j,(label,desc) in enumerate([('R02','首步超力'),('R06','首步超力'),('R08','越界')]):
        y=.616-.142*j
        note(.038,y,label,12.5,INK,True)
        note(.094,y,desc,11.4,SLATE)
        for u,k in zip(xx,d['levels']):
            c=d['comparisons'][label][str(k)]['first']
            n=c['total']['counts'][0]
            assert c['total']['total']==32
            mark='†' if c['missed'] else ''
            note(u,y+.017,f'{n} / 32{mark}',13,GEAR if n>16 else INK,True,'center')
            for a,col in [(32,'#e6ebef'),(n,GEAR)]:
                fig.add_artist(Rectangle((u-.052,y-.049),.104*a/32,.015,ec='none',fc=col,transform=fig.transFigure))
    note(.038,.178,'三个起点依次对应原评测的 5、4、4 次失败。横移沿场景 Y 轴负向。† 表示该姿态未通过原静态检查。',10.8,SLATE)
    note(.038,.091,'条长表示最终成功次数。每个姿态单独试验，最后重新放回起点。这些结果用于诊断，原评测成绩不变。',10.8,SLATE)
    fig.savefig(dest,dpi=123,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    plot(sys.argv[1])
