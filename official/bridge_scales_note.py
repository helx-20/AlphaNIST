"""Bring the action scales verified at test time alongside the paired results."""
from bridge_note import ARMS,row,table,report
import sys,json
from pathlib import Path
import math


def scales(docs):
    x={}
    for v,d in docs.items():
        base,new=d['records']['test']['high'][0]['scales']
        assert all(len(k)==8 and all(math.isfinite(i) and i>0 for i in k) for k in (base,new))
        if 'old' not in x:x['old']=base
        assert base==x['old']
        x[v]=new
        for part in ('confirm','test'):
            for code,records in d['records'][part].items():
                for q in records:
                    assert q['scales']==[base,base if code=='old' else new]
    return x


def show(docs):
    x=scales(docs)
    print('\n## 四成噪声下，动作的标准差有没有变？\n')
    table('动作维度','113,000 轮',*ARMS.values())
    for j in range(8):
        row(str(j+1),*(f'{x[k][j]:.5f}' for k in ['old',*ARMS]))
    sig=x['old'][3]
    factor=[x[v][3]/sig for v in ARMS]
    print(f'\n四成是固定的乘数。上表是测试时乘完 0.4 的八维高斯标准差，尚未对动作限幅。第四维按表中三组顺序，分别是起点的 {factor[0]:.2f}、{factor[1]:.2f} 和 {factor[2]:.2f} 倍。路由按当前选中的模型使用对应标准差，切换时动作均值也会变。只凭这张表不能判断失败原因。')


if __name__=='__main__':
    root,a=Path(sys.argv[1]),int(sys.argv[2])
    docs={v:json.loads((root/f'bridge{v}{a}.json').read_bytes()) for v in ARMS}
    report(root,a)
    show(docs)
