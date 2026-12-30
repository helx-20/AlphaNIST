"""Reconstruct all first-step flag comparisons and condition on the measured reset equality."""
from pathlib import Path
import sys,json
import numpy as np
from hashlib import sha256

TITLES=('原位','只对齐手臂','只对齐三个物体','全部对齐','一起向 X 负向平移','一起向 X 正向平移',
        '一起向 Y 负向平移','一起向 Y 正向平移','重复全部对齐','放回原位')
KINDS=('varied','always','same_slot_success')
CAPTION=('曾有同初态成功的首步超力','两处反复超力','同初态成功指令')


def report(root):
    data=(root/'root120formal.json').read_bytes()
    d=json.loads(data)
    p=d['proof']
    assert p['phase']=='formal' and p['slots']==20 and p['commands']==64 and p['active']==5120
    assert p['items']==['native','arm','objects','grid','x0','x1','y0','y1','again','restore']
    force=np.array([x['force'] for x in d['rows']])
    f=force>50
    assert f.shape==(64,10,8) and np.array_equal(f, (np.array([x['code'] for x in d['rows']])&2)!=0)
    kind=np.array([x['kind'] for x in d['rows']])
    ok=np.array(p['exact'])
    same=ok[np.array(p['row'])]
    assert ok.shape==(20,10) and np.array_equal(ok,(np.array(p['positions_um'])==0)&(np.array(p['other'])==0))
    hits=f.sum(2)
    mixed=(hits>0)&(hits<8)
    xy=(f[:,4:8]!=f[:,3:4]).any(1)
    checks=[]
    for k,n in zip(KINDS,(26,9,29)):
        ii=kind==k
        g=d['groups'][k]
        assert g['n']==ii.sum()==n and g['pairs']==n*28
        assert np.array_equal(g['mixed'],mixed[ii].sum(0)) and np.array_equal(g['forces'],hits[ii].sum(0))
        assert np.array_equal(g['mixed_exact'],(mixed[ii]&same[ii]).sum(0))
        assert np.array_equal(g['flips'],(hits[ii]*(8-hits[ii])).sum(0))
        assert np.array_equal(g['changed_from_aligned'],(f[ii]!=f[ii,3:4]).sum((0,2)))
        assert np.array_equal(g['changed_from_native'],(f[ii]!=f[ii,:1]).sum((0,2)))
        assert g['both_shifted']==xy[ii].sum()
        for key,i,j in [('reported',0,9),('aligned',3,8)]:
            r=g[key]
            assert r['both']==(mixed[ii,i]&mixed[ii,j]).sum() and r['flips']==(f[ii,i]!=f[ii,j]).sum()
        checks.append(g)
    g=checks[0]
    poses=np.array(p['positions_um'])
    grip=np.array(p['grip_um'])
    equal=g['lines_exact'][3]
    still=g['mixed_exact'][3]
    native=g['mixed'][0]
    moved=g['both_shifted']
    exact_again=g['mixed_exact'][8]
    L=['# 同一条装配指令换个仿真位置，首步超力会变吗','',
       f'26 条曾有同初态成功的首步超力指令中，原位有 {native} 条换道后跨过 50 牛阈值。把手臂和物体都移到相同网格后，{equal} 条的 72 项起点读数在八道间完全相同。其中 {still} 条仍有的道超力、有的道不过线。重复对齐时，这一数为 {exact_again} 条。','']
    if still:
        L+=['**单靠复位时的根坐标误差解释不了这些分歧。** 位置、姿态、速度和关节读数都相同时，后续的指尖位置计算、接触判定或力的求解仍可能产生差异。','']
    L+=['## 实际读回的起点','',
        f'20 个初态各放在 8 道，共 {p["distinct"]} 个不同的仿真原点。每次复位后核对求解器的材料表和首指令。对齐时每个位置坐标最多改变 3.815 微米。对齐后的四种平移各移动 7.629 微米，四个物体根一起移动，输入相对位置保持不变。','',
        '|处理|八道读数一致的初态数 / 20|根坐标最大道间差（微米）|指尖相对位置最大道间差（微米）|',
        '|---|---:|---:|---:|']
    for i,t in enumerate(TITLES):
        L.append(f'|{t}|{ok[:,i].sum()}|{poses[:,i].max():.4f}|{grip[:,i].max():.4f}|')
    L+=['','## 26 条有同初态成功记录的首步指令','',
        '每条指令分别看 8 道是否跨线。任选两道共有 28 对，若有 3 道超力，则有 3 × 5 = 15 对结论不同。表中每行共 728 对，属于同一批指令的重复比较。','',
        '|处理|超力次数 / 208|出现分歧的指令 / 26|两道不同 / 728|两道不同占比|与全对齐相比同道翻转 / 208|',
        '|---|---:|---:|---:|---:|---:|']
    for i,t in enumerate(TITLES):
        L.append(f'|{t}|{g["forces"][i]}|{g["mixed"][i]}|{g["flips"][i]}|{g["flips"][i]/728:.2%}|{g["changed_from_aligned"][i]}|')
    L+=['',f'原位和放回原位的同道对照有 {g["reported"]["flips"]}/208 次翻转。全对齐和重复全对齐有 {g["aligned"]["flips"]}/208 次翻转。四个方向平移至少一次改变判定的有 {moved}/208 组指令与道。后一项给了四次改变机会，不与一次重复直接相减。','',
        '## 把三类指令分开看','',
        '|补录的指令|条数|原位两次都有道间分歧|全对齐两次都有道间分歧|全对齐后超力次数|四种平移至少翻转一次|',
        '|---|---:|---:|---:|---:|---:|']
    for cap,q in zip(CAPTION,checks):
        L.append(f'|{cap}|{q["n"]}|{q["reported"]["both"]}|{q["aligned"]["both"]}|{q["forces"][3]}/{q["n"]*8}|{q["both_shifted"]}/{q["n"]*8}|')
    L+=['','原件没有首指令，这里固定的是事后补录的首指令。相同输入只验证到记录下来的量。没有判定哪一道代表实物，也不从这 20 个初态推断其余失败是否正常。训练和原成功率未改。','',
        f'方案见 ROOT_PLAN_CN.md。逐条记录见 root120formal.json，摘要 {sha256(data).hexdigest()[:12]}。']
    return '\n'.join(L)


if __name__=='__main__':
    print(report(Path(sys.argv[1])))
