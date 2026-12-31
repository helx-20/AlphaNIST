"""Read only the short runs. Report training lineage and the exact extent of random stream checks."""
from pathlib import Path
import json
from reason_manifest import verify_reasons
from node128_panel import ARMS,METHOD
from node128_source import REVS
from node128_note import LABEL,SIM


def rows(folder):
    old=verify_reasons(json.loads((folder/'flexPoint88.json').read_bytes()))['training']
    base=json.loads((folder/'SearchGrowplainS82U36.json').read_bytes())
    assert [a['seed'] for a in base['actions']]==[82,83]
    for k in ARMS:
        stem=METHOD[k].capitalize()+'GrowplainS82U36'
        f='node128'+stem+'.json'
        r=json.loads((folder/f).read_bytes())
        assert (r['age'],r['entropy_on'],r['entropy_off'])==(88036,36,0)
        assert r['code']==REVS['force' if k.startswith('X') else 'ordinary']
        assert r['stem']==stem and r['solver_faults']==0 and r['sim']==SIM
        assert r['parent']==r['start']==old[k]['sha'] and old[k]['age']==88000
        assert r['initial_lr']==old[k]['lr'] and old[k]['dataset']==METHOD[k]
        assert r['bank']==base['bank']
        assert r['total']['steps']==36*2*4096*32 and sum(r['total']['draws'])>=r['total']['completed']
        count=0
        for a,b in zip(r['actions'],base['actions'],strict=True):
            assert a['seed']==b['seed']
            for key in ('before','after'):
                assert len(a[key])==len(b[key])==32
                assert a[key][0]==b[key][0]
                count+=sum(x==y for x,y in zip(a[key],b[key],strict=True))
        yield k,f,r,count


def report(folder):
    data=list(rows(folder))
    assert len(data)==4 and len({r['log'] for k,f,r,n in data})==4
    print('# 新增八卡训练机的四组短测')
    print()
    print('**四组双卡训练都跑通。** 每组从原来的 88 千轮父模型重新开始，先跑 36 轮，共 9,437,184 个仿真步。'
          '八张卡共完成 37,748,736 个仿真步，四组都没有记录到求解器故障。短测用于检验训练流程，不能据此比较成功率。')
    print()
    print('## 环境与数据核对')
    print()
    print('八张卡均为 RTX 4090 D。新机的驱动使用 CUDA 12 环境，原机用 CUDA 13。保持框架版本不变，'
          '新机单独使用 [PyTorch 2.11.0 的 CUDA 12.6 版本](https://pytorch.org/get-started/previous-versions/)'
          '和 [Warp 1.20.1 的 CUDA 12 版本](https://github.com/NVIDIA/warp/releases/tag/v1.20.1)。'
          '逐卡检查了反向传播和 Warp 内核。两机共用输入数据，新机有自己的运行环境、任务锁、缓存和训练输出目录。')
    print()
    print('| 训练数据 | 父模型摘要前八位 | 继承的学习率 | 完成局数 | 随机状态相符数 |')
    print('|---|---|---:|---:|---:|')
    for k,f,r,n in data:
        print(f"| [{LABEL[k]}]({f}) | {r['parent'][:8]} | {r['initial_lr']:.6g} | {r['total']['completed']:,} | {n}/128 |")
    print()
    print('每组与[原库同段短测](SearchGrowplainS82U36.json)比较，核对两卡各 32 步在抽动作前后的随机状态，共 128 个值。'
          '初次抽取前后不符的启动在更新前退出，计数随正式训练汇总。随机状态相同只说明用了相同的随机序列，各组动作仍取决于自身策略。')
    print()
    print('## 如何比较')
    print()
    print('每个初态保留一份，在各自任务内再分配七倍份数。加权组只在分配份数时把超力计三次。固定组回到失败前八步，'
          '动态组按上次重开的成败在提前二、四、八步之间调整。四组都继承本组父模型和学习率，训练设置与判分规则不变。')
    print()
    print('四组正式训练都在新机运行，从各自的[原父模型](flexPoint88.json)重新出发，清空重开存档，保留种子 82 和 83。'
          '每组续训 4,000 轮，原评测机每千轮从五库原始初态评测 102,400 次。对比四点平均成功率及超力率，'
          '每项看同机同重开方式下加权与等权的差。十项比较使用同槽配对的同时区间。')
    print()
    print('这些差值包括 88 千轮以前已经形成的差异。四组的父模型与学习率各不相同，不能把后四点的全部差距归因于新训练段。'
          '原机[既有对照方案](CONTACT_LATE_CN.md)单列。两次用了相同种子，不能当成独立种子重复。')


if __name__=='__main__':
    report(Path(__file__).resolve().parent)
