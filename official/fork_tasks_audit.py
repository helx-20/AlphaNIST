"""Use separately randomized frozen trials. Never pool overlapping masks as independent observations."""
from pathlib import Path
import sys,json
import torch
from fork_tasks_read import load,PANELS,TASKS,PRICE
from fork_tasks_stats import analyze,NBOOT


def run(jobs,root):
    torch.set_num_threads(2)
    panels,model=load(jobs,root)
    z={}
    def take(name,tests,ages,selected,adam,full):
        groups=[]
        for v in tests:
            for t in ages:
                seq=panels[v][t]
                part=len(seq)//(4 if v=='early' else 2)
                groups.extend(seq[i:i+part] for i in range(0,len(seq),part))
        modes=['price','ratio'] if selected else ['random','miss','target']
        if tests==['early']:
            modes+=['price','ratio']
        if 'price' in modes:
            modes+=['price_only','ratio_only']
        if selected:
            modes+=['outer']
        v=analyze(groups,modes,524301+len(z),adam,full)
        z[name]=dict(v,panels=tests,ages=ages)
    take('before32',['early'],[8,16,24],False,True,True)
    take('at32',['early'],[32],False,True,True)
    take('late_random',['factor','net'],[32,64,96,128],False,False,False)
    take('late_chosen',['expand'],[32,64,96,128],True,True,False)
    for t in (8,16,24):
        take(f'early_{t}',['early'],[t],False,True,True)
    for t in (32,64,96,128):
        take(f'random_{t}',['factor','net'],[t],False,False,False)
        take(f'selected_{t}',['expand'],[t],True,True,False)
    return dict(versions=PANELS,model=model,tasks=TASKS,raw_cost=PRICE,reps=NBOOT,studies=z)


if __name__=='__main__':
    print(json.dumps(run(*map(Path,sys.argv[1:])),ensure_ascii=True,separators=(',',':'),allow_nan=False))
