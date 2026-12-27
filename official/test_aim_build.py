"""Recreate every feedback arm, including all frozen input modules, twice."""
import tempfile
from pathlib import Path
import torch
from aim_build import seal,REPO,PLAN,LIVE
from aim_live import ARMS,constants,ranking,BASE,FIELDS


def test():
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as folder:
        all_jobs=[]
        for tag in ARMS:
            dest=Path(folder)/f'renew76{tag}v1'
            record=seal(REPO,dest,True)
            assert record==seal(REPO,dest,False) and record['tag']==tag
            assert record['ranking']==ranking(tag) and record['origin']==BASE and record['plan']==PLAN
            assert (record['ray'],record['target'])==constants(tag) and record['live']==LIVE
            assert record['linear'] and not record['bonus'] and record['fields']==list(FIELDS)
            assert 'sd,age,task,eps)' in (dest/'action_couple.py').read_text()
            assert ('from aim_live import score as priority') in (dest/'renew_rank.py').read_text()
            all_jobs.append(record['sha'])
            print('PASS',tag,len(record['sha']),record['ray'],record['target'])
        first=all_jobs[0]
        for after in all_jobs[1:]:
            assert set(after)==set(first)
            assert {k for k,v in after.items() if first[k]!=v}=={'renew_plan.py','commit_guard.py'}


if __name__=='__main__':
    test()
