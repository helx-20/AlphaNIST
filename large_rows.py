"""Recover nominal bank row from the event's original birth slot and tick."""
import json
from collections import Counter
from pathlib import Path
import numpy as np
from large_split import REPEATS,config,ROOT,TASKS
from split_sim import WIDTH,GROUPS


def main():
    report=json.loads(Path("large_results.json").read_text())
    results={}
    rows={}
    for arm,suffix in [('plain','plain'),('split','we')]:
        counts={k:Counter() for k in ('completed','failed','safety','timeout')}
        births={k:set() for k in counts}
        for rep in range(REPEATS):
            folder,base=config(rep)
            for j,task in enumerate(TASKS):
                with np.load(ROOT/folder/f"{task}_{suffix}.npz") as z:
                    assert z["seed"]==base+j and z["width"]==WIDTH and z["horizon"]==375
                    ev=z["events"]
                draws=np.random.default_rng(base+j+100).integers(1000,size=(376,GROUPS*WIDTH))
                ids=ev[:,1].astype(int)
                assert np.array_equal(ids//(GROUPS*WIDTH),ev[:,9]+1-ev[:,8])
                assert np.array_equal(ids//WIDTH%GROUPS,ev[:,0])
                for k,mask in dict(completed=ids>=0,failed=ev[:,4]==0,safety=ev[:,5]==1,timeout=ev[:,6]==1).items():
                    for b in ids[mask]:
                        counts[k][task,int(draws.flat[b])]+=1
                        births[k].add((rep,task,int(b)))
        assert len(births['failed'])==report[arm]['distinct_failed_starts']
        results[arm]={}
        for k,c in counts.items():
            assert sum(c.values())==report[arm][k]
            rows[arm,k]=set(c)
            results[arm][k]=dict(branches=sum(c.values()),births=len(births[k]),rows=len(c),
                                 max_per_row=max(c.values()),tasks=len(set(t for t,r in c)))
    results['overlap']={k:len(rows['plain',k]&rows['split',k]) for k in counts}
    print(results)
    Path("large_rows.json").write_text(json.dumps(results,indent=2)+"\n")


if __name__=="__main__":
    main()
