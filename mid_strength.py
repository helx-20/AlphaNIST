"""Task-wise concentration of the finite-bank reset probabilities."""
from reset_mid import TASKS,ROOT,config,REPEATS
import numpy as np
import json
from pathlib import Path

def main():
    rows=[]
    for task in TASKS:
        scores=[]
        for i in range(REPEATS):
            with np.load(ROOT/config(i)[0]/(task+"_plain.npz")) as z:
                q=z["q"]
                c=z["score"]
                scores.append(c)
                rows.append(dict(task=task,rep=i,lo=float(c.min()),hi=float(c.max()),
                                 peak=float(q.max()*len(q)),ess=float(1/(len(q)*(q@q)))))
        assert np.allclose(scores,scores[0],rtol=1e-5,atol=1e-6)
    for k in ("lo","hi","peak","ess"):
        print(k,np.percentile([r[k] for r in rows],[0,50,100]))
    Path("mid_strength.json").write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    main()
