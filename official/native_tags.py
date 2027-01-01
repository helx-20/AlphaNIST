"""Accept the exact registered four-rank run tag after the checkpoint-loader correction."""
from pathlib import Path
from clean_high import sealed,write
import sys

def build(w):
    for v,h in {"gdna":"ffe6b4f2cc6ad05a0194a5b7d6ac02cbefc6539f48960cfd9cf3268ce8d773f2","gdpa":"0dd66559164479ded8b48a06366838f975550c3e988c3e00a01ea7589f15e7ea"}.items():
        p=sealed(w/('preflight155'+v),'files.sha',h)
        a='clean_review.py'
        line,=[s for s in p[a].splitlines() if 're.fullmatch' in s and '(Rows|Both)' in s]
        p[a]=p[a].replace(line, f"    assert R==4 and m=='rows' and tag=='CleanRows{v}GrowplainS96U'+str(u)")
        compile(p[a],a,'exec')
        print('READER',v,write(w/('preflight155'+v+'v'),p,'files.sha'))

if __name__=='__main__':
    build(Path(sys.argv[1]))
