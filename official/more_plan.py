"""A separate 64k restart with both risk updates enabled. Shared by transfer checks and training."""
import json
from pathlib import Path
from finish_lock import expand

PARENTS=json.loads(Path(__file__).with_name('finishParents65.json').read_bytes())
expand(PARENTS)
REFERENCE='242054cd0010fae58c48d80e89ff604fa877b1950a543c9a50cad11d20882d1a'
PILOT=36
UPDATES=5000
AGES=tuple(range(65000,69001,1000))
