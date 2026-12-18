import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ARTIFACT, PKG, RESULTS, DATA, SCRIPTS
import sys, json
sys.path.insert(0, ARTIFACT + '/scripts'); sys.dont_write_bytecode = True
import reproduce as R
ABS = dict(R.ABS)
ABS.update(json.load(open(DATA + '/outside_reference_scores.json')))   # X001-X030, four paper models
ABS.update(json.load(open(DATA + '/external_candidate_scores.json')))  # claude/glm/llama on F-ids
OUTS = sorted({k.split('|')[1] for k in ABS if k.split('|')[1].startswith('X')})
assert len(OUTS) == 30
