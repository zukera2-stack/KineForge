"""Full public solver-to-pipeline CLI regressions, executed by branch CI."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from test_tracking_slew import fixture
from test_pipeline import settings

def source():
    b,c,o=fixture(True)
    b['primaryAxes']=[[0,0,1],[0,0,1]]
    b['observedAngleEnvelopeDeg']=[180,180]
    b['observedTwistEnvelopeDeg']=[180,180]
    b['physical']['gravityMps2']=[0,0,0]
    o['fixedBase']=False
    keys=copy.deepcopy(c['originalAuthorKeys'])
    for k in keys:
        for p in k['positions']:p[0]+=(k['frame']-1)*.005
    d={'schema':'sam.keyposes.v1','rig':b['rig'],'timeline':c['timeline'],'keys':keys,'solverHints':{'waypointOptions':{'passThrough':[{'frame':11,'bone':'base','minSpeedMps':.15}]}}}
    ref={'rig':b['rig'],'phase':[0,1],'localQuaternionXYZW':np.tile([0.,0.,0.,1.],(2,2,1)).tolist()}
    cfg=settings(o)
    return d,b,ref,cfg

class PipelineSolverTests(unittest.TestCase):
    def test_cli_end_to_end_and_hashes(self):
        d,b,ref,cfg=source()
        with tempfile.TemporaryDirectory() as tmp:
            paths=[Path(tmp)/f'{x}.json' for x in ('keys','body','reference','options','result')]
            for p,data in zip(paths,[d,b,ref,cfg]):p.write_text(json.dumps(data,allow_nan=False),encoding='utf-8')
            cmd=[sys.executable,str(Path(__file__).resolve().parents[1]/'solver.py'),'pipeline',*[str(p) for p in paths]]
            r=subprocess.run(cmd,capture_output=True,text=True,timeout=120)
            self.assertEqual(r.returncode,0,r.stderr)
            result=json.loads(paths[-1].read_text())
            self.assertEqual(result['schema'],'kineforge.pipeline.result.v1')
            self.assertEqual(result['status'],'PIPELINE_CANDIDATE',result['attempts'])
            self.assertEqual(result['originalAuthorKeys'],d['keys'])
            self.assertEqual(result['solved']['originalAuthorKeys'],d['keys'])
            self.assertEqual(result['solved']['timeline'],d['timeline'])
            self.assertEqual(len(result['solved']['keyframes']),21)
            for key,p in zip(('source_sha256','body_sha256','reference_sha256','options_sha256'),paths[:4]):
                self.assertEqual(result[key],hashlib.sha256(p.read_bytes()).hexdigest())
            saved=paths[-1].read_bytes()
            r=subprocess.run(cmd,capture_output=True,text=True,timeout=120)
            self.assertNotEqual(r.returncode,0)
            self.assertEqual(paths[-1].read_bytes(),saved)
