import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from test_braking import fixture


class BrakeCliTests(unittest.TestCase):
    def test_cli_provenance_and_output_immutability(self):
        body,options=fixture()
        with tempfile.TemporaryDirectory() as d:
            paths=[Path(d)/f'{x}.json' for x in ('body','options','result')]
            for p,data in zip(paths,[body,options]):
                p.write_text(json.dumps(data,allow_nan=False),encoding='utf-8')
            cmd=[sys.executable,str(Path(__file__).resolve().parents[1]/'solver.py'),'brake',*[str(p) for p in paths]]
            r=subprocess.run(cmd,capture_output=True,text=True,timeout=60)
            self.assertEqual(r.returncode,0,r.stderr)
            result=json.loads(paths[-1].read_text())
            self.assertEqual(result['schema'],'kineforge.brake.result.v1')
            self.assertEqual(result['status'],'BRAKING_CANDIDATE')
            for key,p in zip(('body_sha256','options_sha256'),paths[:2]):
                self.assertEqual(result[key],hashlib.sha256(p.read_bytes()).hexdigest())
            saved=paths[-1].read_bytes()
            r=subprocess.run(cmd,capture_output=True,text=True,timeout=60)
            self.assertNotEqual(r.returncode,0)
            self.assertEqual(paths[-1].read_bytes(),saved)
