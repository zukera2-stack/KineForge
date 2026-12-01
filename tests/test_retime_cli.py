import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from test_retiming import fixture


class RetimeCliTests(unittest.TestCase):
    def test_cli_writes_new_hashed_plan_and_refuses_overwrite(self):
        body,target,options=fixture()
        with tempfile.TemporaryDirectory() as d:
            paths=[Path(d)/f'{x}.json' for x in ('body','target','options','plan')]
            for p,data in zip(paths,[body,target,options]):
                p.write_text(json.dumps(data),encoding='utf-8')
            cmd=[sys.executable,str(Path(__file__).resolve().parents[1]/'solver.py'),'retime',*[str(p) for p in paths]]
            r=subprocess.run(cmd,capture_output=True,text=True,timeout=60)
            self.assertEqual(r.returncode,0,r.stderr)
            plan=json.loads(paths[-1].read_text())
            self.assertEqual(plan['schema'],'kineforge.retime.plan.v1')
            import hashlib
            for key,p in zip(('body_sha256','target_sha256','options_sha256'),paths[:3]):
                self.assertEqual(plan[key],hashlib.sha256(p.read_bytes()).hexdigest())
            saved=paths[-1].read_bytes()
            r=subprocess.run(cmd,capture_output=True,text=True,timeout=60)
            self.assertNotEqual(r.returncode,0)
            self.assertEqual(paths[-1].read_bytes(),saved)
