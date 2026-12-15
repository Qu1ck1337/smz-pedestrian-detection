from __future__ import annotations
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]


class CLITests(unittest.TestCase):
    def test_synthetic_census_and_refusal_to_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            src=Path(folder)/'fixture.json'; out=Path(folder)/'census.json'
            src.write_text(json.dumps([{'name':'empty.jpg','labels':[]}]),encoding='utf-8')
            cmd=[sys.executable,'-m','smz','census','--annotations',str(src),
                 '--split','val','--coordinate-convention','scalabel-inclusive','--output',str(out)]
            run=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True,timeout=20)
            self.assertEqual(run.returncode,0,run.stderr)
            result=json.loads(out.read_text(encoding='utf-8'))
            self.assertEqual(result['negative_images'],1)
            self.assertEqual(result['GT']['C'],0)
            self.assertEqual(len(result['annotation_sha256']),64)
            before=out.read_bytes()
            run=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True,timeout=20)
            self.assertEqual(run.returncode,2)
            self.assertEqual(before,out.read_bytes())

    def test_invalid_annotation_fails_without_report(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            src=Path(folder)/'bad.json'; out=Path(folder)/'census.json'
            src.write_text('{}',encoding='utf-8')
            run=subprocess.run([sys.executable,'-m','smz','census','--annotations',str(src),
                                '--split','val','--coordinate-convention','scalabel-inclusive',
                                '--output',str(out)],cwd=ROOT,capture_output=True,text=True,timeout=20)
            self.assertEqual(run.returncode,2)
            self.assertFalse(out.exists())


if __name__=='__main__': unittest.main()
