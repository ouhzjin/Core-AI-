import json
import io
import os
import subprocess
import sys
from contextlib import redirect_stdout
from unittest.mock import patch
from pathlib import Path
import tempfile
import unittest
from scripts.workbench import make_plan, verify_run, sha256, expand_arg, stream_command
from scripts.colab_launch import launch, relay

class TestWorkbench(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.project=Path(self.tmp.name)
        self.exp=self.project/"experiments";self.exp.mkdir()
        self.h=[dict(id="H9",run_id="prior",note="reviewed")]
        self.stage=dict(id="H10",state="ready",prefix="m4_h10_",requires=["H9"],
                        required_artifacts=["artifact.json"],note="test",device="cpu",
                        commands=[["-m","ecg_core.fake","--run-dir","{run_dir}"]])
    def tearDown(self):self.tmp.cleanup()
    def plan(self,stages=None,history=None):
        return make_plan(self.project,dict(schema_version=1,history=self.h if history is None else history,
                    stages=[self.stage] if stages is None else stages),"test")
    def fixture(self,folder):
        folder.mkdir();p=folder/"artifact.json";p.write_text("{}")
        m=dict(status="complete",identity=dict(git_commit="test"),artifact_sha256={p.name:sha256(p)})
        mp=folder/"metrics.json";mp.write_text(json.dumps(m))
        (folder/"run_manifest.json").write_text(json.dumps(dict(status="complete",identity=m["identity"],metrics_sha256=sha256(mp))))
    def test_history_not_executed(self):
        p=self.plan();self.assertEqual(p["next_stage"],"H10");self.assertEqual(p["stages"][0]["state"],"reviewed_history")
    def test_monitor_never_runs(self):
        self.stage["state"]="monitor";self.assertIsNone(self.plan()["next_stage"])
    def test_successful_run_waits_for_review(self):
        self.fixture(self.exp/"m4_h10_123")
        p=self.plan();self.assertIsNone(p["next_stage"]);self.assertEqual(p["stages"][-1]["state"],"awaiting_review")
    def test_incomplete_or_corrupt_not_rerun(self):
        (self.exp/"m4_h10_123").mkdir()
        self.assertEqual(self.plan()["stages"][-1]["state"],"existing_run_inspect")
        self.assertIsNone(self.plan()["next_stage"])
    def test_hash_mismatch(self):
        d=self.exp/"m4_h10_123";self.fixture(d);(d/"artifact.json").write_text("tamper")
        self.assertEqual(verify_run(d,["artifact.json"])[0],"invalid")
        self.assertIsNone(self.plan()["next_stage"])
    def test_path_not_allowed(self):
        d=self.exp/"m4_h10_123";self.fixture(d)
        m=json.loads((d/"metrics.json").read_text());m["artifact_sha256"]["../secret"]="a"*64
        mp=d/"metrics.json";mp.write_text(json.dumps(m))
        (d/"run_manifest.json").write_text(json.dumps(dict(status="complete",identity=m["identity"],metrics_sha256=sha256(mp))))
        self.assertEqual(verify_run(d,["artifact.json"])[0],"invalid")
    def test_requires_review_not_just_verified(self):
        self.fixture(self.exp/"m4_h10_123")
        nextstage=dict(self.stage,id="H3",prefix="m4_h3_",requires=["H10"])
        self.assertIsNone(self.plan([self.stage,nextstage])["next_stage"])
    def test_active_lock_blocks(self):
        (self.project/"workbench"/"active_run.lock").mkdir(parents=True)
        self.assertEqual(self.plan()["stages"][-1]["state"],"locked")
        self.assertIsNone(self.plan()["next_stage"])
    def test_invalid_command_and_placeholder(self):
        self.stage["commands"]=[["-m","os"]]
        with self.assertRaises(ValueError):self.plan()
        with self.assertRaises(ValueError):expand_arg("{project.__class__}",{"project":"x"})
    def test_commit_mismatch(self):
        d=self.exp/"m4_h10_123";self.fixture(d)
        self.assertEqual(verify_run(d,["artifact.json"],"other")[0],"invalid")

    def test_subtask_progress_display(self):
        d=self.exp/"m4_h10_batch";d.mkdir()
        (d/"task_progress.json").write_text(json.dumps({"01_first":{"status":"complete"},"02_next":{"status":"running"},"03_last":{"status":"pending"}}))
        p=self.plan();self.assertIsNone(p["next_stage"])
        note=p["stages"][-1]["runs"][0]["note"]
        self.assertIn("1/3",note);self.assertIn("02_next",note)

    def test_runner_log_heartbeat_and_output(self):
        log=io.StringIO();screen=io.StringIO()
        with redirect_stdout(screen):
            stream_command([sys.executable,"-u","-c","import time; print('begin',flush=True); time.sleep(.12); print('end',flush=True)"],
                           self.project,os.environ,log,heartbeat_seconds=.03)
        self.assertIn("begin",log.getvalue());self.assertIn("end",log.getvalue())
        self.assertIn("心跳",log.getvalue());self.assertEqual(log.getvalue(),screen.getvalue())

    def test_nonzero_child_propagates(self):
        log=io.StringIO()
        with redirect_stdout(io.StringIO()),self.assertRaises(subprocess.CalledProcessError):
            stream_command([sys.executable,"-u","-c","import sys; print('bad',flush=True); sys.exit(7)"],
                           self.project,os.environ,log)
        self.assertIn("bad",log.getvalue())

    def test_notebook_relay_and_no_task(self):
        with redirect_stdout(io.StringIO()) as screen:
            relay([sys.executable,"-u","-c","print('visible output')"],self.project)
            launch(self.project,self.project,{"next_stage":None},"test")
        self.assertIn("visible output",screen.getvalue());self.assertIn("没有可执行",screen.getvalue())

    def test_notebook_launch_stale_plan(self):
        with self.assertRaises(RuntimeError):
            launch(self.project,self.project,{"next_stage":"H10","commit":"old"},"new")
        
if __name__=="__main__":unittest.main()
