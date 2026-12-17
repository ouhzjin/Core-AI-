"""Stable Colab launcher: read-only historical review, explicit execution of one registered stage.

The registry is GitHub source, the experiment directories are private Drive. No network or
training on status. A successful manifest/hash check is not scientific acceptance.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import queue
import threading
import string
import subprocess
import sys
from datetime import datetime, timezone
import uuid

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "configs/workbench.json"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()


def valid_name(name):
    return isinstance(name,str) and bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*",name)) and name not in {".",".."}


def check_registry(registry):
    if registry["schema_version"]!=1:raise ValueError("Registry version not supported")
    ids=set()
    for row in registry["history"]+registry["stages"]:
        if not valid_name(row["id"]) or row["id"] in ids:raise ValueError("Invalid or duplicate stage ID")
        ids.add(row["id"])
    order={r["id"] for r in registry["history"]}
    monitors=set()
    for row in registry["stages"]:
        if row["state"] not in ("monitor","planned","ready") or not set(row.get("requires",[]))<=order:
            raise ValueError("Invalid stage state/dependency order")
        if not (set(row.get("verified_requires",[])) | set(row.get("failed_requires",[])))<=monitors:
            raise ValueError("Integrity/recovery dependencies must be earlier monitor stages")
        if row["state"]=="monitor":monitors.add(row["id"])
        if row["state"]!="planned":
            if not valid_name(row["prefix"]) or not row["prefix"].endswith("_"):
                raise ValueError("Invalid run prefix")
            if not row["required_artifacts"] or any(not valid_name(x) for x in row["required_artifacts"]):
                raise ValueError("Invalid required artifact names")
        if row["state"]=="ready":
            if row.get("device") not in ("cpu","cuda") or not row.get("commands"):
                raise ValueError("Ready stages require device and commands")
            for args in row["commands"]:
                if (not isinstance(args,list) or len(args)<2 or args[0]!="-m"
                        or not isinstance(args[1],str) or not args[1].startswith("ecg_core.")
                        or any(not isinstance(x,str) for x in args)):
                    raise ValueError("Only explicit ecg_core Python module commands allowed")
        order.add(row["id"])


def verify_run(folder, required, expected_commit=None):
    """Read and verify one manifest + artifact inventory. No repair or write on failure."""
    try:
        folder=Path(folder); mp=folder/"run_manifest.json"; metrics_path=folder/"metrics.json"
        if not mp.is_file():return "pending","尚无运行清单，可能执行中"
        manifest=read_json(mp); state=manifest.get("status")
        if state!="complete":
            return ("failed" if state=="failed" else "pending"),f"清单状态：{state}"
        if not metrics_path.is_file() or manifest.get("metrics_sha256")!=sha256(metrics_path):
            return "invalid","结果清单与 metrics 哈希不一致"
        m=read_json(metrics_path)
        if m.get("status")!="complete":return "invalid","metrics 未标记 complete"
        if manifest.get("identity")!=m.get("identity"):return "invalid","manifest/metrics 身份信息不一致"
        if expected_commit is not None and m.get("identity",{}).get("git_commit")!=expected_commit:
            return "invalid","源代码版本不一致"
        files=m.get("artifact_sha256",{})
        if not isinstance(files,dict) or not set(required)<=set(files):return "invalid","缺少必需结果文件及哈希"
        for name,digest in files.items():
            if not valid_name(name) or not isinstance(digest,str) or not re.fullmatch("[a-f0-9]{64}",digest):
                return "invalid","无效的产物清单"
            p=folder/name
            if not p.is_file() or sha256(p)!=digest:return "invalid",f"产物校验不通过：{name}"
        return "verified",f"{len(files)} 个产物哈希一致；运行完成，尚待研发复核"
    except (OSError,ValueError,TypeError,KeyError) as exc:
        return "invalid",f"读取或校验失败：{type(exc).__name__}"


def progress_note(folder):
    """Display atomic subtask ledger without treating partial progress as a final result."""
    p=Path(folder)/"task_progress.json"
    if not p.is_file():return ""
    try:
        data=read_json(p)
        if not isinstance(data,dict) or not data:return ""
        if not all(valid_name(k) and isinstance(v,dict) and v.get("status") in
                   ("pending","running","complete","failed") for k,v in data.items()):return ""
        done=sum(v["status"]=="complete" for v in data.values())
        current=[k for k,v in data.items() if v["status"] in ("running","failed")]
        return f"；子任务 {done}/{len(data)} 完成"+("，当前："+", ".join(current) if current else "")
    except (OSError,ValueError,TypeError):
        return ""


def stream_command(command, cwd, env, log, heartbeat_seconds=30):
    """Explicitly relay stdout/stderr and persist it in a private Drive log."""
    def emit(s):
        print(s,end="",flush=True)
        log.write(s);log.flush()
    proc=subprocess.Popen(command,cwd=cwd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                          text=True,encoding="utf-8",errors="replace",bufsize=1)
    messages=queue.Queue()
    def reader():
        try:
            for line in proc.stdout:messages.put(line)
        finally:messages.put(None)
    threading.Thread(target=reader,daemon=True).start()
    try:
        while True:
            try:line=messages.get(timeout=heartbeat_seconds)
            except queue.Empty:
                emit(f"[心跳 {datetime.now(timezone.utc).isoformat()}] 进程仍在等待输出，请勿重复点击。\n")
                continue
            if line is None:break
            emit(line)
        code=proc.wait()
        if code:raise subprocess.CalledProcessError(code,command)
    except BaseException:
        if proc.poll() is None:
            proc.terminate()
            try:proc.wait(timeout=10)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
        raise
    finally:proc.stdout.close()


def make_plan(project,registry,commit):
    check_registry(registry)
    project=Path(project)
    if not project.is_dir():raise FileNotFoundError("Drive 项目目录不存在；先确认挂载")
    experiments=project/"experiments"
    if not experiments.is_dir():raise FileNotFoundError("Drive 实验目录不存在；不要新建空项目替代")
    rows=[dict(id=r["id"],state="reviewed_history",run_id=r["run_id"],note=r["note"])
          for r in registry["history"]]
    reviewed={r["id"] for r in registry["history"]}
    # Keep history skipped by canonical reviewed records; do not silently select an alternative run.
    lock=(project/"workbench"/"active_run.lock").exists()
    next_id=None
    integrity_verified=set();unique_failed=set()
    for r in registry["stages"]:
        sid=r["id"]; state=r["state"]; deps=(set(r.get("requires",[]))<=reviewed and
              set(r.get("verified_requires",[]))<=integrity_verified and
              set(r.get("failed_requires",[]))<=unique_failed)
        runs=[]
        if state!="planned":
            for d in sorted(experiments.iterdir()):
                if d.is_dir() and d.name.startswith(r["prefix"]):
                    outcome,o=verify_run(d,r["required_artifacts"])
                    runs.append(dict(run_id=d.name,state=outcome,note=o+progress_note(d)))
        if state=="monitor" and len(runs)==1 and runs[0]["state"]=="verified":
            integrity_verified.add(sid)
        if state=="monitor" and len(runs)==1 and runs[0]["state"]=="failed":
            unique_failed.add(sid)
        if any(x["state"]=="verified" for x in runs):
            status="awaiting_review"
        elif runs:
            status="existing_run_inspect"
        elif state=="monitor":
            status="external_run_monitor"
        elif state=="planned":
            status="not_released"
        elif not deps:
            status="blocked_by_review"
        elif lock:
            status="locked"
        else:
            status="ready"
            if next_id is None:next_id=sid
        rows.append(dict(id=sid,state=status,run_id=None,note=r["note"],runs=runs,device=r.get("device")))
    return dict(commit=commit,active_lock=lock,next_stage=next_id,stages=rows)


def expand_arg(arg, values):
    formatter=string.Formatter()
    for _,field,spec,conversion in formatter.parse(arg):
        if field is not None and (field not in values or spec or conversion):
            raise ValueError("Unsupported command placeholder")
    return arg.format_map(values)


def git_head():
    return subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip()


def run_next(project,registry,expected_stage,expected_commit):
    """Run exactly one explicitly selected, currently ready stage; don't rerun history."""
    commit=git_head()
    if commit!=expected_commit:raise RuntimeError("代码已变化，请重新执行同步单元")
    plan=make_plan(project,registry,commit)
    if plan["next_stage"] is None or plan["next_stage"]!=expected_stage:
        raise RuntimeError("任务不是当前可执行阶段，请重新查看进度")
    stage=next(r for r in registry["stages"] if r["id"]==expected_stage)
    project=Path(project).resolve()
    work=project/"workbench";work.mkdir(exist_ok=True)
    lock=work/"active_run.lock"
    # Best effort shared guard, deliberately not removed by a stale-time heuristic.
    lock.mkdir(exist_ok=False)
    token=uuid.uuid4().hex
    run_id=stage["prefix"]+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_"+token[:8]
    run_dir=project/"experiments"/run_id
    owner=lock/"owner.json"
    try:
        owner.write_text(json.dumps({"token":token,"stage":expected_stage,"commit":commit,"run_id":run_id},indent=2),encoding="utf-8")
        if run_dir.exists():raise FileExistsError(run_dir)
        if stage["device"]=="cuda":
            import torch
            if not torch.cuda.is_available():raise RuntimeError("该阶段需要 GPU，请切换 GPU 运行时再同步")
        values=dict(repo=str(ROOT),project=str(project),run_dir=str(run_dir),run_id=run_id)
        for arg in stage.get("required_paths",[]):
            if not Path(expand_arg(arg,values)).exists():raise FileNotFoundError(expand_arg(arg,values))
        env=dict(os.environ,PYTHONPATH=str(ROOT),CUBLAS_WORKSPACE_CONFIG=":4096:8",PYTHONUNBUFFERED="1")
        log_dir=work/"logs";log_dir.mkdir(exist_ok=True)
        log_path=log_dir/(run_id+".log")
        with log_path.open("x",encoding="utf-8",buffering=1) as log:
            def announce(msg):
                print(msg,flush=True);log.write(msg+"\n");log.flush()
            announce(f"WORKBENCH_RUN_START: {run_id} | {expected_stage} | 日志：{log_path}")
            try:
                for command in stage["commands"]:
                    if git_head()!=commit:raise RuntimeError("代码版本已变化")
                    args=[expand_arg(a,values) for a in command]
                    stream_command([sys.executable,"-u",*args],ROOT,env,log)
                result,note=verify_run(run_dir,stage["required_artifacts"],commit)
                if result!="verified":raise RuntimeError("任务退出但验收文件未通过："+note)
                announce(f"WORKBENCH_RUN_READY_FOR_REVIEW: {run_id}\n{note}")
            except BaseException as exc:
                announce(f"WORKBENCH_RUN_STOPPED: {run_id} | {type(exc).__name__}")
                raise
    finally:
        # The token prevents an unrelated run from releasing this lock.
        if owner.is_file() and read_json(owner).get("token")==token:
            owner.unlink();lock.rmdir()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["status","run-next"])
    p.add_argument("--project",required=True)
    p.add_argument("--expected-stage")
    p.add_argument("--expected-commit")
    args=p.parse_args()
    registry=read_json(REGISTRY)
    if args.action=="status":
        print(json.dumps(make_plan(args.project,registry,git_head()),ensure_ascii=False,indent=2))
    else:
        if not args.expected_stage or not args.expected_commit:p.error("必须从当前计划明确选择任务和代码提交")
        run_next(args.project,registry,args.expected_stage,args.expected_commit)


if __name__=="__main__":main()
