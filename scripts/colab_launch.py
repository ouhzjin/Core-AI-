"""Stable notebook-cell entry point; explicitly print child output in notebook stream."""
import hashlib
import signal
import subprocess
import sys
from pathlib import Path


def relay(command, cwd):
    """Unlike check_call, Python prints relayed lines in the notebook's output cell."""
    proc=subprocess.Popen(command,cwd=cwd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                          text=True,encoding="utf-8",errors="replace",bufsize=1)
    try:
        for line in proc.stdout:
            print(line,end="",flush=True)
        code=proc.wait()
        if code:raise subprocess.CalledProcessError(code,command)
    except KeyboardInterrupt:
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
            try:proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                print("子进程尚未退出；请勿重复点击或清理运行锁。",flush=True)
        raise
    finally:
        proc.stdout.close()


def launch(project,code,plan,revision,dependency_cache=None):
    """Run only the explicitly selected synchronized task; never rerun completed history."""
    project,code=Path(project),Path(code)
    if not plan.get("next_stage"):
        print("没有可执行的新任务。已运行阶段不会重跑；等待 GitHub 新任务发布。",flush=True)
        return
    if plan.get("commit")!=revision:raise RuntimeError("计划与同步代码不一致，请先运行②")
    current=subprocess.check_output(["git","-C",str(code),"rev-parse","HEAD"],text=True).strip()
    if current!=revision:raise RuntimeError("源码已经变化，请先运行②")
    requirement=code/"requirements-m1.txt"
    digest=hashlib.sha256(requirement.read_bytes()+(code/"requirements.txt").read_bytes()).hexdigest()
    cache=Path(dependency_cache) if dependency_cache is not None else Path("/content/core-ai-workbench-dependencies.sha256")
    print(f"开始执行 {plan['next_stage']}，代码 {revision[:16]}。运行中请勿重复点击。",flush=True)
    if not cache.is_file() or cache.read_text().strip()!=digest:
        print("检查并安装依赖…",flush=True)
        relay([sys.executable,"-u","-m","pip","install","--disable-pip-version-check","-q","-r",str(requirement)],code)
        cache.write_text(digest)
    relay([sys.executable,"-u",str(code/"scripts/workbench.py"),"run-next","--project",str(project),
           "--expected-stage",plan["next_stage"],"--expected-commit",revision],code)
    print("执行结束：结果已保存到 Drive，请等待研发复核。",flush=True)
