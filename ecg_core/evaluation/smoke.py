"""M0: stream a few public source windows, run XQRS and write research QA artifacts."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version, PackageNotFoundError
import json
from pathlib import Path
import subprocess
import sys
import time
import uuid

from ecg_core.data.wfdb_io import load_mitdb_window
from .qrs import detect_xqrs, match_beats, summarize


def _versions() -> dict:
    info = {}
    for pkg in ("ecg-core-ai", "numpy", "scipy", "wfdb", "matplotlib", "torch"):
        try:
            info[pkg] = version(pkg)
        except PackageNotFoundError:
            info[pkg] = None
    return info


def git_revision(repo: Path) -> str | None:
    try:
        return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run_smoke(config: dict, output_root: Path, revision: str | None = None) -> tuple[Path, dict]:
    if config["purpose"] != "infrastructure_smoke_only" or config["dataset"] != "mitdb":
        raise ValueError("This runner is limited to the explicitly selected public pilot")
    if config["version"] != "1.0.0" or config["pn_dir"] != "mitdb/1.0.0":
        raise ValueError("Source version mismatch")
    ids = config["record_ids"]
    if len(ids) > 4 or len(set(ids)) != len(ids) or not 0 < config["seconds_per_record"] <= 300:
        raise ValueError("M0 budget: at most four distinct windows, 300 seconds each")
    run_id = "m0_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_"+uuid.uuid4().hex[:8]
    out = Path(output_root)/run_id
    out.mkdir(parents=True, exist_ok=False)
    report = {
        "run_id": run_id, "status": "running", "purpose": config["purpose"],
        "warning": "Infrastructure only; selected windows are not independent validation or clinical evidence.",
        "dataset_url": "https://physionet.org/content/mitdb/1.0.0/",
        "retrieval_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": revision, "python": sys.version, "packages": _versions(),
        "config": config, "records": [], "errors": []
    }
    totals = Counter()
    for rid in ids:
        try:
            started = time.perf_counter()
            w = load_mitdb_window(rid, config["seconds_per_record"], config["lead_index"])
            pred = detect_xqrs(w.signal_mv[0], w.fs, w.start_sample)
            ref = [beat.sample for beat in w.beats]
            match = match_beats(ref, pred, w.fs, config["tolerance_ms"])
            row = {
                "record_id": rid, "patient_group": w.patient_group,
                "source_fs_hz": w.fs, "lead": w.lead_names[0], "original_unit": w.original_units[0],
                "source_start": w.start_sample, "source_end_exclusive": w.end_sample,
                "reference_beats": len(ref), "detected_beats": len(pred),
                "source_label_counts": dict(Counter(b.source_symbol for b in w.beats)),
                "internal_label_counts": dict(Counter(b.label for b in w.beats)),
                "ignored_annotation_counts": w.ignored_annotations,
                **summarize(match, w.fs), "elapsed_seconds": time.perf_counter()-started
            }
            report["records"].append(row)
            totals.update({k:row[k] for k in ("tp","fp","fn")})
            # Plot only the first 8 seconds of the first successful public window.
            if len(report["records"]) == 1:
                import matplotlib.pyplot as plt
                import numpy as np
                n = min(round(8*w.fs), w.signal_mv.shape[-1])
                t = np.arange(n)/w.fs
                fig, ax = plt.subplots(figsize=(13, 3))
                ax.plot(t, w.signal_mv[0,:n], lw=0.9, color="#244e65", label="Public source ECG")
                for samples, color, marker, title in [(ref,"#16794d","o","Reference QRS"),(pred,"#bd682c","x","XQRS")]:
                    local = np.asarray(samples,dtype=int)-w.start_sample
                    local = local[(local>=0)&(local<n)]
                    ax.scatter(local/w.fs,w.signal_mv[0,local],s=24,marker=marker,color=color,label=title)
                ax.set(xlabel="Seconds from window start", ylabel="mV", title=f"MIT-BIH {rid}, {w.lead_names[0]} — smoke test only")
                ax.grid(alpha=.18); ax.legend(loc="upper right"); fig.tight_layout()
                fig.savefig(out/"public_qrs_smoke.png", dpi=150); plt.close(fig)
        except Exception as exc:
            report["errors"].append({"record_id":rid, "error":f"{type(exc).__name__}: {exc}"})
    a,b,c = (totals[k] for k in ("tp","fp","fn"))
    report["aggregate"] = {"tp":a,"fp":b,"fn":c,
                           "sensitivity":a/(a+c) if a+c else None,
                           "ppv":a/(a+b) if a+b else None,
                           "f1":2*a/(2*a+b+c) if 2*a+b+c else None}
    report["status"] = "passed" if not report["errors"] and len(report["records"]) == len(ids) and (a+c)>0 else "failed"
    (out/"smoke_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    return out, report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    args = p.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    out, report = run_smoke(config, args.output_root, git_revision(args.config.parent.parent))
    print(json.dumps({"status":report["status"],"out":str(out),"aggregate":report["aggregate"],
                      "errors":report["errors"]}, ensure_ascii=False, indent=2))
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
