"""Read-only H6 artifact audit, reused before the H7 frozen-model pilot."""
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.preprocessing import StandardScaler

from ..data.afdb_rhythm import load_dataset, sha256, RR_NAMES
from .rhythm import report

METHODS = ("rr_logistic", "waveform", "fusion")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def require_close(a, b):
    if isinstance(a, dict):
        if a.keys() != b.keys():
            raise ValueError("Report keys differ")
        for k in a:
            require_close(a[k], b[k])
    elif isinstance(a, (int, float)) and not isinstance(a, bool):
        if not isinstance(b, (int, float)) or not np.isclose(a,b,rtol=1e-10,atol=1e-10):
            raise ValueError(f"Report numbers differ: {a}, {b}")
    elif a != b:
        raise ValueError("Report values differ")


def scale_rr(rr, baseline):
    vals = np.asarray(rr, dtype=np.float32).copy()
    mean = np.asarray(baseline["mean"],dtype=np.float64)
    scale = np.asarray(baseline["scale"],dtype=np.float64)
    if mean.shape != (9,) or scale.shape != (9,) or not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("Invalid H6 scaler")
    # Match sklearn's float32 in-place centering and division.
    vals -= mean
    vals /= scale
    return vals


def logistic_probabilities(scaled, baseline):
    coef = np.asarray(baseline["coefficients"],dtype=float)
    bias = np.asarray(baseline["intercept"],dtype=float)
    if coef.shape != (1,9) or bias.shape != (1,) or not np.isfinite(coef).all() or not np.isfinite(bias).all():
        raise ValueError("Invalid H6 coefficients")
    return expit(scaled @ coef[0] + bias[0])


def audit_h6(config, dataset_dir, run_dir, expected_metrics_sha=None):
    dataset_dir,run_dir = Path(dataset_dir),Path(run_dir)
    x,rr,y,idx,m=load_dataset(config,dataset_dir)
    metrics=read_json(run_dir/"metrics.json"); state=read_json(run_dir/"run_manifest.json")
    h=sha256(run_dir/"metrics.json")
    if (expected_metrics_sha and h != expected_metrics_sha) or state["status"]!="complete" or metrics["status"]!="complete" or state["metrics_sha256"]!=h or metrics["identity"]!=state["identity"]:
        raise ValueError("H6 metrics/run manifest identity mismatch")
    ident=metrics["identity"]
    if (ident["config"]!=config or ident["dataset_manifest_sha256"]!=sha256(dataset_dir/"manifest.json") or ident["dataset_sha256"]!=m["data_sha256"] or metrics["threshold"]!=.5 or metrics["class_names"]!=config["class_names"]):
        raise ValueError("H6 dataset identity mismatch")
    names={"last.pt","best_waveform.pt","best_fusion.pt","history.json","predictions.json","baseline.json"}
    if set(metrics["artifact_sha256"])!=names:
        raise ValueError("Unexpected H6 artifact inventory")
    for filename,expected in metrics["artifact_sha256"].items():
        if sha256(run_dir/filename)!=expected:
            raise ValueError(f"H6 artifact hash mismatch: {filename}")
    hist=read_json(run_dir/"history.json")
    if [h["epoch"] for h in hist]!=list(range(1,config["training"]["epochs"]+1)):
        raise ValueError("Incomplete H6 history")
    for head in ("waveform","fusion"):
        if metrics["best_epochs"][head]!=max(hist,key=lambda v:v["validation"][head]["macro_f1"])["epoch"]:
            raise ValueError("Invalid validation-only checkpoint choice")
    baseline=read_json(run_dir/"baseline.json")
    if baseline["feature_names"]!=RR_NAMES:
        raise ValueError("Unexpected RR feature order")
    scl=StandardScaler().fit(rr[idx["train"]])
    if not np.allclose(scl.mean_,baseline["mean"],rtol=1e-10,atol=1e-10) or not np.allclose(scl.scale_,baseline["scale"],rtol=1e-10,atol=1e-10):
        raise ValueError("H6 scaler does not match training rows")
    pred=read_json(run_dir/"predictions.json")
    expected_rows=[m["rows"][i] for s in ("validation","test") for i in idx[s]]
    if [{k:v for k,v in p.items() if k!="afib_probability"} for p in pred]!=expected_rows or any(set(p["afib_probability"])!=set(METHODS) for p in pred):
        raise ValueError("H6 prediction rows mismatch")
    result={"metrics_sha256":h,"dataset_manifest_sha256":ident["dataset_manifest_sha256"],
            "h6_git_commit":ident["git_commit"],"best_epochs":metrics["best_epochs"],"artifact_sha256":metrics["artifact_sha256"],"splits":{}}
    for s in ("train","validation","test"):
        q=idx[s]
        rows=[m["rows"][i] for i in q]
        require_close(metrics["support"][s],{"record_groups":len(config["split_groups"][s]),"records_with_windows":len({v["record_id"] for v in rows}),
             "windows_by_class":np.bincount(y[q],minlength=2).tolist(),"rr_valid_windows":int(rr[q,-1].sum())})
        if s=="train":
            continue
        a=[v for v in pred if v["split"]==s]
        probs={h:np.asarray([v["afib_probability"][h] for v in a]) for h in METHODS}
        calc=logistic_probabilities(scale_rr(rr[q],baseline),baseline)
        diff=float(np.max(abs(calc-probs["rr_logistic"])))
        if diff>1e-5 or np.any((calc>=.5)!=(probs["rr_logistic"]>=.5)):
            raise ValueError("H6 baseline reproduction failed")
        for method,p in probs.items():
            require_close(report(y[q],p,rows),metrics["reports"][s][method])
        result["splits"][s]={"rows":len(q),"rr_logistic_max_abs_difference":diff,"report_recomputed":True}
    return x,rr,y,idx,m,metrics,baseline,pred,result
