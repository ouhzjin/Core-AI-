"""H3 native lead-II research pilot; frozen source, validation-only selection."""
import argparse
import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy

from ecg_core.data.butqdb import hash_file, write_json
from ecg_core.data.ludb_training import CLASSES, load_source, prepare_arrays
from ecg_core.evaluation.delineation import evaluate, select_threshold


def utc():
    return datetime.now(timezone.utc).isoformat()


def train(cfg, data_dir, run_dir, commit):
    import torch
    from ecg_core.models.delineation import DelineationNet, masked_loss
    if (cfg["source_fs_hz"], cfg["source_samples"]) != (500, 5000):
        raise ValueError("H3 pilot requires native LUDB 500 Hz x 5000")
    signals, records = load_source(data_dir, cfg)
    subsets = prepare_arrays(signals, records, cfg)
    out = Path(run_dir)
    out.mkdir(parents=True, exist_ok=False)
    identity = dict(config=cfg, git_commit=commit, source_run_id=cfg["source_run_id"],
                    source_split_sha256=cfg["source_split_sha256"],
                    versions=dict(python=platform.python_version(), numpy=np.__version__,
                                  scipy=scipy.__version__, torch=str(torch.__version__)),
                    device="cpu", auto_confirm_allowed=False)
    state = dict(identity=identity, status="running", started_utc=utc())
    write_json(out/"run_manifest.json", state)
    try:
        torch.set_num_threads(max(1, min(cfg["cpu_threads"], os.cpu_count() or 1)))
        torch.manual_seed(cfg["seed"])
        torch.use_deterministic_algorithms(True)
        rng = np.random.default_rng(cfg["seed"])
        model = DelineationNet()
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"])
        tensors = {s: tuple(torch.from_numpy(sub[k]) for k in ("x", "y", "mask"))
                   for s, sub in subsets.items()}
        x, y, m = tensors["train"]
        pos = (y*m).sum((0, 2))
        neg = ((1-y)*m).sum((0, 2))
        if (pos <= 0).any():
            raise ValueError("No positives in a training class")
        weights = (neg/pos).clamp(1, cfg["max_positive_weight"])
        batch = cfg["batch_size"]
        peak_weight = cfg["peak_loss_weight"]

        def predict(split):
            model.eval()
            xx, yy, mm = tensors[split]
            with torch.inference_mode():
                logits = torch.cat([model(xx[i:i+batch]) for i in range(0, len(xx), batch)])
                loss = float(masked_loss(logits, yy, mm, weights, peak_weight))
                probs = logits.sigmoid().numpy()
            if not np.isfinite(loss) or not np.isfinite(probs).all():
                raise ValueError("Nonfinite evaluation")
            return loss, probs

        def checkpoint(filename, epoch):
            tmp = out/(filename+".tmp")
            torch.save(dict(epoch=epoch, model_state=model.state_dict(), config=cfg,
                            source_split_sha256=cfg["source_split_sha256"]), tmp)
            tmp.replace(out/filename)

        best_loss, best_epoch, history = float("inf"), None, []
        for epoch in range(1, cfg["epochs"]+1):
            model.train()
            losses = []
            for ii in np.array_split(rng.permutation(len(x)), int(np.ceil(len(x)/batch))):
                opt.zero_grad(set_to_none=True)
                logits = model(x[ii])
                loss = masked_loss(logits, y[ii], m[ii], weights, peak_weight)
                if not bool(torch.isfinite(loss)):
                    raise ValueError("Nonfinite training loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
                opt.step()
                losses.append(float(loss.detach()))
            val_loss, _ = predict("validation")
            if val_loss < best_loss:
                best_loss, best_epoch = val_loss, epoch
                checkpoint("best.pt", epoch)
            checkpoint("last.pt", epoch)
            row = dict(epoch=epoch, train_batch_mean_loss=float(np.mean(losses)), validation_loss=val_loss)
            history.append(row)
            write_json(out/"history.json", history)
            print(f"H3 epoch {epoch}/{cfg['epochs']} train={row['train_batch_mean_loss']:.5f} val={val_loss:.5f}", flush=True)

        ck = torch.load(out/"best.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model_state"])
        if ck["epoch"] != best_epoch or ck["config"] != cfg:
            raise ValueError("Checkpoint identity mismatch")
        _, val_probs = predict("validation")
        val = subsets["validation"]
        trials = []
        for threshold in cfg["thresholds"]:
            report, _ = evaluate(val["records"], val["y"], val["mask"], val_probs, threshold, cfg)
            trials.append(dict(threshold=threshold, macro_f1=report["macro_f1"],
                               per_class={k: v["f1"] for k, v in report["per_class"].items()}))
        chosen = select_threshold(trials)
        selection = dict(best_epoch=best_epoch, criterion="min validation masked loss; earliest tie",
                         best_validation_loss=best_loss, threshold=chosen,
                         threshold_criterion="max validation macro-F1; closest to 0.5 then lower",
                         validation_trials=trials, test_used_for_selection=False)
        write_json(out/"selection.json", selection)
        # Test forward exactly once, only after the validation choice is frozen.
        test_loss, test_probs = predict("test")
        reports, predictions = {}, {}
        for split, probs in (("validation", val_probs), ("test", test_probs)):
            sub = subsets[split]
            reports[split], predictions[split] = evaluate(sub["records"], sub["y"], sub["mask"], probs,
                                                         chosen, cfg, include_details=True)
            reports[split]["excluded"] = sub["excluded"]
        accounting = {s: dict(eligible_records=len(sub["records"]), excluded=sub["excluded"],
                              references={w: sum(a["wave"] == w for r in sub["records"] for a in r["waves"])
                                          for w in CLASSES},
                              supervised_samples_by_wave={w: int(sub["mask"][:, k].sum())
                                                          for k, w in enumerate(CLASSES)},
                              positive_span_samples_by_wave={w: int(sub["y"][:, k].sum())
                                                             for k, w in enumerate(CLASSES)})
                      for s, sub in subsets.items()}
        write_json(out/"predictions.json", dict(identity=identity, selection=selection,
                                               coordinate_system="native_500_hz_source_samples",
                                               splits=predictions, requires_review=True, auto_confirm_allowed=False))
        artifacts = ("best.pt", "last.pt", "history.json", "selection.json", "predictions.json")
        metrics = dict(status="complete", identity=identity, selection=selection,
                       train_positive_weights=weights.tolist(), parameter_count=sum(p.numel() for p in model.parameters()),
                       accounting=accounting, test_masked_loss=test_loss, reports=reports,
                       artifact_sha256={f: hash_file(out/f) for f in artifacts},
                       limitations=["Reference-scoped proxy negatives; unknown predictions are separately counted",
                                    "Single 10s static lead II per source subject; not Holter/wearable validation",
                                    "No PR/QT clinical measurement, diagnosis, auto confirmation or deployment",
                                    "Threshold/checkpoint chosen only from validation; held-out test now exposed"])
        write_json(out/"metrics.json", metrics)
        state.update(status="complete", completed_utc=utc(), metrics_sha256=hash_file(out/"metrics.json"))
        write_json(out/"run_manifest.json", state)
        print("H3_TRAIN_READY_FOR_REVIEW", out, flush=True)
        print("Best epoch / threshold:", best_epoch, chosen, flush=True)
        for w, v in reports["test"]["per_class"].items():
            print(w, "F1:", v["f1"], "landmark MAE (ms):",
                  {k: e["mae"] for k, e in v["landmark_error_ms"].items()},
                  "unknown candidates:", v["unassessed_predictions"], flush=True)
        return metrics
    except Exception as exc:
        state.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        write_json(out/"run_manifest.json", state)
        raise


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--run-dir", required=True)
    a = p.parse_args()
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    train(cfg, a.data_dir, a.run_dir, commit)


if __name__ == "__main__":
    main()
