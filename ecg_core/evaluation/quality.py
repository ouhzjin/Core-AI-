"""H1 metrics: three source quality classes and subject-level results."""
import numpy as np
from ecg_core.data.butqdb import CLASS_NAMES


def quality_metrics(y_true, y_pred) -> dict:
    true = np.asarray(y_true)
    pred = np.asarray(y_pred)
    if true.ndim != 1 or true.shape != pred.shape or not len(true):
        raise ValueError("Expected nonempty aligned class arrays")
    if not np.isin(true, [0,1,2]).all() or not np.isin(pred, [0,1,2]).all():
        raise ValueError("Unknown quality label")
    cm = np.zeros((3,3), dtype=int)
    np.add.at(cm,(true.astype(int),pred.astype(int)),1)
    scores = []
    def ratio(a,b): return float(a/b) if b else None
    for i,name in enumerate(CLASS_NAMES):
        tp = cm[i,i]
        support = int(cm[i].sum())
        predicted = int(cm[:,i].sum())
        scores.append({"label":i+1, "name":name, "support":support, "precision":ratio(tp,predicted),
                       "recall":ratio(tp,support), "f1":ratio(2*tp,support+predicted)})
    # Mean over reference-present classes only; absence is explicit.
    f1s = [s["f1"] for s in scores if s["support"]]
    return {"windows":int(len(true)), "accuracy":float(np.mean(true==pred)),
            "macro_f1_reference_present":float(np.mean(f1s)),
            "macro_f1_all_3":float(np.mean(f1s)) if len(f1s)==3 else None,
            "missing_reference_classes":[s["label"] for s in scores if not s["support"]],
            "confusion_matrix":cm.tolist(), "per_class":scores,
            "poor_as_class1_or_2_rate":ratio(int(cm[2,:2].sum()),int(cm[2].sum())),
            "class1_or_2_as_poor_rate":ratio(int(cm[:2,2].sum()),int(cm[:2,:].sum()))}


def by_subject(y_true, y_pred, rows: list[dict]) -> dict:
    if len(y_true) != len(rows) or len(y_pred) != len(rows):
        raise ValueError("Row length mismatch")
    groups = np.array([r["patient_group"] for r in rows])
    return {str(g): quality_metrics(np.asarray(y_true)[groups==g], np.asarray(y_pred)[groups==g])
            for g in sorted(set(groups))}
