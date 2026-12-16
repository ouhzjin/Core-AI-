"""Traditional morphology/RR feature logistic comparator; fit only on train."""
import numpy as np


def features(wave,rr):
    wave=np.asarray(wave,dtype=np.float64);rr=np.asarray(rr,dtype=np.float64)
    if wave.ndim!=2 or wave.shape[1]!=200 or rr.shape!=(len(wave),8):
        raise ValueError("Invalid beat feature shapes")
    if not np.isfinite(wave).all() or not np.isfinite(rr).all():
        raise ValueError("Nonfinite beat feature")
    pooled=wave.reshape(len(wave),40,5).mean(axis=2)
    morphology=np.column_stack((wave.min(axis=1),wave.max(axis=1),wave.std(axis=1),
                                np.sqrt(np.mean(np.diff(wave,axis=1)**2,axis=1))))
    return np.column_stack((pooled,morphology,rr))


def fit_baseline(x,rr,y,seed):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    return make_pipeline(StandardScaler(),LogisticRegression(max_iter=500,class_weight="balanced",random_state=seed)).fit(features(x,rr),y)


def baseline_probabilities(model,x,rr,classes=6):
    p=np.zeros((len(x),classes),dtype=np.float64)
    p[:,model.classes_.astype(int)]=model.predict_proba(features(x,rr))
    return p


def export_baseline(model):
    a,b=model.steps
    return {"scaler_mean":a[1].mean_.tolist(),"scaler_scale":a[1].scale_.tolist(),
            "coefficients":b[1].coef_.tolist(),"intercept":b[1].intercept_.tolist(),
            "class_indices":b[1].classes_.tolist()}
