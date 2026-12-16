"""Classical SQI features and train-only standardized logistic baseline."""
import numpy as np
from scipy.signal import welch

FEATURE_NAMES = ("mean_mv", "std_mv", "rms_mv", "median_abs_dev_mv", "p95_p05_mv",
                 "max_abs_mv", "median_abs_diff_mv", "flat_diff_fraction",
                 "near_extreme_fraction", "low_0_0p5_power_fraction",
                 "qrs_band_5_15_power_fraction", "high_40_100_power_fraction",
                 "mains_50_60_power_fraction", "spectral_entropy")


def sqi_features(x: np.ndarray, fs=250) -> np.ndarray:
    x = np.asarray(x,dtype=np.float64)
    if x.ndim != 1 or len(x) < fs or not np.isfinite(x).all():
        raise ValueError("SQI requires a finite window of >=1 second")
    delta = np.diff(x)
    median = np.median(x)
    abs_max = np.max(np.abs(x))
    f,p = welch(x,fs=fs,nperseg=min(512,len(x)))
    total = p.sum()
    def band(lo,hi):
        return float(p[(f>=lo)&(f<hi)].sum()/total) if total > 0 else 0.0
    dist = p[p>0]/total if total>0 else np.array([])
    entropy = float(-(dist*np.log(dist)).sum()/np.log(len(p))) if len(dist) else 0.0
    return np.asarray([x.mean(),x.std(),np.sqrt(np.mean(x*x)),np.median(np.abs(x-median)),
                       np.quantile(x,.95)-np.quantile(x,.05),abs_max,np.median(np.abs(delta)),
                       np.mean(np.abs(delta)<=0.001),
                       np.mean(np.abs(x)>=0.99*abs_max) if abs_max else 1.0,
                       band(0,.5),band(5,15),band(40,100),
                       band(49,51)+band(59,61),entropy], dtype=np.float64)


def features(signals: np.ndarray) -> np.ndarray:
    return np.stack([sqi_features(x) for x in signals])


def fit_baseline(x, y):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, class_weight="balanced", random_state=0))
    return clf.fit(features(x),y)


def export_baseline(clf) -> dict:
    scaler, logistic = clf.steps[0][1], clf.steps[1][1]
    return {"feature_names":list(FEATURE_NAMES), "mean":scaler.mean_.tolist(),
            "scale":scaler.scale_.tolist(), "coefficients":logistic.coef_.tolist(),
            "intercept":logistic.intercept_.tolist(), "class_indices":logistic.classes_.tolist(),
            "work_fs_hz":250, "window_seconds":8}
