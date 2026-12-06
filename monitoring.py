import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

PSI_LOW, PSI_HIGH, KS_ALPHA = 0.10, 0.25, 0.05

def _clean(x):
    s = pd.to_numeric(pd.Series(x), errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    return s.to_numpy(dtype=float)

def calculate_psi(reference, current, bins=10):
    ref, cur = _clean(reference), _clean(current)
    if not len(ref) or not len(cur): return float("nan")
    if np.unique(ref).size == 1:
        return 0.0 if np.unique(cur).size == 1 and cur[0] == ref[0] else float("inf")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, max(2, bins) + 1)))
    if len(edges) < 2: return float("nan")
    edges[0], edges[-1] = -np.inf, np.inf
    a, b = np.histogram(ref, edges)[0].astype(float), np.histogram(cur, edges)[0].astype(float)
    eps = 1e-6
    a = (a + eps) / (a.sum() + eps * len(a))
    b = (b + eps) / (b.sum() + eps * len(b))
    return float(np.sum((b-a) * np.log(b/a)))

def drift_status(psi):
    if pd.isna(psi): return "Not Available"
    if psi < PSI_LOW: return "Low Drift"
    if psi <= PSI_HIGH: return "Moderate Drift"
    return "High Drift"

def calculate_ks(reference, current):
    a, b = _clean(reference), _clean(current)
    if not len(a) or not len(b): return float("nan"), float("nan")
    r = ks_2samp(a, b, alternative="two-sided", method="auto")
    return float(r.statistic), float(r.pvalue)

def ks_status(p_value, alpha=KS_ALPHA):
    if pd.isna(p_value): return "Not Available"
    return "Distribution Changed" if p_value < alpha else "No Significant Change"

def calculate_feature_drift(reference_df, current_df, features=None, bins=10):
    features = features or [c for c in reference_df.columns if c in current_df.columns]
    rows = []
    for f in features:
        if f not in reference_df or f not in current_df: continue
        a, b = pd.to_numeric(reference_df[f], errors="coerce"), pd.to_numeric(current_df[f], errors="coerce")
        psi = calculate_psi(a, b, bins)
        ks, p = calculate_ks(a, b)
        rows.append({"Feature": f, "Reference Count": int(a.count()), "Current Count": int(b.count()),
            "Reference Mean": a.mean(), "Current Mean": b.mean(), "PSI": psi,
            "PSI Status": drift_status(psi), "KS Statistic": ks, "KS P-Value": p, "KS Status": ks_status(p)})
    return pd.DataFrame(rows)

def get_overall_drift_status(report):
    if report.empty: return "Not Available"
    s = report["PSI Status"]
    if (s == "High Drift").any(): return "High Drift"
    if (s == "Moderate Drift").any(): return "Moderate Drift"
    if (s == "Low Drift").any(): return "Low Drift"
    return "Not Available"

def generate_monitoring_summary(report):
    if report.empty:
        return {"overall_status":"Not Available","total_features":0,"high_drift_features":0,
                "moderate_drift_features":0,"low_drift_features":0}
    s = report["PSI Status"]
    return {"overall_status":get_overall_drift_status(report),"total_features":len(report),
            "high_drift_features":int((s=="High Drift").sum()),
            "moderate_drift_features":int((s=="Moderate Drift").sum()),
            "low_drift_features":int((s=="Low Drift").sum())}

def validate_input_data(df, required_features):
    missing = [c for c in required_features if c not in df.columns]
    if missing: return {"valid":False,"message":f"Missing columns: {missing}"}
    x = df[required_features].apply(pd.to_numeric, errors="coerce")
    if x.isna().any().any(): return {"valid":False,"message":"Missing or non-numeric values found."}
    if not np.isfinite(x.to_numpy(dtype=float)).all(): return {"valid":False,"message":"Infinite values found."}
    return {"valid":True,"message":"Input data is valid."}
