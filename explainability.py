import numpy as np
import pandas as pd
import shap

def explain_prediction(model, input_df, background_df, max_background_rows=40):
    if input_df.empty or background_df.empty: raise ValueError("Input/background data cannot be empty.")
    background = background_df[input_df.columns].sample(
        n=min(max_background_rows, len(background_df)), random_state=42)
    predict_fn = lambda data: model.predict_proba(pd.DataFrame(data, columns=input_df.columns))[:, 1]
    explainer = shap.Explainer(predict_fn, background, algorithm="permutation")
    explanation = explainer(input_df, max_evals=max(2 * len(input_df.columns) + 1, 100))
    vals = np.asarray(explanation.values)
    impacts = vals[0] if vals.ndim == 2 else vals.reshape(-1, vals.shape[-1])[0]
    ranking = pd.DataFrame({"Feature":input_df.columns,"SHAP Value":impacts,
        "Absolute Impact":np.abs(impacts),"Feature Value":input_df.iloc[0].to_numpy()})
    ranking = ranking.sort_values("Absolute Impact", ascending=False)
    return {"explainer":explainer,"explanation":explanation,"ranking":ranking}
