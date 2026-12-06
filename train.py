import argparse
import json
import os
import tempfile
import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from config import FEATURES, TARGET, get_mlflow_tracking_uri, get_storage_config
from storage import upload_file

def make_sample_data(n=1200, random_state=42):
    rng=np.random.default_rng(random_state)
    a=np.clip(rng.normal(72,12,n),25,100); e=np.clip(rng.normal(68,15,n),10,100)
    at=np.clip(rng.normal(82,10,n),40,100); p=rng.poisson(2.5,n).clip(0,10)
    i=np.clip(rng.normal(70,14,n),10,100)
    z=.035*(a-60)+.03*(e-55)+.025*(at-75)+.18*p+.025*(i-60)+rng.normal(0,1,n)
    prob=1/(1+np.exp(-z))
    return pd.DataFrame({"academic_score":a,"entrance_score":e,"attendance":at,
        "projects_completed":p,"interview_score":i,"admitted":rng.binomial(1,prob)})

def load_training_data(path=None):
    df=pd.read_csv(path) if path else make_sample_data()
    required=FEATURES+[TARGET]
    missing=[c for c in required if c not in df]
    if missing: raise ValueError(f"Missing training columns: {missing}")
    df=df[required].apply(pd.to_numeric,errors="coerce").dropna(subset=[TARGET])
    if not set(df[TARGET].unique()).issubset({0,1}): raise ValueError("admitted must contain only 0 and 1.")
    return df

def train(data_path=None, experiment_name="student-admission-classification"):
    df=load_training_data(data_path); X=df[FEATURES]; y=df[TARGET].astype(int)
    if y.nunique()<2: raise ValueError("Training data must contain both target classes.")
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    model=Pipeline([("imputer",SimpleImputer(strategy="median")),
                    ("scaler",StandardScaler()),
                    ("classifier",LogisticRegression(max_iter=1000,class_weight="balanced",random_state=42))])
    model.fit(Xtr,ytr); pred=model.predict(Xte); proba=model.predict_proba(Xte)[:,1]
    metrics={"accuracy":float(accuracy_score(yte,pred)),
        "precision":float(precision_score(yte,pred,zero_division=0)),
        "recall":float(recall_score(yte,pred,zero_division=0)),
        "f1":float(f1_score(yte,pred,zero_division=0)),
        "roc_auc":float(roc_auc_score(yte,proba))}
    uri=get_mlflow_tracking_uri()
    if uri: mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run() as run:
        mlflow.log_params({"estimator":"LogisticRegression","test_size":.2,"features":",".join(FEATURES)})
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(sk_model=model,artifact_path="model",
            registered_model_name="StudentAdmissionModel")
        with tempfile.TemporaryDirectory() as d:
            mp=os.path.join(d,"model.joblib"); bp=os.path.join(d,"background.csv")
            meta=os.path.join(d,"metadata.json")
            joblib.dump(model,mp)
            Xtr.sample(min(200,len(Xtr)),random_state=42).to_csv(bp,index=False)
            with open(meta,"w") as f: json.dump({"metrics":metrics,"features":FEATURES,"run_id":run.info.run_id},f,indent=2)
            c=get_storage_config()
            upload_file(mp,c["model_key"]); upload_file(bp,c["background_key"])
            upload_file(meta,"models/metadata.json")
    return metrics

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",default=None)
    parser.add_argument("--experiment",default="student-admission-classification")
    args=parser.parse_args()
    print(json.dumps(train(args.data,args.experiment),indent=2))
