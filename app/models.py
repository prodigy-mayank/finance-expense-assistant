from pathlib import Path
import joblib
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
def features(df):
    # No label, injected flag, transaction ID or category is included.
    dt=pd.to_datetime(df['occurred_at'])
    return np.column_stack([np.log1p(df['amount'].astype(float)),
                            np.sin(2*np.pi*dt.dt.hour/24),
                            np.cos(2*np.pi*dt.dt.hour/24)])

class Models:
    def __init__(self, directory=None):
        self.directory=Path(directory or ROOT/'artifacts')
        # Only load artifacts you generated/trust: joblib is executable serialization.
        self.classifier=joblib.load(self.directory/'classifier.joblib')
        self.anomaly=joblib.load(self.directory/'anomaly.joblib')
        self.threshold=joblib.load(self.directory/'threshold.joblib')
    def assess(self, expense):
        probs=self.classifier.predict_proba([expense.description])[0]
        label=str(self.classifier.classes_[np.argmax(probs)])
        score=float(-self.anomaly.score_samples(features(pd.DataFrame([expense.model_dump()])))[0])
        return {'category':label,'classifier_probability':round(float(max(probs)),4),
                'classification_needs_review':bool(max(probs)<.55),
                'anomaly_score':round(score,6),'threshold':float(self.threshold),
                'statistical_anomaly':bool(score>self.threshold),
                'anomaly_interpretation':'Statistical rarity under synthetic baseline; not proof of fraud.'}
