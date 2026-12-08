import json,re
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import classification_report,confusion_matrix,precision_recall_fscore_support,average_precision_score
from sklearn.ensemble import IsolationForest
from app.models import features
ROOT=Path(__file__).resolve().parents[1]

def normalize(text):
    return re.sub(r'\s+',' ',re.sub(r'\d+',' NUM ',str(text).lower())).strip()

def train():
    out=ROOT/'artifacts';out.mkdir(exist_ok=True)
    data=pd.read_csv(ROOT/'data/public_transactions.csv')
    # A categorizer for positive spending, not transfers or income.
    excluded=['Salary','Income & Deposits','Internal Transfer','Investments & Savings Transfer','ATM & Cash']
    data=data[~data.category.isin(excluded)].copy()
    data['group']=data.text.map(normalize)
    conflicts=data.groupby('group').category.nunique()
    data=data[~data.group.isin(conflicts[conflicts>1].index)].drop_duplicates(['group','category'])
    ti,vi=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=42).split(data,groups=data.group))
    tr,te=data.iloc[ti],data.iloc[vi]
    assert set(tr.group).isdisjoint(set(te.group))
    assert set(te.category)<=set(tr.category), 'Unseen target classes in holdout; revise split'
    clf=Pipeline([('tfidf',TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=1,max_features=30000)),
                  ('classifier',LogisticRegression(max_iter=1000,class_weight='balanced',C=5))])
    clf.fit(tr.text,tr.category);pred=clf.predict(te.text)
    joblib.dump(clf,out/'classifier.joblib')
    tr[['text','category','group']].to_csv(ROOT/'data/classifier_train.csv',index=False)
    te[['text','category','group']].to_csv(ROOT/'data/classifier_test.csv',index=False)
    synthetic=pd.read_csv(ROOT/'data/synthetic_transactions.csv.gz')
    n=len(synthetic);train=synthetic.iloc[:int(n*.6)];val=synthetic.iloc[int(n*.6):int(n*.8)];test=synthetic.iloc[int(n*.8):]
    # A clean synthetic historical baseline is known by construction. In real data this is NOT guaranteed.
    model=IsolationForest(n_estimators=100,max_samples=256,random_state=42,n_jobs=1)
    model.fit(features(train[train.is_injected_anomaly==0]))
    threshold=float(np.quantile(-model.score_samples(features(val[val.is_injected_anomaly==0])),.99))
    scores=-model.score_samples(features(test));flags=scores>threshold
    precision,recall,f1,_=precision_recall_fscore_support(test.is_injected_anomaly,flags,average='binary',zero_division=0)
    joblib.dump(model,out/'anomaly.joblib');joblib.dump(threshold,out/'threshold.joblib')
    report={'classification':{'origin':'public synthetic dataset; normalized-description grouped holdout; no hyperparameter search',
       'train_rows':len(tr),'test_rows':len(te),'excluded_categories':excluded,
       'report':classification_report(te.category,pred,output_dict=True,zero_division=0),
       'labels':clf.classes_.tolist(),'confusion_matrix':confusion_matrix(te.category,pred,labels=clf.classes_).tolist()},
       'anomaly':{'origin':'generated synthetic only; injected large nighttime transactions; easy known mechanism',
       'rows':n,'train_rows':len(train),'validation_rows':len(val),'test_rows':len(test),
       'threshold_source':'99th percentile of normal validation scores; never test labels',
       'threshold':threshold,'precision':float(precision),'recall':float(recall),'f1':float(f1),
       'average_precision':float(average_precision_score(test.is_injected_anomaly,scores)),
       'test_injected_count':int(test.is_injected_anomaly.sum())},
       'limitations':['No real-world fraud benchmark','Template and merchant overlap may inflate public holdout metrics',
       'Classifier probabilities are not calibrated','Anomaly baseline uses amount and hour only',
       'Synthetic anomaly categories are not public classification labels; no category feature enters anomaly model']}
    (out/'metrics.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({'classification_macro_f1':report['classification']['report']['macro avg']['f1-score'],
                      'classification_test_rows':len(te),'anomaly':report['anomaly']},indent=2))
if __name__=='__main__':train()
