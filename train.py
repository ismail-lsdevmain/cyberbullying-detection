"""Reproduce the revised binary cyberbullying experiment."""
import argparse, hashlib, json, re, string, time
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import sklearn
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix

LABELS = ["not_cyberbullying", "cyberbullying"]
RAW_LABELS = {"age", "ethnicity", "gender", "religion", "other_cyberbullying", *LABELS}
def clean(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    text = re.sub(r'@\w+|#\w+', '', text)
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    return ' '.join(text.split())

def load(csv):
    raw = pd.read_csv(csv)
    if not {'tweet_text','cyberbullying_type'} <= set(raw.columns):
        raise ValueError("Expected tweet_text and cyberbullying_type")
    stats = {'raw_rows':len(raw), 'raw_labels':raw.cyberbullying_type.value_counts().to_dict(),
             'sha256':hashlib.sha256(Path(csv).read_bytes()).hexdigest()}
    df = raw[['tweet_text','cyberbullying_type']].dropna().copy()
    unknown = set(df.cyberbullying_type)-RAW_LABELS
    if unknown: raise ValueError(f"Unrecognized labels: {unknown}")
    df['label'] = np.where(df.cyberbullying_type.eq(LABELS[0]), LABELS[0], LABELS[1])
    df['cleaned_text'] = df.tweet_text.map(clean)
    stats['empty_or_missing'] = len(raw)-len(df[df.cleaned_text.str.len()>0])
    df = df[df.cleaned_text.str.len()>0].copy()
    bad = df.groupby('cleaned_text').label.nunique()
    stats['conflicting_rows'] = int(df.cleaned_text.isin(bad[bad>1].index).sum())
    df = df[~df.cleaned_text.isin(bad[bad>1].index)]
    stats['duplicate_rows'] = int(df.duplicated('cleaned_text').sum())
    df = df.drop_duplicates('cleaned_text').reset_index(drop=True)
    stats['used_rows'] = len(df)
    stats['class_counts'] = df.label.value_counts().to_dict()
    stats['mean_words_raw'] = float(df.tweet_text.str.split().str.len().mean())
    stats['mean_words_cleaned'] = float(df.cleaned_text.str.split().str.len().mean())
    return df, stats

def vectorizer():
    return TfidfVectorizer(max_features=5000, ngram_range=(1,2),
                           stop_words='english', min_df=2, max_df=0.9)

def run(csv, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    df, stats = load(csv)
    Xtr,Xte,ytr,yte = train_test_split(df.cleaned_text, df.label, test_size=.2,
                                       random_state=42, stratify=df.label)
    stats.update(train_rows=len(Xtr),test_rows=len(Xte),
                 train_counts=ytr.value_counts().to_dict(),test_counts=yte.value_counts().to_dict(),
                 sklearn_version=sklearn.__version__)
    assert not set(Xtr)&set(Xte)
    models = {'Naive Bayes':MultinomialNB(), 'SVM':LinearSVC(random_state=42),
              'Logistic Regression':LogisticRegression(max_iter=1000,random_state=42),
              'Random Forest':RandomForestClassifier(n_estimators=100,random_state=42,n_jobs=6)}
    cv = StratifiedKFold(5,shuffle=True,random_state=42)
    rows = {}
    for name,model in models.items():
        print('Training',name,flush=True)
        pipe = Pipeline([('tfidf',vectorizer()),('model',model)])
        scores = cross_val_score(pipe,Xtr,ytr,cv=cv,scoring='accuracy',n_jobs=1)
        start=time.perf_counter(); pipe.fit(Xtr,ytr); elapsed=time.perf_counter()-start
        pred=pipe.predict(Xte)
        p,r,f,_ = precision_recall_fscore_support(yte,pred,average='weighted',zero_division=0)
        pm,rm,fm,_ = precision_recall_fscore_support(yte,pred,average='macro',zero_division=0)
        rows[name]={'accuracy':accuracy_score(yte,pred),'precision':p,'recall':r,'f1':f,
                    'macro_f1':fm,'cv_mean':scores.mean(),'cv_std':scores.std(),
                    'cv_scores':scores.tolist(),'fit_seconds':elapsed,
                    'confusion_matrix':confusion_matrix(yte,pred,labels=LABELS).tolist(),
                    'classification_report':classification_report(yte,pred,labels=LABELS,output_dict=True,zero_division=0)}
        if name=='Naive Bayes':
            v=pipe['tfidf']; mat=v.transform(Xtr)
            stats.update(features=mat.shape[1],train_shape=list(mat.shape),test_shape=[len(Xte),mat.shape[1]],
                         sparsity=1-mat.nnz/(mat.shape[0]*mat.shape[1]))
            # Keep Naive Bayes as the original interactive demo, regardless of comparison ranking.
            examples=["You are so stupid and ugly, nobody likes you","Great job on your presentation today!",
                      "I hate you, go kill yourself","Thanks for helping me with my homework"]
            row=rows[name]; row['examples']=[]
            for t in examples:
                z=pipe.predict([clean(t)])[0]; probs=pipe.predict_proba([clean(t)])[0]
                row['examples'].append({'text':t,'prediction':z,'model_probability':float(probs[list(pipe.classes_).index(z)])})
            model_dir=out/'models'; model_dir.mkdir(exist_ok=True)
            joblib.dump(pipe,model_dir/'naive_bayes_pipeline.joblib')
            # Generate word frequencies on training data only, using same vocabulary rules.
            from sklearn.feature_extraction.text import CountVectorizer
            count=CountVectorizer(stop_words='english',max_features=200)
            m=count.fit_transform(Xtr[ytr.eq(LABELS[1])]); counts=np.asarray(m.sum(axis=0)).ravel()
            stats['word_counts']={str(k):int(v) for k,v in zip(count.get_feature_names_out(),counts)}
        print(name,rows[name]['accuracy'],rows[name]['cv_mean'],flush=True)
        (out/'results_partial.json').write_text(json.dumps({'data':stats,'models':rows},indent=2))
    result={'data':stats,'models':rows,'demo_model':'Naive Bayes',
            'best_cv_model':max(rows,key=lambda n:rows[n]['cv_mean']),
            'best_test_model':max(rows,key=lambda n:rows[n]['accuracy']),
            'majority_baseline':max(stats['test_counts'].values())/len(yte)}
    (out/'results.json').write_text(json.dumps(result,indent=2))
    pd.DataFrame(rows).T[['accuracy','precision','recall','f1','macro_f1','cv_mean','cv_std','fit_seconds']].to_csv(out/'metrics.csv')
    (out/'models'/'metrics.json').write_text(json.dumps(result,indent=2))
    print('Complete',result['best_cv_model'],result['best_test_model'],flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('csv'); ap.add_argument('--out',default='.')
    args=ap.parse_args(); run(args.csv,args.out)
