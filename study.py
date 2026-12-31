"""Aggregate-only comparison of five recorded diagnostic groups in a fixed workbook."""
import argparse
import json
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LABELS = ["CN", "SMC", "EMCI", "LMCI", "AD"]
STRUCTURE = ["Age", "Ventricles", "Hippocampus", "WholeBrain", "Entorhinal", "Fusiform",
             "MidTemp", "Intra cranial volume"]
COGNITION = ["CDRSB", "ADAS11", "ADAS13", "MMSE", "RAVLT_immediate", "RAVLT_learning",
             "RAVLT_forgetting", "RAVLT_perc_forgetting"]
FILE = Path("CSI_7_MAL_2324_CW_resit_data.xlsx")


def join(tables):
    combined = None
    for frame in tables:
        if frame.RID.isna().any() or not frame.RID.is_unique:
            raise ValueError("Expected one row per participant per sheet")
        table = frame.set_index("RID")
        if not table.Test_data.isin([0,1]).all():
            raise ValueError("Unknown partition")
        if combined is None:
            combined = table
        else:
            if not table.Test_data.sort_index().equals(combined.Test_data.sort_index()):
                raise ValueError("Participant sets or partition flags disagree")
            combined = combined.join(table.drop(columns="Test_data"), validate="one_to_one")
    if not combined.Diagnosis.isin(LABELS).all():
        raise ValueError("Missing or unexpected target")
    return combined


def read(path):
    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        frames = []
        for sheet, n, fields in [("Diagnosis target",3,["Diagnosis"]),
                                 ("Data",16,STRUCTURE), ("Cognitive score",10,COGNITION)]:
            rows = book[sheet].iter_rows(values_only=True,max_col=n)
            frame = pd.DataFrame(rows_from(rows), columns=None)
            frames.append(frame[["RID","Test_data",*fields]])
        return join(frames)
    finally:
        book.close()


def rows_from(rows):
    columns = next(rows)
    for row in rows:
        if any(v is not None for v in row):
            yield dict(zip(columns,row,strict=True))


def pipeline(c):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=c, class_weight="balanced", max_iter=2000))


def stats(y, prediction):
    cm = confusion_matrix(y, prediction, labels=LABELS)
    return dict(accuracy=round(accuracy_score(y,prediction),4),
                balanced_accuracy=round(balanced_accuracy_score(y,prediction),4),
                macro_f1=round(f1_score(y,prediction,average="macro",zero_division=0),4),
                recall=dict(zip(LABELS,(cm.diagonal()/cm.sum(axis=1)).round(4).tolist())),
                confusion=cm.tolist())


def paired_change(target, structural, cognitive, draws=5000, seed=47):
    """Compare fixed predictions on identical participants, preserving group sizes."""
    truth, before, after = map(np.asarray, (target, structural, cognitive))
    if truth.ndim != 1 or truth.shape != before.shape or truth.shape != after.shape:
        raise ValueError("Predictions must align with the evaluation participants")
    if set(truth) != set(LABELS) or (set(before) | set(after)) - set(LABELS):
        raise ValueError("Unexpected or missing groups")
    delta = (after == truth).astype(int) - (before == truth).astype(int)
    rng = np.random.default_rng(seed)
    changes = []
    groups = {}
    for label in LABELS:
        sample = delta[truth == label]
        # Sampling the paired differences is equivalent to sampling participant indices.
        changes.append(rng.choice(sample, size=(draws, len(sample))).mean(axis=1))
        groups[label] = dict(n=len(sample), gained=int((sample > 0).sum()),
                             lost=int((sample < 0).sum()), recall_change=round(float(sample.mean()), 4))
    boot = np.mean(changes, axis=0)
    return dict(groups=groups, gained=int((delta > 0).sum()), lost=int((delta < 0).sum()),
                balanced_accuracy_change=round(float(np.mean([delta[truth == k].mean() for k in LABELS])), 4),
                interval_95=np.quantile(boot, [.025, .975]).round(4).tolist(),
                draws=draws, seed=seed)


def evaluate(frame):
    train, test = frame[frame.Test_data==0], frame[frame.Test_data==1]
    y, target = train.Diagnosis, test.Diagnosis
    if set(y)!=set(LABELS) or set(target)!=set(LABELS):
        raise ValueError("Expected all groups in both partitions")
    baseline = DummyClassifier(strategy="most_frequent").fit(train[["Age"]],y)
    results = {"majority":stats(target,baseline.predict(test[["Age"]]))}
    folds = StratifiedKFold(n_splits=5,shuffle=True,random_state=47)
    predictions = {}
    for name,fields in (("structural",STRUCTURE), ("with_cognition",STRUCTURE+COGNITION)):
        x = train[fields].apply(pd.to_numeric,errors="raise")
        grid = {c:float(cross_val_score(pipeline(c),x,y,scoring="balanced_accuracy",
                                        cv=folds,error_score="raise",n_jobs=1).mean())
                for c in (.01,.1,1.,10.)}
        best = max(grid,key=grid.get)
        model = pipeline(best).fit(x,y)
        predictions[name] = model.predict(test[fields])
        results[name] = dict(C=best,train_cv={str(k):round(v,4) for k,v in grid.items()},
                             **stats(target,predictions[name]))
    return dict(training=len(train),evaluation=len(test),labels=LABELS,results=results,
                paired_change=paired_change(target, predictions["structural"], predictions["with_cognition"]))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook",type=Path,default=FILE)
    args=parser.parse_args()
    report=evaluate(read(args.workbook))
    Path("results.json").write_text(json.dumps(report,indent=2)+"\n")
    for name, result in report["results"].items():
        print(name, result["accuracy"], result["balanced_accuracy"], result["macro_f1"])
