"""Train several small classical detectors on generated features."""
import argparse, json, os, pickle
import numpy as np
from common import new_run, runs_index_add, ROOT
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

p = argparse.ArgumentParser()
p.add_argument("--data_run", required=True)
args = p.parse_args()

d = np.load(os.path.join(ROOT, "runs", args.data_run, "features.npz"))
X, y = d["X"], d["y"]
Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)
models = {
    "logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    "forest": RandomForestClassifier(n_estimators=200, random_state=0),
    "boosted": GradientBoostingClassifier(random_state=0),
    "mlp": make_pipeline(StandardScaler(), MLPClassifier((64, 64), max_iter=800, random_state=0)),
}
run_id, path = new_run("train", {"data_run": args.data_run, "models": list(models)})
report = {}
for name, m in models.items():
    m.fit(Xtr, ytr)
    rep = classification_report(yva, m.predict(Xva), output_dict=True, zero_division=0)
    report[name] = {"accuracy": rep["accuracy"], "macro_f1": rep["macro avg"]["f1-score"]}
    pickle.dump(m, open(os.path.join(path, f"{name}.pkl"), "wb"))
    print(name, report[name])
json.dump(report, open(os.path.join(path, "val_report.json"), "w"), indent=2)
runs_index_add({"run_id": run_id, "kind": "train", "data_run": args.data_run, "val": report})
