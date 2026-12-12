"""Run the original sklearn MLP protocol in a Python that has sklearn.

This separate process avoids installing packages or mixing conda runtimes.
"""
import argparse
from pathlib import Path
import platform

import joblib
import numpy as np
import sklearn
from sklearn.metrics import f1_score, average_precision_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from legacy_noise_metrics import metrics, threshold_by_f1, read, write, sha256


def run(directory):
    protocol = read(directory/"protocol.json")
    with np.load(directory/"feature_cache.npz", allow_pickle=False) as data:
        rows, training = [], []
        for dim, columns in ((5,[0,1,5,6,7]), (8,list(range(8)))):
            model_id = f"{dim}d_mlp"
            model = make_pipeline(StandardScaler(), MLPClassifier(
                hidden_layer_sizes=(32,16) if dim==5 else (48,24), activation="relu",
                solver="adam", max_iter=350, learning_rate_init=.003, batch_size=128, random_state=37))
            model.fit(data["X_train"][:,columns], data["y_train"].astype(int))
            val_scores = model.predict_proba(data["X_val"][:,columns])[:,1]
            threshold = threshold_by_f1(data["y_val"],val_scores)
            # Independently reproduce the original candidate-by-candidate sklearn rule.
            candidates = np.unique(np.r_[0.,.5,1.,val_scores.astype(float)])
            sklearn_f1 = np.array([f1_score(data["y_val"], val_scores>=t, zero_division=0) for t in candidates])
            assert threshold == candidates[np.argmax(sklearn_f1)]
            path = directory/"runs"/model_id
            path.mkdir(parents=True,exist_ok=False)
            joblib.dump(model,path/"model.joblib")
            scores_all=[]
            for sigma, features in zip(protocol["sigmas"],data["test_bank"]):
                scores=model.predict_proba(features[:,columns])[:,1]
                row={"model":model_id,"sigma":sigma,"threshold":threshold,
                     "train_samples":len(data["y_train"]),"test_samples":len(data["y_test"]),
                     **metrics(data["y_test"],scores,threshold)}
                assert abs(row["f1"]-f1_score(data["y_test"],scores>=threshold))<1e-12
                assert abs(row["pr_auc"]-average_precision_score(data["y_test"],scores))<1e-12
                rows.append(row)
                scores_all.append(scores)
            np.savez_compressed(path/"predictions.npz",val_scores=val_scores,val_labels=data["y_val"],
                                test_scores=np.stack(scores_all),test_labels=data["y_test"],sigmas=protocol["sigmas"])
            restored=joblib.load(path/"model.joblib")
            for features,scores in zip(data["test_bank"],scores_all):
                np.testing.assert_array_equal(restored.predict_proba(features[:,columns])[:,1],scores)
            info={"model":model_id,"threshold":threshold,"iterations":model[-1].n_iter_,
                  "loss":float(model[-1].loss_),"loss_curve":[float(v) for v in model[-1].loss_curve_],
                  "checkpoint_sha256":sha256(path/"model.joblib")}
            write(path/"training.json",info)
            training.append(info)
            print(f"{model_id}: {model[-1].n_iter_} iterations; threshold={threshold:.9f}; clean F1={rows[-len(protocol['sigmas'])]['f1']:.6f}",flush=True)
    write(directory/"mlp_results.json",{"rows":rows,"training":training,
          "environment":{"python":platform.python_version(),"numpy":np.__version__,"sklearn":sklearn.__version__},
          "checkpoint_replay":"all test predictions exactly equal"})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",type=Path,required=True)
    run(parser.parse_args().run_dir)
