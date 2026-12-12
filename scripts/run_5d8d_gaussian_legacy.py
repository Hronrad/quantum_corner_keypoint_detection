"""Dense Gaussian sweep restoring the old single-seed, small-QNN protocol.

Archived QNN checkpoints are absent. Retrain once with the archived subsets,
normalizers, seed, DataLoader order, loss and checkpoint rule. The equivalent
batched Torch simulator replaces PennyLane; audit, never fit, archived anchors.
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
import platform
import random
import subprocess
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from preprocessing import FeatureNormalizer
from qcd_data.features import extract_extended_structure_tensor_features, extract_structure_tensor_features
from qcd_data.synthetic import extract_patches
from qnn_5d8d_torch import build_model
from legacy_noise_metrics import metrics, threshold_by_f1, read, write, sha256

ARCHIVE=ROOT/"outputs/runs/qnn_improvement/noise_5d8d/feature_dim_noise_comparison_runs"
DATA=ARCHIVE.parent/"feature_dim_noise_comparison_data/feature_dataset_8d.npz"
OLD_RESULTS=ROOT/"outputs/qnn_improvement/noise_5d8d/feature_dim_noise_comparison.json"
MODELS=("5d_qnn","5d_mlp","8d_qnn","8d_mlp")


def predict(model,features,normalizer):
    phi=torch.from_numpy(normalizer.transform(features))
    with torch.no_grad():
        return torch.cat([torch.sigmoid(model(batch)) for batch in phi.split(1024)]).numpy()


def train_qnn(dim,full_data,directory):
    config=read(ARCHIVE/f"{dim}d_qnn/config.json")
    params=config["train_config"]
    random.seed(params["seed"])
    np.random.seed(params["seed"])
    torch.manual_seed(params["seed"])
    with np.load(ARCHIVE/f"{dim}d_qnn_train_subset.npz",allow_pickle=False) as stored:
        data={k:stored[k].copy() for k in stored.files}
    normalizer=FeatureNormalizer(clip_value=params["clip_value"])
    normalizer.fit(data["X_train"])
    archived=FeatureNormalizer.load(ARCHIVE/f"{dim}d_qnn/normalizer.npz")
    np.testing.assert_array_equal(normalizer.mean_,archived.mean_)
    np.testing.assert_array_equal(normalizer.std_,archived.std_)
    # Keep the original DataLoader global-RNG behavior, including validation iterations.
    loaders={split:DataLoader(TensorDataset(torch.from_numpy(normalizer.transform(data[f"X_{split}"])),
                                          torch.as_tensor(data[f"y_{split}"],dtype=torch.float32)),
                             batch_size=params["batch_size"],shuffle=split=="train") for split in ("train","val","test")}
    model=build_model(f"{dim}d_qnn",params["seed"])
    loss_fn=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(config["pos_weight"]))
    optimizer=torch.optim.Adam(model.parameters(),lr=params["learning_rate"])
    best_f1,best_epoch,best_state,steps=-1.,0,None,0
    history=[]
    for epoch in range(1,params["epochs"]+1):
        model.train()
        train_loss=0.
        for x,y in loaders["train"]:
            optimizer.zero_grad()
            loss=loss_fn(model(x),y)
            loss.backward()
            optimizer.step()
            train_loss+=float(loss.detach())*len(y)
            steps+=1
        model.eval()
        logits_all=[]
        val_loss=0.
        with torch.no_grad():
            for x,y in loaders["val"]:
                logits=model(x)
                val_loss+=float(loss_fn(logits,y))*len(y)
                logits_all.append(logits.numpy())
        logits=np.concatenate(logits_all)
        scores=1./(1.+np.exp(-logits))
        val=metrics(data["y_val"],scores,.5)
        history.append({"epoch":epoch,"train_loss":train_loss/len(data["y_train"]),
                        "val_loss":val_loss/len(data["y_val"]),"val_f1":val["f1"],"val_pr_auc":val["pr_auc"]})
        if val["f1"]>best_f1:
            best_f1,best_epoch,best_state=val["f1"],epoch,copy.deepcopy(model.state_dict())
        print(f"{dim}D QNN epoch {epoch:02}: val F1={val['f1']:.6f}",flush=True)
    model.load_state_dict(best_state)
    columns=[0,1,5,6,7] if dim==5 else list(range(8))
    val_scores=predict(model,full_data["X_val"][:,columns],normalizer)
    threshold=threshold_by_f1(full_data["y_val"],val_scores)
    directory.mkdir(parents=True,exist_ok=False)
    torch.save({"state_dict":best_state,"dimension":dim},directory/"best_model.pt")
    normalizer.save(directory/"normalizer.npz")
    np.savez_compressed(directory/"validation_predictions.npz",scores=val_scores,labels=full_data["y_val"])
    old_history=read(ARCHIVE/f"{dim}d_qnn/metrics.json")["history"]
    info={"model":f"{dim}d_qnn","seed":37,"train_samples":len(data["y_train"]),
          "checkpoint_validation_samples":len(data["y_val"]),"threshold_validation_samples":len(full_data["y_val"]),
          "best_epoch":best_epoch,"threshold":threshold,"steps":steps,"history":history,
          "archived_history_max_abs_error":{key:max(abs(a[key]-b[key]) for a,b in zip(history,old_history))
                                               for key in ("train_loss","val_loss","val_f1","val_pr_auc")},
          "checkpoint_sha256":sha256(directory/"best_model.pt")}
    write(directory/"training.json",info)
    return model,normalizer,info


def noise_features(data,sigma):
    # Literal old full-array RNG rule: NOT the new paired-field/noise-repeat protocol.
    images=np.asarray(data["images"],np.float32).copy()
    rng=np.random.default_rng(37+int(sigma*1000))
    images=np.clip(images+rng.normal(0.,sigma,size=images.shape).astype(np.float32),0.,1.)
    patches=np.stack([extract_patches(images[int(i)],np.asarray([c],np.float32),9)[0]
                      for i,c in zip(data["test_image_ids"],data["test_centers"])]).astype(np.float32)
    features=extract_extended_structure_tensor_features(patches)
    np.testing.assert_array_equal(features[:,[0,1,5,6,7]],extract_structure_tensor_features(patches))
    return features


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=ROOT/"outputs/qnn_5d8d_gaussian_legacy")
    parser.add_argument("--mlp-python",type=Path,default=Path("D:/anaconda/python.exe"))
    args=parser.parse_args()
    directory=args.output_dir
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError("Use a new output directory; existing archives are never overwritten")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    started=time.perf_counter()
    with np.load(DATA,allow_pickle=False) as loaded:
        data={key:loaded[key].copy() for key in loaded.files}
    assert (len(data['y_train']),len(data['y_val']),len(data['y_test']))==(4500,1500,1500)
    groups=[set(data[f"{s}_image_ids"].tolist()) for s in ("train","val","test")]
    assert all(not groups[a]&groups[b] for a,b in ((0,1),(0,2),(1,2)))
    directory.mkdir(parents=True,exist_ok=True)
    sigmas=[round(i*.01,2) for i in range(21)]+[.25,.30]
    protocol={"status":"training","seed":37,"sigmas":sigmas,"data_path":str(DATA),"data_sha256":sha256(DATA),
              "old_checkpoints_available":False,"old_checkpoint_reused":False,
              "qnn_configs":{str(d):read(ARCHIVE/f"{d}d_qnn/config.json") for d in (5,8)},
              "qnn_training":"Archived subsets 160/220 train, 80/100 checkpoint val; Adam lr=.01, batch24, 14epochs, positive weight4, seed37. Earliest best small-val F1 at probability .5.",
              "mlp_training":"Original sklearn StandardScaler + MLPClassifier, full4500, ReLU (32,16)/(48,24), Adam lr=.003,batch128,max_iter350,random_state37; default regularization/convergence and unweighted loss.",
              "threshold":"Full1500 clean validation; best F1 over unique scores plus0,.5,1; smallest threshold on ties. Frozen for Gaussian test sweep.",
              "noise":"clip(full image + N(0,sigma^2),0,1); default_rng(37+int(sigma*1000)), full-array draws matching archived code; before9x9 patch features.",
              "backend":"QNN: mathematically equivalent batched exact-statevector Torch implementation; numerical training replay, not recovered original PennyLane checkpoint. MLP: original sklearn implementation in separate existing Python.",
              "aggregation":"Single training seed and one noise realization per sigma; no inferred SD/error bands.",
              "no_test_selection":True,"test_samples":1500,"python":platform.python_version(),"numpy":np.__version__,"torch":torch.__version__,
              "source_sha256":{str(p.relative_to(ROOT)):sha256(p) for p in (Path(__file__),ROOT/"scripts/legacy_noise_metrics.py",ROOT/"scripts/legacy_gaussian_mlp_worker.py",ROOT/"scripts/qnn_5d8d_torch.py",ROOT/"preprocessing.py",ROOT/"train_qnn.py",ROOT/"qnn_circuit.py",ROOT/"scripts/run_5d8d_noise_comparison.py")}}
    write(directory/"protocol.json",protocol)
    trained={}
    for dim in (5,8):
        trained[dim]=train_qnn(dim,data,directory/"runs"/f"{dim}d_qnn")
    protocol['status']='qnn_training_complete'
    write(directory/"protocol.json",protocol)
    bank=[]
    for sigma in sigmas:
        bank.append(noise_features(data,sigma))
        print(f"Gaussian features sigma={sigma:.2f}",flush=True)
    bank=np.stack(bank)
    np.testing.assert_allclose(bank[0],data['X_test'],rtol=1e-6,atol=1e-6)
    np.savez_compressed(directory/"feature_cache.npz",test_bank=bank,
                        **{k:data[k] for k in ('X_train','y_train','X_val','y_val','y_test')})
    subprocess.run([str(args.mlp_python),str(ROOT/"scripts/legacy_gaussian_mlp_worker.py"),"--run-dir",str(directory.resolve())],check=True)
    mlp=read(directory/"mlp_results.json")
    rows=mlp['rows'].copy()
    for dim,(model,normalizer,info) in trained.items():
        columns=[0,1,5,6,7] if dim==5 else list(range(8))
        scores_all=[]
        for sigma,features in zip(sigmas,bank):
            scores=predict(model,features[:,columns],normalizer)
            rows.append({"model":info['model'],"sigma":sigma,"threshold":info['threshold'],
                         "train_samples":info['train_samples'],"test_samples":1500,**metrics(data['y_test'],scores,info['threshold'])})
            scores_all.append(scores)
        path=directory/"runs"/info['model']
        np.savez_compressed(path/"predictions.npz",scores=np.stack(scores_all),labels=data['y_test'],sigmas=sigmas)
        restored=build_model(info['model'],37)
        restored.load_state_dict(torch.load(path/"best_model.pt",map_location="cpu",weights_only=False)['state_dict'])
        for features,scores in zip(bank,scores_all):
            np.testing.assert_array_equal(predict(restored,features[:,columns],normalizer),scores)
    archived=read(OLD_RESULTS)
    anchors=[]
    for model in MODELS:
        for sigma,case in ((0.,'clean'),(.04,'gaussian_0.04'),(.08,'gaussian_0.08')):
            old=next(r for r in archived if r['feature_dim'].lower()==model[:2] and r['method'].lower()==model[3:] and r['case']==case)
            new=next(r for r in rows if r['model']==model and r['sigma']==sigma)
            anchors.append({'model':model,'sigma':sigma,'archived_f1':old['f1'],'reconstructed_f1':new['f1'],
                            'f1_difference':new['f1']-old['f1'],'archived_ap':old['pr_auc'],'reconstructed_ap':new['pr_auc'],
                            'archived_threshold':old['threshold'],'reconstructed_threshold':new['threshold']})
    rows.sort(key=lambda r:(MODELS.index(r['model']),r['sigma']))
    for r in rows:
        clean=next(c for c in rows if c['model']==r['model'] and c['sigma']==0)
        r['f1_retention']=r['f1']/clean['f1']
    write(directory/"results.json",{'rows':rows,'archive_anchor_comparison':anchors,'qnn_training':[v[2] for v in trained.values()],
                                    'mlp_training':mlp['training'],'mlp_environment':mlp['environment']})
    protocol.update(status='complete',elapsed_seconds=time.perf_counter()-started,mlp_environment=mlp['environment'],
                    feature_cache_sha256=sha256(directory/'feature_cache.npz'))
    write(directory/"protocol.json",protocol)
    write(directory/"audit.json",{'status':'passed','replayed_checkpoints':4,'verified_rows':len(rows),'max_prediction_replay_error':0.,
                                'results_sha256':sha256(directory/'results.json'),'protocol_sha256':sha256(directory/'protocol.json'),
                                'max_archived_anchor_f1_error':max(abs(r['f1_difference']) for r in anchors)})
    for anchor in anchors:
        print(anchor,flush=True)
    print(f"Complete: {len(rows)} measurements; {protocol['elapsed_seconds']:.1f}s",flush=True)


if __name__=='__main__':
    main()
