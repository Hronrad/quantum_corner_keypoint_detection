from pathlib import Path
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from run_qpp_schmidt_gaussian_noise_aware import (
    MODELS, build_model, mixed_validation, noisy_image, phase_transform,
    summarize, training_schedule, load_dataset,
)


def test_paired_parameters_and_phase_readout_control():
    phase = build_model("phase_16p", 17)
    schmidt = build_model("schmidt_25p", 17)
    extended = build_model("phase_25p", 17)
    assert [sum(p.numel() for p in m.parameters()) for m in (phase, schmidt, extended)] == [16,25,25]
    torch.testing.assert_close(phase.theta, schmidt.theta, rtol=0, atol=0)
    torch.testing.assert_close(phase.theta, extended.theta, rtol=0, atol=0)
    torch.testing.assert_close(extended.head.weight, schmidt.head.weight, rtol=0, atol=0)
    torch.testing.assert_close(phase.head.weight, schmidt.head.weight[:,[2,5,8]], rtol=0, atol=0)
    torch.testing.assert_close(extended.operators, schmidt.observable_operators, rtol=0, atol=0)
    phi = torch.tensor([[.1,.5],[-.3,1.2]])
    torch.testing.assert_close(phase.statevector(phi), extended.statevector(phi), rtol=0, atol=0)
    torch.testing.assert_close(phase.observables(phi), extended.observables(phi)[:,[2,5,8]], atol=2e-7, rtol=1e-5)


@pytest.mark.parametrize("model_id", MODELS)
def test_forward_gradient_finite(model_id):
    model = build_model(model_id, 29)
    inputs = torch.tensor([[.8,.2],[.5,.5],[1.,0.],[0.,0.]])
    output = model(inputs)
    assert output.shape == (4,)
    output.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_gaussian_fields_are_paired_and_split_independent():
    image = np.full((16,16), .5, np.float32)
    untouched = image.copy()
    a = noisy_image(image,.001,"test",1001,7)
    b = noisy_image(image,.002,"test",1001,7)
    np.testing.assert_allclose(b-.5,2*(a-.5),atol=8e-8)
    np.testing.assert_array_equal(a,noisy_image(image,.001,"test",1001,7))
    assert not np.array_equal(a,noisy_image(image,.001,"val",1001,7))
    np.testing.assert_array_equal(image,untouched)
    np.testing.assert_array_equal(image,noisy_image(image,0.,"test",1001,7))
    high = noisy_image(image,5.,"test",1001,7)
    assert high.min()>=0 and high.max()<=1


def test_image_consistent_and_reproducible_training_schedule():
    ids=np.array([2,2,2,4,4,7])
    views,unique,image_views=training_schedule(ids,17,60,25)
    np.testing.assert_array_equal(views,training_schedule(ids,17,60,25)[0])
    np.testing.assert_array_equal(views[:,0],views[:,1])
    np.testing.assert_array_equal(views[:,3],views[:,4])
    assert views.min()>=0 and views.max()<25
    assert .3<np.mean(views==0)<.7


def test_mixed_validation_clean_weight_and_labels():
    bank=np.stack([np.full((5,2),j,np.float32) for j in range(4)])
    labels=np.array([0,0,0,0,1])
    x,y=mixed_validation(bank,labels)
    assert len(x)==30
    assert np.mean(x[:,0]==0)==.5
    assert y.mean()==.2
    assert all(np.sum(x[:,0]==j)==5 for j in (1,2,3))


def test_angle_transform_frozen_and_clipped():
    normalizer={"mean":[1.,2.],"std":[2.,4.]}
    x=phase_transform(np.array([[1,2],[100,-100]],np.float32),normalizer)
    np.testing.assert_allclose(x,[[0.,0.],[np.pi,-np.pi]],rtol=1e-7)


def test_summary_averages_noise_repeats_within_seed():
    rows=[]
    for seed,values in ((17,[.2,.4,.6]),(29,[.6,.8,1.])):
        for value in values:
            rows.append({"model":"phase_16p","regime":"clean","threshold_policy":"clean_val",
                         "sigma":.1,"seed":seed,**{k:value for k in ("f1","pr_auc","precision","recall","accuracy")}})
    summary=summarize(rows)[0]
    assert summary["training_seeds"]==2 and summary["noise_repeats"]==3
    assert summary["f1_mean"]==pytest.approx(.6)
    assert summary["f1_std"]==pytest.approx(np.std([.4,.8],ddof=1))


def test_actual_dataset_reextracts_and_has_disjoint_sources():
    root=Path(__file__).resolve().parents[2]
    data,_,audit,_=load_dataset(root/"data/feature_dataset_extended.npz",smoke=True)
    assert all(a["clean_feature_max_reproduction_error"]<=1e-6 for a in audit.values())
    assert not set(data["train"]["ids"]) & set(data["val"]["ids"])
    assert not set(data["train"]["ids"]) & set(data["test"]["ids"])
    assert not set(data["val"]["ids"]) & set(data["test"]["ids"])
