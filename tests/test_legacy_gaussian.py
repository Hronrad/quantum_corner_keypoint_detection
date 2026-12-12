from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from legacy_noise_metrics import threshold_by_f1,metrics,read,sha256
import run_5d8d_gaussian_legacy as experiment


def test_original_threshold_candidates_and_lowest_tie():
    y=np.array([0,1,0,1])
    scores=np.ones(4)*.4
    assert threshold_by_f1(y,scores)==0.
    assert metrics(y,scores,0.)['f1']==pytest.approx(2/3)
    assert metrics(y,scores,0.)['pr_auc']==.5


def test_perfect_and_reversed_rankings():
    y=np.array([0,0,1,1])
    scores=np.array([.1,.2,.8,.9])
    assert metrics(y,scores,.5)['f1']==1
    assert metrics(y,scores,.5)['pr_auc']==1
    assert metrics(y,1-scores,.5)['pr_auc']==pytest.approx((1/3+.5)/2)


def test_saved_legacy_protocol_and_anchors():
    directory=experiment.ROOT/'outputs/qnn_5d8d_gaussian_legacy'
    if not (directory/'results.json').exists():
        pytest.skip('Full reconstruction not run yet')
    result,protocol,audit=(read(directory/name) for name in ('results.json','protocol.json','audit.json'))
    assert len(result['rows'])==92 and protocol['seed']==37
    assert audit['results_sha256']==sha256(directory/'results.json')
    for r in result['qnn_training']:
        assert r['steps']==(98 if r['model']=='5d_qnn' else 140)
        assert r['best_epoch']==(7 if r['model']=='5d_qnn' else 14)
        assert r['archived_history_max_abs_error']['val_f1']<1e-12
    for a in result['archive_anchor_comparison']:
        if a['model'].endswith('qnn'):
            assert a['f1_difference']==0
            assert abs(a['archived_ap']-a['reconstructed_ap'])<1e-12
    for model in experiment.MODELS:
        rows=[r for r in result['rows'] if r['model']==model]
        assert len(rows)==23 and len({r['threshold'] for r in rows})==1
        clean=next(r for r in rows if r['sigma']==0)
        for row in rows:
            assert row['f1_retention']==row['f1']/clean['f1']
