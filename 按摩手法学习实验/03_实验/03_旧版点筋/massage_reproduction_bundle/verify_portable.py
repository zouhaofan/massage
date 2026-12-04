"""Read-only portable replay; does not refit, tune, or write into reference/."""
import sys
import json
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / 'code'))
import run_unified_retune_v1 as exp
import numpy as np
import pandas as pd

def main():
    hashes = json.loads((ROOT / 'bundle_sha256.json').read_text(encoding='utf-8'))
    for name, digest in hashes.items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
    out = ROOT / 'reference'
    manifest = exp.read(out / 'fit_manifest.json')
    for name, key in [('models/frozen_predictions.npz', 'prediction_sha256'),
                      ('selected_parameters.json', 'selected_parameters_sha256'),
                      ('PROTOCOL.md', 'protocol_sha256')]:
        assert exp.sha(out / name) == manifest[key]
    choices = exp.read(out / 'selected_parameters.json')
    protocol = exp.read(out / 'selection_protocol.json')
    candidates = pd.read_csv(out / 'validation_search.csv')
    fit = np.load(out / 'data/alignment_fit.npz', allow_pickle=False)
    frozen = np.load(out / 'models/frozen_predictions.npz', allow_pickle=False)
    errors = {}
    for method, count in zip(exp.METHODS, (4, 160, 8, 960)):
        rows = candidates[candidates.method == method]
        assert len(rows) == count
        best = rows[rows.eligible].sort_values(['objective', 'rmse_N', 'central_r', 'f1', 'candidate'], ascending=[True, True, False, False, True]).iloc[0]
        assert int(best.candidate) == choices[method]['validation']['candidate']
        assert json.loads(best.parameters_json) == choices[method]['parameters']
        selected = exp.read(out / 'models' / f'selected_train_{method}.json')
        scores, _ = exp.selection_metrics(np.asarray(selected['prediction']), fit['validation_aligned'], fit['t'], protocol['S_N'])
        for key in (*exp.PRIMARY, 'objective'):
            np.testing.assert_allclose(scores[key], choices[method]['validation'][key], atol=1e-10, rtol=0)
        model = exp.read(out / 'models' / f'refit_{method}.json')
        state, params, t = model['state'], model['parameters'], fit['t']
        if method in (exp.METHODS[0], exp.METHODS[2]):
            replay = exp.dmp.reconstruct(state['bpnn_dmp'], t)[0]
        elif method == exp.METHODS[1]:
            gmm = state['gmm']
            replay, _ = exp.legacy.fit_kmp(t, np.asarray(gmm['gmr_reference']), np.asarray(gmm['gmr_variance']), t, params['length_scale'], params['lambda'])
        else:
            base, _ = exp.wave.query_derivative_kmp(t, state['kmp'])
            basis, _ = exp.wave.kernel_basis(t, params['length_scale'])
            np.testing.assert_allclose(basis, state['output_fit']['basis'], atol=1e-8, rtol=0)
            replay = base + basis @ np.asarray(state['output_fit']['weights'])
        errors[method] = float(np.max(abs(replay - frozen[method])))
        assert errors[method] < 1e-8, errors
    test = np.load(out / 'data/alignment_test.npz', allow_pickle=False)
    metrics = pd.read_csv(out / 'test_metrics_per_record.csv')
    assert len(metrics) == 24
    for row in metrics.itertuples():
        index = test['ids'].tolist().index(row.sample_id)
        key = 'aligned' if row.evaluation_axis == 'registered_shape' else 'original'
        actual = exp.curve_metrics(frozen[row.method], test[key][index], test['t'])[0]
        for metric in exp.PRIMARY:
            np.testing.assert_allclose(actual[metric], getattr(row, metric), atol=1e-10, rtol=0)
    print(json.dumps({'status': 'PASS', 'bundle_files_verified': len(hashes), 'replay_max_abs_error_N': errors, 'metric_rows_verified': len(metrics), 'full_training_rerun': False}, indent=2))

if __name__ == '__main__':
    main()
