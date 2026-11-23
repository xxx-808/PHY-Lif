from pathlib import Path
from collections import Counter
import json
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

root = Path.cwd()
runs = root / 'artifacts/E2/e2-reference-trajectory-v1'
out = root / 'artifacts/E2/e2-reference-trajectory-release-v1'
paths = sorted((runs/'models').glob('*/*/seed_*/run.json'))
assert len(paths) == 196
records = []
tails = {}
for path in paths:
    directory = path.parent
    record = json.loads((directory/'result.json').read_text())
    history = json.loads((directory/'training_history.json').read_text())['epochs']
    attempted = sum(e['attempted_steps'] for e in history)
    assert attempted == record['optimizer_steps'] + record['nonfinite_gradient_skips']
    for e in history:
        assert np.isfinite(e['constant_free_joint_nll']) and np.isfinite(e['max_preclip_gradient_norm'])
    records.append({**record, 'attempted_steps':attempted,
        'max_preclip_gradient_norm':max([e['max_preclip_gradient_norm'] for e in history], default=0.),
        'best_at_budget_cap':record['best_epoch'] == 25,
        'last_epoch_es_improvement_N': None if len(history) < 2 else
            history[-2]['validation_episode_macro_energy_score'] - history[-1]['validation_episode_macro_energy_score']})
    for split in ['validation','calibration']:
        values = np.asarray(pq.read_table(directory/f'{split}_raw.parquet',columns=['joint_nll'])['joint_nll'])
        assert np.isfinite(values).all()
        tails.setdefault((record['model'],split),[]).append(values)
tail_rows=[]
for (model,split), arrays in tails.items():
    v=np.concatenate(arrays)
    tail_rows.append({'model':model,'split':split,'rows':len(v),'pooled_mean':float(v.mean()),
        'median':float(np.median(v)),'p99':float(np.quantile(v,.99)),
        'p999':float(np.quantile(v,.999)),'maximum':float(v.max()),
        'negative_fraction':float((v<0).mean()),
        'primary_aggregation':False})
pq.write_table(pa.Table.from_pylist(tail_rows),out/'joint_nll_tail_diagnostics.parquet')
summary={'complete_runs':len(records),'neural_runs':189,'prior_fits':7,
    'attempted_updates':sum(r['attempted_steps'] for r in records),
    'optimizer_updates':sum(r['optimizer_steps'] for r in records),
    'nonfinite_gradient_skips':sum(r['nonfinite_gradient_skips'] for r in records),
    'stop_reasons':dict(Counter(r['stop_reason'] for r in records)),
    'epochs_completed_25':sum(r['epochs_completed']==25 for r in records),
    'best_epoch_25':sum(r['best_at_budget_cap'] for r in records),
    'minimum_covariance_eigenvalue_N2':min(r['minimum_covariance_eigenvalue_N2'] for r in records),
    'sum_recorded_run_elapsed_seconds':sum(r['elapsed_seconds'] for r in records),
    'maximum_preclip_gradient_norm':max(r['max_preclip_gradient_norm'] for r in records),
    'failed_run_records':len(list((runs/'models').glob('*/*/seed_*/failure.json'))),
    'notes':['All 189 neural heads use FP32; Prior uses registered float64 closed-form moments.',
        'Very small positive covariance eigenvalues and extreme NLL values remain statistical diagnostics.',
        'Continuous joint NLL can be negative; pooled quantiles do not replace participant macro metrics.',
        'Cumulative Run elapsed times include loading/export/evaluation and overlap across workers; they are not GPU compute hours.',
        'The comparison_report max-budget sentence counts maximum_epochs_completed stop reason; epochs_completed_25 includes early stopping at epoch25.']}
(out/'training_stability_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
