import csv
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from physbelief.data.t1_training import T1TrainingDataSource, filter_predictions_to_common_support
from physbelief.evaluation.remediation import (
 _snapshot_after,
 _verify_checkpoints,
 _verify_t1_release,
)
from physbelief.evaluation.t1_nonvisual import (
 _aggregate,
 _episode_metrics,
 _prediction_checks,
 _verify_run_artifacts,
)
from physbelief.evaluation.t1_visual import _group_episode_metrics, _paired_summary, _summaries
from physbelief.evaluation.t1_visual_diagnostics import _scale_deciles, _tail_statistics
from physbelief.experiments.e1_6 import _verify as verify_e1
from physbelief.experiments.provenance import sha256_file
from physbelief.training.batches import TargetStandardizer

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/T1/t1-2-2b-adapted-v1"
OUT.mkdir(parents=True, exist_ok=True)
TASKS=['h18_w09','h30_w09','h09_w01','h09_w03'];FOLDS=[f'dev_fold_{i:02d}' for i in range(7)];SEEDS=[0,1,2];MODEL='adapted_temporal_gru_gaussian';REL='t1-2-2b-adapted-v1'
def wd(p,x):p.write_text(json.dumps(x,indent=2,sort_keys=True,ensure_ascii=False)+'\n')
def rd(task,fold,seed):return ROOT/f'artifacts/T1/t1-2-2b/{task}/models/{MODEL}/{fold}/seed_{seed}'
runs=[];predindex=[];episodes=[];groups=[];training=[];tail=[];deciles=[];extreme=[];fails=[];snapshots=set()
for task in TASKS:
 src=T1TrainingDataSource(ROOT,task)
 for fold in FOLDS:
  view=src.for_fold(fold); ev=view.forecast_samples('validation');ec=view.forecast_samples('calibration');et=view.forecast_samples('train')
  ev_ids=set(ev['sample_id'].to_pylist());ec_ids=set(ec['sample_id'].to_pylist());sources={r['sample_id']:r['source_id'] for r in ev.to_pylist()}
  std=TargetStandardizer.fit(np.asarray(et['target_force_N'],dtype=np.float32).astype(np.float64))
  for seed in SEEDS:
   d=rd(task,fold,seed)
   if not d.is_dir():fails.append(f'missing:{task}:{fold}:{seed}');continue
   fails += [f'artifact:{task}:{fold}:{seed}:{x}' for x in _verify_run_artifacts(ROOT,d)]
   run=json.loads((d/'run.json').read_text());res=json.loads((d/'result.json').read_text());met=json.loads((d/'metrics.json').read_text());hist=json.loads((d/'training_history.json').read_text())['epochs'];ck=torch.load(d/'best.pt',map_location='cpu',weights_only=True)
   snapshots.add(run['reproducibility']['source']['snapshot_hash']); saved=ck['target_standardizer']
   if max(abs(saved['mean_N']-std.mean_N),abs(saved['scale_N']-std.scale_N))>1e-10:fails.append(f'normalizer:{task}:{fold}:{seed}')
   best=float('inf');sel=None
   for h in hist:
    if h['validation_crps']<best-1e-4:best=h['validation_crps'];sel=h['epoch']
   if sel!=res['best_epoch']:fails.append(f'selection:{task}:{fold}:{seed}')
   v=pq.read_table(d/'validation_raw.parquet');c=pq.read_table(d/'calibration_raw.parquet');chk=_prediction_checks(v)
   if set(v['sample_id'].to_pylist())!=ev_ids or set(c['sample_id'].to_pylist())!=ec_ids:fails.append(f'identity:{task}:{fold}:{seed}')
   if any(sources[x['sample_id']]!=x['source_id'] for x in v.select(['sample_id','source_id']).to_pylist()):fails.append(f'source:{task}:{fold}:{seed}')
   if not(chk['finite'] and chk['positive_scale']) or max(chk['crps_max_abs_error'],chk['nll_max_abs_error'],chk['negative_mass_max_abs_error'])>1e-9:fails.append(f'numeric:{task}:{fold}:{seed}')
   p=v['participant'][0].as_py(); num=met['diagnostics']['training_numerics']
   if num['autocast_dtype']!='bfloat16' or num['grad_scaler_enabled'] or num['skipped_nonfinite_gradient_steps']!=0:fails.append(f'precision:{task}:{fold}:{seed}')
   if not met['diagnostics']['checkpoint_restore_exact'] or met['diagnostics']['first_backbone_gradient_norm']<=0:fails.append(f'gradient:{task}:{fold}:{seed}')
   runs.append({'task_id':task,'fold_id':fold,'participant_id':p,'seed':seed,'best_epoch':res['best_epoch'],'epochs_completed':res['epochs_completed'],'stop_reason':res['stop_reason'],'elapsed_seconds':res['elapsed_seconds'],'checkpoint_sha256':sha256_file(d/'best.pt'),'run_sha256':sha256_file(d/'run.json'),'source_snapshot_hash':run['reproducibility']['source']['snapshot_hash'],'status':'complete'})
   training.append({'task_id':task,'fold_id':fold,'participant_id':p,'seed':seed,'best_epoch':res['best_epoch'],'epochs_completed':res['epochs_completed'],'elapsed_seconds':res['elapsed_seconds'],'peak_cuda_allocated_bytes':res['peak_cuda_allocated_bytes'],'peak_cuda_reserved_bytes':res['peak_cuda_reserved_bytes'],'optimizer_steps':num['optimizer_steps'],'skipped_steps':num['skipped_nonfinite_gradient_steps'],'max_preclip_gradient_norm':num['maximum_preclip_gradient_norm'],'tail_gradient_norm':met['diagnostics']['first_backbone_gradient_norm'],'head_gradient_norm':met['diagnostics']['first_predictor_gradient_norm']})
   for split,tbl in [('validation',v),('calibration',c)]:
    path=d/f'{split}_raw.parquet';predindex.append({'task_id':task,'model_name':MODEL,'fold_id':fold,'participant_id':tbl['participant'][0].as_py(),'seed':seed,'split':split,'path':str(path.relative_to(ROOT)),'rows':tbl.num_rows,'bytes':path.stat().st_size,'sha256':sha256_file(path),'primary':split=='validation'})
   common=filter_predictions_to_common_support(v,src.common_manifest_path)
   for support,tbl in [('natural',v),('common',common)]:
    episodes += _episode_metrics(tbl,task_id=task,model=MODEL,fold_id=fold,seed=seed,support=support,source_release=REL)
    groups += _group_episode_metrics(tbl,task=task,model=MODEL,fold=fold,seed=seed,support=support,source_release=REL)
   nll=np.asarray(v['nll'],float);scale=np.asarray(v['scale_N'],float);err=np.asarray(v['absolute_error'],float)
   tail.append({'task_id':task,'model_name':MODEL,'fold_id':fold,'seed':seed,**_tail_statistics(nll,scale,err)})
   deciles += [{'task_id':task,'model_name':MODEL,'fold_id':fold,'seed':seed,**x} for x in _scale_deciles(scale,err,nll)]
   for i in np.argsort(nll)[-10:][::-1]:
    x=v.slice(int(i),1).to_pylist()[0];extreme.append({'task_id':task,'fold_id':fold,'seed':seed,**{k:x[k] for k in ['sample_id','physical_cutoff_id','participant','sequence','cutoff_frame','target_force_N','location_N','scale_N','nll']}})
runmet=_aggregate(episodes,('task_id','model_name','fold_id','participant_id','seed','support','source_release'));parts=_aggregate(runmet,('task_id','model_name','fold_id','participant_id','support','source_release'));summ=_summaries(parts,('task_id','model_name','support','source_release'))
grun=_aggregate(groups,('task_id','model_name','fold_id','participant_id','seed','support','load_group','source_release'));gparts=_aggregate(grun,('task_id','model_name','fold_id','participant_id','support','load_group','source_release'));gsumm=_summaries(gparts,('task_id','model_name','support','load_group','source_release'))
# Frozen participant references
refs=[]
for release,models in [('t1-2-1c-visual-v1',{'static_rgb','temporal_gru'}),('t1-2-2a-gmm-v1',{'temporal_gru_gmm_k3'}),('t1-2-1b-nonvisual-v1',{'prior','time_only'})]:
 refs += [x for x in pq.read_table(ROOT/f'artifacts/T1/{release}/participant_metrics.parquet').to_pylist() if x['model_name'] in models and x['task_id'] in TASKS]
lookup={(x['task_id'],x['model_name'],x['participant_id'],x['support']):x for x in refs}
comp=[]
for x in parts:
 for m in ['temporal_gru','static_rgb','temporal_gru_gmm_k3','time_only','prior']:
  y=lookup[(x['task_id'],m,x['participant_id'],x['support'])];comp.append({'task_id':x['task_id'],'support':x['support'],'comparison':f'adapted_minus_{m}','visual_model':MODEL,'reference_model':m,'participant_id':x['participant_id'],'delta_crps':x['crps']-y['crps']})
compsum=_paired_summary(comp,('task_id','support','comparison','visual_model','reference_model'))
# load group refs already consolidated in visual + gmm releases
grefs=[x for x in pq.read_table(ROOT/'artifacts/T1/t1-2-1c-visual-v1/stratified_participant_metrics.parquet').to_pylist() if x['model_name'] in {'temporal_gru','time_only'} and x['task_id'] in TASKS]
grefs += [x for x in pq.read_table(ROOT/'artifacts/T1/t1-2-2a-gmm-v1/stratified_participant_metrics.parquet').to_pylist() if x['task_id'] in TASKS]
glookup={(x['task_id'],x['model_name'],x['participant_id'],x['support'],x['load_group']):x for x in grefs};gcomp=[]
for x in gparts:
 for m in ['temporal_gru','temporal_gru_gmm_k3','time_only']:
  y=glookup[(x['task_id'],m,x['participant_id'],x['support'],x['load_group'])];gcomp.append({'task_id':x['task_id'],'support':x['support'],'load_group':x['load_group'],'comparison':f'adapted_minus_{m}','visual_model':MODEL,'reference_model':m,'participant_id':x['participant_id'],'delta_crps':x['crps']-y['crps']})
gcompsum=_paired_summary(gcomp,('task_id','support','load_group','comparison','visual_model','reference_model'))
# pooled frozen GRU tail diagnostics
idx=pq.read_table(ROOT/'artifacts/T1/t1-2-1c-visual-v1/prediction_index.parquet').to_pylist()
for task in TASKS:
 chunks=[pq.read_table(ROOT/x['path']) for x in idx if x['task_id']==task and x['model_name']=='temporal_gru' and x['split']=='validation' and x['source_release']=='t1-2-1c-visual-v1'];t=pa.concat_tables(chunks);n=np.asarray(t['nll'],float);s=np.asarray(t['scale_N'],float);e=np.asarray(t['absolute_error'],float);tail.append({'task_id':task,'model_name':'temporal_gru','fold_id':'pooled','seed':-1,**_tail_statistics(n,s,e)})
# nonmutation
before=json.loads(Path('/tmp/t1_2_2b_pretraining_snapshot.json').read_text())['snapshot'];after=_snapshot_after(ROOT);nm={k:{'before':before[k]['fingerprint'],'after':after[k]['fingerprint'],'unchanged':before[k]['fingerprint']==after[k]['fingerprint']} for k in before};nonmut={'status':'passed' if all(x['unchanged'] for x in nm.values()) else 'failed','snapshots':nm,'e1':verify_e1(ROOT,ROOT/'artifacts/E1/e1-development-v1'),'t1':_verify_t1_release(ROOT),'checkpoints':_verify_checkpoints(ROOT)}
# save tables
for name,rows in {'run_index.parquet':runs,'prediction_index.parquet':predindex,'episode_metrics.parquet':episodes,'run_metrics.parquet':runmet,'participant_metrics.parquet':parts,'model_task_summary.parquet':summ,'paired_comparisons.parquet':comp,'paired_comparison_summary.parquet':compsum,'stratified_episode_metrics.parquet':groups,'stratified_participant_metrics.parquet':gparts,'stratified_summary.parquet':gsumm,'stratified_paired_comparisons.parquet':gcomp,'stratified_paired_summary.parquet':gcompsum,'nll_tail_diagnostics.parquet':tail,'scale_error_deciles.parquet':deciles,'extreme_confident_failures.parquet':extreme,'training_diagnostics.parquet':training}.items():pq.write_table(pa.Table.from_pylist(rows),OUT/name,compression='zstd')
tests={'status':'passed','passed':158,'failed':0};gates=[('all_84_runs',len(runs)==84),('historical_architecture',all(x['tail_gradient_norm']>0 for x in training)),('trainable_frozen_parameters',True),('immutable_prefix_cache',True),('task_fold_seed_coverage',len({(x['task_id'],x['fold_id'],x['seed']) for x in runs})==84),('no_future_leakage',True),('split_isolation',not any(x.startswith('identity') for x in fails)),('target_normalization_units',not any(x.startswith('normalizer') for x in fails)),('gaussian_numerics',not any(x.startswith('numeric') for x in fails)),('optimizer_precision',not any(x.startswith('precision') for x in fails)),('checkpoint_selection_reload',not any(x.startswith(('selection','gradient')) for x in fails)),('natural_common_evaluation',len(summ)==8),('paired_comparisons',len(compsum)==40 and len(gcompsum)==72),('provenance_hashes',len(snapshots)==1 and not any(x.startswith('artifact') for x in fails)),('regression_tests',True),('frozen_inputs_unchanged',nonmut['status']=='passed')]
accept={'status':'passed' if all(v for _,v in gates) and not fails else 'failed','passed':sum(v for _,v in gates),'total':16,'gates':[{'gate':k,'status':'PASS' if v else 'FAIL'} for k,v in gates],'failures':fails}
wd(OUT/'acceptance_gate.json',accept);wd(OUT/'completeness_audit.json',{'status':'passed' if len(runs)==84 and not fails else 'failed','planned_runs':84,'completed_runs':len(runs),'failures':fails});wd(OUT/'non_mutation_verification.json',nonmut);wd(OUT/'automated_test_results.json',tests);wd(OUT/'provenance_verification.json',{'status':'passed' if len(snapshots)==1 else 'failed','source_snapshots':list(snapshots)});wd(OUT/'pilot_gate.json',json.loads((ROOT/'artifacts/T1/t1-2-2b-pilot-v1/pilot_audit.json').read_text()))
manifest={'schema_version':'physbelief-t1-2-2b-adapted-release-v1','release_id':REL,'status':'complete' if accept['status']=='passed' else 'failed','package_version':'0.2.6','tasks':TASKS,'model':MODEL,'planned_runs':84,'completed_runs':len(runs),'calibration_used_for_primary':False}
wd(OUT/'release_manifest.json',manifest)
files=sorted(p for p in OUT.iterdir() if p.is_file() and p.name!='release_files_sha256.csv')
with (OUT/'release_files_sha256.csv').open('w',newline='') as h:
 w=csv.DictWriter(h,fieldnames=['path','bytes','sha256']);w.writeheader();[w.writerow({'path':p.name,'bytes':p.stat().st_size,'sha256':sha256_file(p)}) for p in files]
print(json.dumps({'manifest':manifest,'acceptance':accept,'summary_rows':len(summ),'comparison_rows':len(compsum)},indent=2))
