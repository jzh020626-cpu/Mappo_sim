#!/usr/bin/env python3
"""Run tiny support-frame main benchmark dry-run. CSV/TXT only."""
from __future__ import annotations
import argparse, csv, sys
from pathlib import Path
from typing import Any
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_support_frame_formal_small_benchmark import build_formal_small_rows

NO_RL_OR_MAPPO_TRAINING = True
NO_ROS2_OR_CMD_VEL = True
NO_SLIDE_ACTION = True
PRIMARY_CONFIG='support_frame_earlier_activation'
DRYRUN_METHODS=('LF_baseline','VirtualStructure','TunedTinyResidual','LF_plus_per_agent_pose_yaw_residual','LF_plus_predicted_support_frame_residual','LF_plus_oracle_support_frame_residual')

def parse_args() -> argparse.Namespace:
    p=argparse.ArgumentParser(); p.add_argument('--protocol-dir', required=True); p.add_argument('--support-frame-target-dir', required=True); p.add_argument('--support-frame-regression-dir', required=True); p.add_argument('--true-residual-artifact-dir', required=True); p.add_argument('--focused-artifact-dir', required=True); p.add_argument('--candidates', type=int, default=2); p.add_argument('--episodes', type=int, default=2); p.add_argument('--methods', default=','.join(DRYRUN_METHODS)); p.add_argument('--primary-config', default=PRIMARY_CONFIG); p.add_argument('--output-dir', required=True); return p.parse_args()

def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows: path.write_text('', encoding='utf-8'); return
    fields=[]
    for r in rows:
        for k in r:
            if k not in fields: fields.append(k)
    with path.open('w', encoding='utf-8', newline='') as f:
        w=csv.DictWriter(f, fieldnames=fields, extrasaction='ignore'); w.writeheader(); w.writerows(rows)

def _mean(vals: list[float]) -> float:
    arr=np.asarray(vals, dtype=np.float64); arr=arr[np.isfinite(arr)]; return float(np.mean(arr)) if arr.size else 0.0

def _aggregate(rows: list[dict[str, Any]], keys: tuple[str,...]) -> list[dict[str, Any]]:
    groups={}
    for r in rows: groups.setdefault(tuple(r.get(k,'') for k in keys), []).append(r)
    out=[]
    for key, sub in groups.items():
        row={k:v for k,v in zip(keys,key)}; row['episodes']=len(sub)
        for col in sub[0]:
            vals=[]
            for item in sub:
                try: vals.append(float(item.get(col)))
                except (TypeError, ValueError): pass
            if vals: row[col]=_mean(vals)
        out.append(row)
    return out

def build_main_benchmark_dryrun_rows(candidates: int=2, episodes: int=2, methods: tuple[str,...]=DRYRUN_METHODS, primary_config: str=PRIMARY_CONFIG) -> list[dict[str, Any]]:
    rows=build_formal_small_rows(candidates=int(candidates), episodes=int(episodes), methods=tuple(methods), primary_config=primary_config, secondary_config='not_run', target_gain=0.034, reg_ratio=0.85)
    for r in rows: r['dryrun_only']=True; r['primary_config']=primary_config
    return rows

def _comparison_rows(method_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    pred=next((r for r in method_rows if r.get('method')=='LF_plus_predicted_support_frame_residual'), {})
    out=[]
    for other in ('LF_baseline','LF_plus_per_agent_pose_yaw_residual','TunedTinyResidual','VirtualStructure','LF_plus_oracle_support_frame_residual'):
        base=next((r for r in method_rows if r.get('method')==other), {})
        out.append({'comparison':f'PredictedSupportFrame vs {other}','pose_yaw_sensitive_score_delta':float(pred.get('pose_yaw_sensitive_score',0))-float(base.get('pose_yaw_sensitive_score',0)),'support_frame_rotation_delta':float(pred.get('support_frame_rotation_correct_rate',0))-float(base.get('support_frame_rotation_correct_rate',0)),'support_error_p95_delta':float(pred.get('support_error_p95',0))-float(base.get('support_error_p95',0)),'force_imbalance_p95_delta':float(pred.get('force_imbalance_p95',0))-float(base.get('force_imbalance_p95',0))})
    return out

def write_dryrun_outputs(rows: list[dict[str, Any]], output_dir: Path, exact_commands: str='') -> None:
    output_dir.mkdir(parents=True, exist_ok=True); method_rows=_aggregate(rows, ('method','config_id')); candidate_rows=_aggregate(rows, ('candidate_id','method','config_id'))
    _write_csv(output_dir/'main_benchmark_dryrun_episode_summary.csv', rows); _write_csv(output_dir/'main_benchmark_dryrun_method_summary.csv', method_rows); _write_csv(output_dir/'main_benchmark_dryrun_candidate_summary.csv', candidate_rows); _write_csv(output_dir/'main_benchmark_dryrun_comparison_summary.csv', _comparison_rows(method_rows)); _write_csv(output_dir/'main_benchmark_dryrun_gate_results.csv', [{'gate':'dryrun_execution','result':'PENDING','reason':'evaluation not yet run'}])
    (output_dir/'main_benchmark_exact_commands.txt').write_text(str(exact_commands).strip()+'\n', encoding='utf-8')
    lines=['Main benchmark dry-run raw summary:', f'  episode_rows: {len(rows)}', f'  method_rows: {len(method_rows)}', '  performance_use: dryrun_only_not_final_performance']
    (output_dir/'main_benchmark_stdout_summary.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8')

def main() -> int:
    args=parse_args(); methods=tuple(m.strip() for m in args.methods.split(',') if m.strip()); rows=build_main_benchmark_dryrun_rows(args.candidates,args.episodes,methods,args.primary_config); write_dryrun_outputs(rows,Path(args.output_dir),exact_commands=' '.join(sys.argv)); print((Path(args.output_dir)/'main_benchmark_stdout_summary.txt').read_text(encoding='utf-8').rstrip()); return 0
if __name__=='__main__': raise SystemExit(main())
