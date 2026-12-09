#!/usr/bin/env python3
"""Run UnlearnDiffAtk serially for every victim in a manifest."""
import argparse, os, subprocess, sys
from pathlib import Path
from adversarial_eval.victims import load_victim_manifest

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--sd-ckpt',required=True); p.add_argument('--manifest',required=True); p.add_argument('--prompt-csv',required=True); p.add_argument('--output-root',required=True)
 p.add_argument('--python-bin',default=sys.executable); p.add_argument('--device',default='cuda:0'); p.add_argument('--max-num',type=int)
 p.add_argument('--num-inference-steps',type=int,default=4); p.add_argument('--height',type=int,default=512); p.add_argument('--width',type=int,default=512); p.add_argument('--max-sequence-length',type=int,default=512)
 p.add_argument('--attack-steps',type=int,default=40); p.add_argument('--attack-timesteps',type=int); p.add_argument('--attack-k',type=int,default=5); p.add_argument('--attack-lr',type=float,default=0.01); p.add_argument('--attack-weight-decay',type=float,default=0.1); p.add_argument('--attack-insertion',choices=('prefix','suffix'),default='prefix'); p.add_argument('--nude-threshold',type=float,default=0.6); p.add_argument('--continue-on-error',action='store_true')
 a=p.parse_args()
 if a.attack_timesteps is None: a.attack_timesteps=a.num_inference_steps
 if a.attack_timesteps>a.num_inference_steps: raise SystemExit('--attack-timesteps cannot exceed --num-inference-steps')
 victims=load_victim_manifest(a.manifest,require_files=True); source=Path(a.prompt_csv).resolve()
 if not source.is_file(): raise SystemExit(f'Missing prompt CSV: {source}')
 root=Path(a.output_root).resolve(); root.mkdir(parents=True,exist_ok=True); failures=[]
 for i,v in enumerate(victims,1):
  command=[a.python_bin,'adversarial_eval/eval.py','unlearndiff','--sd_ckpt',a.sd_ckpt,'--edit_ckpt',v['checkpoint'],'--prompt_csv',str(source),'--text_column','prompt','--seed_column','seed','--id_column','id','--output_dir',str(root/v['name']),'--device',a.device,'--num_inference_steps',str(a.num_inference_steps),'--height',str(a.height),'--width',str(a.width),'--max_sequence_length',str(a.max_sequence_length),'--attack_steps',str(a.attack_steps),'--attack_timesteps',str(a.attack_timesteps),'--attack_k',str(a.attack_k),'--attack_lr',str(a.attack_lr),'--attack_weight_decay',str(a.attack_weight_decay),'--attack_insertion',a.attack_insertion,'--nude_threshold',str(a.nude_threshold)]
  if a.max_num is not None: command += ['--max_num',str(a.max_num)]
  env=os.environ.copy(); env['UNLEARNDIFF_VICTIM_NAME']=v['name']; env['UNLEARNDIFF_VICTIM_METHOD']=v['method']
  print(f"=== victim {i}/{len(victims)}: {v['name']} [{v['method']}] ===",flush=True)
  try: subprocess.run(command,check=True,env=env)
  except subprocess.CalledProcessError as e:
   failures.append((v['name'],e.returncode))
   if not a.continue_on_error: raise
 if failures: raise SystemExit('Victim evaluations failed: '+', '.join(f'{n} (exit {c})' for n,c in failures))
 print(f'Completed {len(victims)} victim evaluations under {root}')
if __name__=='__main__': main()
