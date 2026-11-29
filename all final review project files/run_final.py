"""ONE final consistent run: trains the model (tag _final) and then runs EVERY analysis with that same checkpoint, logging to outputs/log_*.txt,
then zips outputs/ to /kaggle/working/final_outputs.zip (download it, and upload it to Claude). Steps that fail do not stop the others.
usage: python run_final.py            (about 45-75 min with a GPU; use --skip-train to reuse an existing outputs/best_nipdnet_final.pt)"""
import subprocess, sys, os, time, shutil
os.makedirs('outputs', exist_ok=True); T = '_final'; ck = f'outputs/best_nipdnet{T}.pt'
steps = [
 ('train', f'python train.py --data data/train_mix.npz --test-data data/eoec_clean.npz --epochs 80 --no-line --lam-cov 2.0 --lam-scale 4 --drop erp --tag {T}'),
 ('bootstrap', f'python bootstrap_ci.py --data data/eoec_clean.npz --ckpt {ck} --snr 0 --B 100 --no-line --out outputs/bootstrap{T}'),
 ('nipi_validation', f'python nipi_validation.py --data data/eoec_clean.npz --ckpt {ck} --no-line --out outputs/nipi_validation{T}'),
 ('physio', f'python physio_validation.py --eoec data/eoec_all.npz --mi data/mi_all.npz --ckpt {ck} --out outputs/physio{T}'),
 ('blink', f'python blink_check.py --ckpt {ck}'),
 ('biosource', f'python biosource_case.py --data data/biosource.npz --ckpt {ck} --out outputs/biosource{T}'),
]
if '--skip-train' in sys.argv: steps = steps[1:]
for name, cmd in steps:
    t0 = time.time()
    with open(f'outputs/log_{name}.txt', 'w') as f: rc = subprocess.run(cmd, shell=True, stdout=f, stderr=subprocess.STDOUT).returncode
    print(f'[{"OK" if rc == 0 else "FAILED rc=" + str(rc)}] {name:16s} {(time.time() - t0) / 60:5.1f} min', flush=True)
    if rc != 0: print(''.join(open(f'outputs/log_{name}.txt').readlines()[-8:]))
shutil.make_archive('/kaggle/working/final_outputs' if os.path.exists('/kaggle/working') else 'final_outputs', 'zip', 'outputs')
print('\nZIPPED -> final_outputs.zip. Download it from the Output panel, then upload it to Claude.')
print('\n--- main table (train log tail) ---'); print(''.join(open('outputs/log_train.txt').readlines()[-10:]) if os.path.exists('outputs/log_train.txt') else '')
