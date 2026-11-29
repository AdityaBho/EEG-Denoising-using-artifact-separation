# HANDOFF: EEG Denoising M.Tech Project (read this first in the new chat)
_Updated 24 Nov 2026. **Section 13 is the CURRENT state and supersedes anything older** (sections 4, 7, 10, 11 are history)._

Paste this to the new Claude along with the uploaded files, and say: "Continue this project from the 'Next steps' section. Follow the 'Rules' section."

## 1. Who / what
- Student: Aditya Kishor Bhoyar (225EC3024), M.Tech, NIT Rourkela. Guide: Dr. Anusha A S.
- Thesis: **Neural Information-Preserving EEG Denoising Using Adaptive Artifact Separation.**
- Problem statement (PDF): conventional denoisers (ICA, wavelet, adaptive filter, EMD, autoencoders/GANs) minimise artifact energy and can destroy neural information. Needed: (a) a denoising framework that suppresses artifacts while preserving task-relevant neural dynamics, (b) a new metric **NIPI** (Neural Information Preservation Index): spectral consistency, phase-locking, connectivity, ERP morphology, entropy, task discriminability. Approach 1: 3 stages (artifact characterisation; neural-dynamics preservation; physiological validation), info-theoretic objective. Approach 2: graph signal processing.
- Review 1 (PPT) already done: literature survey (6 papers), ICA + NLMS on 3 datasets (Biosource 19 ch, Siena Scalp EEG, PhysioNet Motor Imagery, 19 common electrodes), preprocessing (60 Hz notch + 1-45 Hz band-pass). Wavelet in progress, EMD/AE/GAN planned. Timeline target: thesis done by Apr-May 2027. Student has ~5 days (from 20 Nov 2026) to finish the main work.

## 2. Project code (in the zip, folder `eeg_nipi/`)
| File | Purpose | Status |
|---|---|---|
| `eegnipi/nipi.py` | **NIPI**: 7 components (spectral, phase, connect, geometry, erp, entropy, task), score `s = exp(-r/r0)`, weighted GEOMETRIC mean; `artifact_suppression` (ARR, RMSE, CC), `joint_score` = harmonic mean(ARR, NIPI), `rank_stability` | tested |
| `tests/test_nipi_properties.py` | 6 axiom tests (identity=1, monotone in noise, low-pass punished, shrink vs phase, time-shift, white noise) | pass |
| `eegnipi/simulate.py` | synthetic 19-ch EEG (1/f, alpha/beta/mu, ERD, ERP, phase coupling) - for metric testing only | tested |
| `eegnipi/artifacts.py` | EOG/EMG/motion/50 Hz models; `contaminate(clean, kind, snr_db, fs)` with PHYSICAL references (scaled with artifact; mains phase in ref) | tested, fixed |
| `eegnipi/baselines.py` | identity, Lowpass_8Hz (straw-man), Notch_50, NLMS (L=4, mu=0.05, reg=1), FastICA with auto-rejection rule, Wavelet (db4, zero coefficients > 3*robust sigma per level) | tested |
| `eegnipi/evaluate.py`, `demo_nipi.py` | baseline vs NIPI table + figure (CPU ~40 s) | run by user, matches |
| `eegnipi/model.py` | NIPDNet: graph features [x, Ax, A^2 x] + 1-D U-Net + SE + temporal self-attention; predicts artifact, y = x - n_hat; artifact-type head; Projector for InfoNCE | runs |
| `eegnipi/losses.py` | differentiable surrogates of NIPI parts: spectral, phase, connectivity, covariance (Euclidean surrogate), graph Dirichlet, InfoNCE, type BCE | runs |
| `train.py` | training with NIPI feedback loop on loss weights (`lam *= exp(0.2*(1-s))`, clipped 0.05-5), final comparison vs baselines over kinds x SNR in {-5,0,5} -> `outputs/final_comparison.csv`, best checkpoint `outputs/best_nipdnet.pt` | 3-epoch smoke test OK |
| `data_real.py` | builds clean 19-ch 128 Hz 4 s epochs from EDF (MI: T1/T2 events, stim at 1 s; continuous mode for Siena); keeps epochs with ptp<100 uV and low HF power | NOT run yet; channel names may need edits |
| `GUIDE.md` / `README.md` | method, NIPI definition, run instructions, panel Q&A | |

## 3. NIPI summary (for the thesis)
Reference-based: needs a clean reference x and denoised y, so evaluation uses the **semi-synthetic protocol** (artifact-free real epochs = truth; artifacts added at known SNR; SNR = 20log10(RMS clean / RMS artifact)). Components: spectral (band-power log ratio), phase (per-channel phase fidelity + inter-channel PLV matrix error, geometric mean), connect (AEC matrix relative error), geometry (affine-invariant covariance distance), erp (class-average ERP error + single-trial correlation), entropy (permutation + spectral entropy, r0=0.1), task (chance-normalised CV accuracy ratio, logistic regression on log band-power). Aggregate = weighted geometric mean (non-compensatory). Always report components. Companion: ARR, Joint. Info-theory framing: DPI I(s;y) <= I(s;x); objective max I(s;y) - beta I(n;y); InfoNCE lower bound. **Do not claim "provably"; say "quantifiably preserving".**

## 4. Results so far (synthetic data, seed 0, 160 epochs, 128 Hz) - demo_nipi.py (verified by user)
mixed @ 0 dB: Noisy ARR 0 / NIPI 0.293; Lowpass8 0 / 0.123; Notch 0.36 / 0.339; NLMS 0.64 / 0.354; ICA 0.70 / 0.262; Wavelet 0.24 / 0.308.
EOG -3 dB: NLMS ARR .99 NIPI .908; ICA .97 / .728; Wavelet .29 / .495; Noisy NIPI .540.
EMG -3 dB: NLMS 0 / .203 (no EMG reference); ICA .77 / .097 (below noisy .203); Wavelet .91 / .436.
Line 0 dB: NLMS 1.00 / .978; Notch .99 / .911; ICA .99 / .802; Wavelet 0 / .569 (noisy .634).
Rank stability under random weights: mean Kendall tau ~0.87, min 0.33.
Smoke test `train.py --synthetic --epochs 3` (average over kinds and SNRs): ICA Joint .491, NLMS .471, Wavelet .344, Proposed .332 (3 epochs only), Notch .286, Lowpass .068. Observations: `task`=1.00 for all on synthetic (too easy); geometry (0.05) and entropy (0.07) low at heavy noise (check r0 calibration vs SNR in Phase C).

## 5. Bugs found and fixed in this chat (do not reintroduce)
1. Wavelet: global universal threshold destroyed EEG (CC 0.26); per-level MAD shrinkage was worse (CC 0.14). Fix: zero only outlier coefficients (> 3*MAD/0.6745 per level), db4.
2. NLMS failed even with perfect EOG reference: artifact was scaled per epoch but reference was not (non-stationary weights), 50 Hz ref had fixed phase while artifact phase was random, and NLMS divided by near-zero reference power. Fixes: references scaled with the artifact, mains phase in the reference, regulariser delta = reg*R*L*mean(u^2).
3. `float(v)` warning in losses.py -> `float(v.detach())`.
4. Windows blocked scikit-learn DLL (Application Control, Python 3.14). Use Python 3.11/3.12 venv, or Kaggle/Colab.

## 6. Known limitations (state honestly)
- All numbers so far are on synthetic EEG from my simulator; not final thesis results. Single seed, no confidence intervals.
- NLMS settings tuned on the evaluation data (tune on a validation split for the thesis).
- ICA auto-rejection rule is a simple custom rule (use ICLabel or similar before claiming ICA loses information).
- Covariance loss is a Euclidean surrogate; the metric uses the true Riemannian distance.
- NIPI scale constants r0 are design choices; sensitivity to r0 not yet done. ERP component needs a stimulus-locked response (use ERD/ERS for motor imagery).
- Real-data pipeline and Siena/Biosource not yet run through the model.

## 7. Next steps (5-day plan)
- **A4 (now):** `python train.py --synthetic --epochs 40` (GPU/Kaggle recommended). Success = Proposed Joint >= best baseline and NIPI > ICA. If not: more data (`make_clean(n=...)`), more epochs, lr. Never edit nipi.py/loss definitions to improve numbers.
- **B:** fix `data_real.py` channel names (print `raw.ch_names`), build clean epochs (MI: `--mode mi`; Siena: `--mode continuous`), replace ERP with ERD/ERS for MI (the one deliberate metric change; document it), retrain on real clean epochs.
- **C:** ablations (zero one lambda at a time), SNR sweep -10..+10 dB per artifact, NIPI vs downstream classifier accuracy (Spearman; CSP+LDA or EEGNet), sensitivity to weights and r0, 5 seeds mean +/- std, add EMD/DAE/WGAN baselines.
- **D:** results chapter and Review slides (problem, gap, NIPI, method, results, limitations).

## 8. Rules for any AI continuing this
- Do not change `nipi.py`, `tests/`, or loss definitions unless the student explicitly decides; run `python tests/test_nipi_properties.py` after any change.
- Never invent results; every number must come from a run by the student. Say what was tested and what was not.
- Keep outputs small; give one step at a time with the exact command and what output to paste back (student is token-limited).
- Student environment: Windows, VS Code, Python (use 3.11/3.12), also uses Kaggle. Packages: numpy scipy scikit-learn matplotlib pandas torch mne PyWavelets.


## 9. Progress since section 7 (synthetic phase finished)
- train.py now has flags: `--n` (synthetic epochs), `--no-line` (drop 50 Hz from training and from the "mixed" artifact; the notch filter handles it in preprocessing), `--lam-cov`, `--seed`, `--tag`. artifacts.py has `MIXED` list. Command used: `python train.py --synthetic --epochs 80 --n 1500 --no-line --lam-cov 2.0 --seed S --tag _v2[sS]` (S = 0,1,2). Runs on Kaggle GPU.
- **3-seed result (mean +/- std over seeds, test over 5 artifact types x SNR -5,0,5):** Proposed_NIPDNet ARR 0.812+/-0.008, NIPI 0.545+/-0.006, Joint 0.636+/-0.006; ICA 0.664 / 0.470 / 0.498; NLMS 0.484 / 0.589 / 0.459; Wavelet 0.450 / 0.513 / 0.391; Notch 0.228 / 0.515 / 0.236; Lowpass 0.163 / 0.124 / 0.067; Noisy 0 / 0.459 / 0.
- Per artifact (Joint, 3 seeds): Proposed best on mixed (0.594) and motion (0.632); EOG 0.911 vs NLMS 0.937 (NLMS has a perfect reference); EMG 0.522 vs Wavelet 0.599; line 0.520 vs Notch 0.949 / NLMS 0.990 (Proposed NIPI 0.466 is BELOW noisy 0.638 on line -> state openly; use the notch first, as in Review 1 preprocessing). Proposed best at every SNR on average. Still synthetic, 3 seeds only.
- Files: outputs/final_comparison_v2.csv, _v2s1.csv, _v2s2.csv, best_nipdnet_v2*.pt (keep these).

## 10. Real data status (Phase B, in progress)
- Datasets are uploaded to Kaggle as datasets: PhysioNet EEG Motor Movement/Image (`files/S001...`), Siena Scalp EEG 1.0.0 (`PN00-1.edf` ...), BiosourceEEGDataset (`sig_ictal.mat`, `spike1.mat`, `spike2.mat`; ictal/seizure only, 21 ch x 2500 samples, no clean reference -> only for one qualitative figure or omit), plus the code dataset `eeg-nipi-code1`.
- Channel names: PhysioNet 64 ch with trailing dots (e.g. `Fc5.`, `T7..`, `P7..`), 160 Hz, events T0/T1/T2; Siena 35 ch named `EEG Fp1`, `EEG T3` ..., 512 Hz, no annotations in the EDF. All 19 target channels exist in both. data_real.py works (user's Kaggle copy also strips `-REF/-LE` and renames channels with '.'). Wildcards are expanded by the script.
- Built so far: MI from subjects S001-S020, runs R04/R08/R12 (60 files, 15 trials each = 900 epochs) and Siena first 10 min of 6 files (900 epochs). **Problem: the artifact-free filter (peak-to-peak < 100 uV on every channel AND >25 Hz power fraction < 0.15 on every channel) kept only 27/900 MI epochs (class counts 13/14, std 9.0 uV) and 135/900 Siena epochs (std 7.9 uV)** - too few to train.
- Pending: run the diagnostic (percentiles of worst-channel peak-to-peak and HF fraction; fraction kept for several thresholds), choose thresholds, add `--ptp` / `--hf` options to data_real.py (replace is_clean's constants), rebuild with more subjects (up to ~40) if needed. Record the chosen thresholds and counts in the thesis (reference "clean" is a design choice).
- Then: `python train.py --data data/mi_clean.npz --epochs 80 --no-line --lam-cov 2.0 --tag _mi` (train.py uses a subject-ordered 60/20/20 split; task component becomes NaN if clean accuracy is within 0.1 of chance; ERP component is a cue-evoked response for MI and meaningless for Siena continuous data, which has no labels or stimulus - plan to disable ERP/task for Siena).

## 11. Remaining plan (in order)
1. Fix clean-epoch counts (above). 2. Train/test on real MI (+ Siena for spectral/connectivity). 3. Plot one real epoch: noisy / ICA / proposed / clean + PSD. 4. Ablation: one loss weight set to 0 at a time. 5. NIPI vs downstream classifier accuracy (Spearman) across methods. 6. Sensitivity of NIPI weights and r0. 7. Optional baselines: EMD, DAE, WGAN. 8. Write results chapter and review slides.

## 12. Kaggle workflow (how the student runs things)
Notebook: GPU on, Internet on, inputs = the 4 datasets above. Cells: unzip code dataset into /kaggle/working/proj, `%cd` to the folder containing train.py, `pip install mne PyWavelets`, build data with data_real.py, run train.py, `zip -qr /kaggle/working/results.zip outputs` and download. Code changes = New Version of `eeg-nipi-code1` (zip of the project folder without venv/__pycache__). VS Code on Windows is also used (Python 3.14 blocked sklearn earlier; later runs worked in version2).


## 13. CURRENT STATE (24 Nov 2026) - read this before anything else
**Environment:** Kaggle notebook `project-implementation_kaggle5_finale3.ipynb`. Code dataset `eeg-nipi-code1` (path `/kaggle/input/datasets/adityabhoy/eeg-nipi-code1/eeg_nipi`), copied to `/kaggle/working/proj` (cell 41). `build_data.py` rebuilds all `data/*.npz` (cell 43). Datasets: PhysioNet MI, Siena, Biosource. `/kaggle/working` is wiped on restart: download `outputs/` (checkpoints + CSVs) before closing. `train.py` creates `outputs/` itself now.

**Locked main model:** `outputs/best_nipdnet_lamx4.pt` = `python train.py --data data/train_mix.npz --test-data data/eoec_clean.npz --epochs 80 --no-line --lam-cov 2.0 --lam-scale 4 --drop erp --tag _lamx4`. **Retraining is NOT bit-identical** (results shift between runs: Joint 0.608 / 0.623; blink-dominant frontal ratio 1.004 / 0.893), so use ONE checkpoint for every thesis table and cite the multi-seed results (ablation seeds 1, 2) for variability. Do not retrain again.
Protocol: train = Siena clean (886 epochs, 7 patients) + MI subjects 21-60 clean (326) -> `train_mix` (1212); test = EO/EC clean balanced (148 epochs, subjects 1-20 and 61-109) and MI subjects 1-20 clean (169). Clean-epoch rule (design choice, record in thesis): >=90% of channels have peak-to-peak <150 uV and >25 Hz power share <0.25, no channel >500 uV. Line noise excluded from training (`--no-line`), notch handles it.

**Main table (final_comparison, mean over kinds x SNR -5,0,5, EO/EC test, latest run):** Proposed ARR 0.580 CC 0.818 NIPI 0.718 Joint 0.623; NLMS 0.442 / 0.821 / 0.749 / 0.461 (NLMS uses a perfect EOG reference); Wavelet 0.308 / 0.739 / 0.685 / 0.327; ICA 0.353 / 0.685 / 0.421 / 0.251; Notch 0.227 / 0.760 / 0.708 / 0.247; Lowpass 0.248 / 0.660 / 0.114 / 0.077; Noisy 0 / 0.696 / 0.677 / 0.
**Per-condition (nipi_validation.py, Joint5 = Joint with NIPI over 5 components, no ERP/task):** Proposed wins mixed at -5/0/+5 dB (0.538/0.629/0.652) and EMG +5; NLMS wins EOG at all SNR (oracle reference; Proposed 0.77-0.82); Wavelet wins EMG -5/0 dB (0.73/0.70) but collapses to ~0 at low contamination. Mean Joint5: Proposed 0.657, NLMS 0.430, Wavelet 0.391, ICA 0.312. Claim = ROBUSTNESS across artifact types (lowest Joint5 0.474; Wavelet/ICA/NLMS reach ~0 somewhere), not dominance everywhere.
**Bootstrap CI (bootstrap_ci.py, 148 EO/EC epochs, mixed 0 dB, B=100, NIPI without ERP/task):** paired differences Proposed - method all have CI above 0 for Joint vs NLMS (+0.17), Wavelet (+0.16), ICA (+0.31); NIPI vs Wavelet is within ~+/-0.02 (sign changed between two trainings: -0.023 then +0.013) -> NIPI parity with Wavelet. CIs cover only test-epoch sampling (not training seed, artifact draw, or subject correlation) -> lower bounds on uncertainty.
**NIPI validation (nipi_validation.py, 63 points = 7 methods x 9 conditions):** weight sensitivity Kendall tau 0.92 (worst draw 0.00); r0 sensitivity is NOT independent evidence (equal-weight geometric mean of s^(1/c) = NIPI^(1/c) -> ranking invariant; per-component r0 is equivalent to weights); NIPI5 vs EO/EC decoding accuracy Spearman 0.75 all points, 0.62 within conditions, 0.60 without Lowpass_8Hz (quote 0.60-0.62); spectral is the best single predictor (0.75, expected for EO/EC); components overlap: phase~connect rho 0.98, spectral~entropy 0.87, geometry most distinct (<=0.64).
**Physiological validation on naturally contaminated real epochs (physio_validation.py):** occipital alpha ratio 0.997 and central mu 0.993 (neural rhythms preserved); temporal HF ratio 0.90; EO/EC decoding 0.773 vs raw 0.779 (no difference); MI mu-lateralisation effect size ~ raw. **Blink-dominant subset (207 epochs, frontal ptp median 904 uV): Proposed frontal 1-4 Hz ratio 0.89-1.00 (ICA 0.004, Wavelet 0.09) = the model does NOT remove strong real blinks.** Retraining with `--snr-min -20` (`_wide`) gave ratio 0.92-0.98 and lower Joint (0.526) -> rejected; report as an honest sim-to-real limitation (future work: blink templates from real data, input amplitude normalisation). A frontal-slow metric on all "contaminated" epochs is confounded by broad slow power (real contaminated/clean ratio ~3x even at occipital).

**Biosource (in progress, task #1 now):** files `sig_ictal.mat` (21 x 2500, key `sig_ictal`), `spike1.mat`, `spike2.mat` (19 x 1281, key `sig_av`, AVERAGED spikes = nearly artifact-free). Channel orders: spikes = meas19chch.m (Fp1 Fp2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 T3 T4 T5 T6 Fz Cz Pz); ictal = meas21avr.m (Fp2 F8 T4 T6 O2 F4 C4 P4 Fz Cz Pz Fp1 F7 T3 T5 O1 F3 C3 P3 T2 T1; the extra T1/T2 are dropped). Sampling rates are INFERRED from the dataset's plot scripts (eegplot.m fs=256 for raw ictal, eegplotavr.m fs=250 for averaged spikes): confirm from the dataset description. Too small for a benchmark (2 spikes, one 10 s seizure) -> use as a CASE STUDY: (a) add artifacts at known SNR to the 2 clean spikes with many random draws and measure spike preservation (peak amplitude, latency, waveform correlation, NIPI components) per method; (b) before/after plots on the real ictal segment (qualitative, no ground truth). `build_biosource.py` (tested only on fake .mat files of the same shape) writes `data/biosource.npz` (X_spike (2,19,512), spike_peak, X_ictal (3,19,512), fs=128). Next: run it, then write `biosource_case.py`.

**Remaining (in order):** 1) Biosource case study (above). 2) Review-1 promises not yet done: EMD baseline (PyEMD), denoising-autoencoder baseline (GAN optional), RMSE + CC table over all methods. 3) Optional: architecture ablation (graph prior, attention), Stage-1 evidence (type-head accuracy). 4) WRITING: results chapter (Docs artifact) first, then ~12-slide review deck. Every limitation above must be stated.
**Style rules:** one step at a time; exact command; say what output to paste back; the student is token-limited; never invent numbers; do not change nipi.py/losses definitions unless the student decides.

**Biosource update (24 Nov):** build_biosource.py ran on the real files (spike peaks centred; spike ptp 140 / 207 uV; ictal ptp 89-98 uV). Inspection figure: spike1 = genuine localised spike (peak T4 190 uV, Fp/O slow ratio 1.7); **spike2 = large smooth biphasic frontal wave, 419 uV at Fp1/Fp2, Fp/O 14.0 -> looks like an ocular artifact, NOT a clean reference.** Decision: `biosource_case.py` uses spike1 ONLY as the clean reference (A: semi-synthetic spike preservation), the 3 ictal epochs for a qualitative check (B), and spike2 as a REAL contaminated epoch (C: does frontal 1-4 Hz fall while alpha/beta stay ~1?). Sampling rates are inferred from eegplot.m (256 Hz ictal) and eegplotavr.m (250 Hz spikes): confirm. Run: `python biosource_case.py --data data/biosource.npz --ckpt outputs/best_nipdnet_lamx4.pt --out outputs/biosource`.
