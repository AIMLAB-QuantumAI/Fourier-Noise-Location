# Fourier-Noise-Location

Code and data for the paper "Noise location and time-reversal symmetry in the Fourier spectra of data-encoding quantum circuits".

## Authors

Jioh Lee, Seungcheol Oh and Joongheon Kim (Korea University).

## Overview

The paper asks what the Fourier spectrum of an unchanged data-encoding circuit tells about the location and the type of its noise. This repository contains every simulation of the paper, the stored results behind its figures and tables, and the scripts that draw Figs. 2 to 5 from these results. All results are classical simulations. The ibm_fez noise model is the fake backend of qiskit-ibm-runtime, and no quantum hardware was used.

## Requirements

Python 3.10 and the packages in `requirements.txt` (NumPy 2.2.6, SciPy 1.15.2, pandas 2.3.3, Matplotlib 3.10.8, PyTorch 2.11.0, Qiskit 2.4.1, Qiskit Aer 0.17.2, qiskit-ibm-runtime 0.48.0).

```bash
pip install -r requirements.txt
```

## Repository layout

```text
Fourier-Noise-Location/
├── code/                    trained four- and eight-qubit circuits, noise sweeps, location and time-reversal tests (Secs. 5 to 7)
│   └── results/             stored results, including the trained models model_*.npz
├── theory/
│   ├── support_chain/       support Markov chain of random rotation and CZ-ring layers (Lemma 2, Theorem 3, Table 1)
│   └── local_record/        local record (Theorem 4): exact means, Monte Carlo over random circuits, shots at small n
├── scale/                   location from the local record with up to 1024 qubits (Fig. 4)
│   └── out/                 stored results
└── figures/                 Figs. 2 to 5 of the paper
```

Run every script from its own folder.

## Figures, tables and scripts

| Paper | Scripts | Stored results |
|---|---|---|
| Fig. 1 | schematic, no data | |
| Fig. 2 (Sec. 5) | `code/location_sweep.py`, `code/dephasing_sweep.py`, `code/plot_sweeps_combined.py` | `code/results/sweep_*`, `summary_*`, `dephasing_*` |
| Fake-backend noise (Sec. 5) | `code/fakefez_sweep.py` | `code/results/fakefez_*.csv` |
| Scrambling layers (Sec. 5) | `code/two_design.py`, `theory/support_chain/apply_trained.py` | `code/results/two_design_n4*.csv`, `theory/support_chain/trained_exact_n4.csv` |
| Fig. 3 (Sec. 6) | `code/noise_location.py`, `code/noise_location_record.py`, `code/noise_location_shots.py`, `code/plot_noise_location.py` | `code/results/noise_location_*_n4.csv` |
| Table 1 (Sec. 6) | `theory/support_chain/sep.py`, `gamma16.py`, `sep_final.py` | `sep_scale.csv`, `gamma16_out.txt`, `sep_final.csv` in `theory/support_chain/` |
| Theorem 4 (Sec. 6) | `theory/local_record/local_exact.py`, `local_mc.py`, `mc_stats.py`, `shots_sim.py` | `local_exact.json`, `mc_stats.json`, `mc/shots_n*_D3.json` in `theory/local_record/` |
| Fig. 4 (Sec. 6) | `scale/validate_small.py`, `scale/run_scale.py`, `scale/analyze.py` | `scale/out/` |
| Table 2, Fig. 5 (Sec. 7) | `code/time_reversal.py`, `code/plot_time_reversal.py` | `code/results/time_reversal_*_n4.csv` |
| Coherent errors (Secs. 5 to 7) | `code/coherent_background.py`, `code/coherent_summary.py` | `code/results/coherent_s*/`, `code/results/coherent_summary.txt` |

The remaining scripts of `theory/support_chain/` check the support chain against independent calculations (`check_chain.py`), compute its spectral gap (`gap.py`, `gap_big.py`, `gap_sym.py`, `lam_eff.py`), and evaluate single draws and the bounds behind Table 1 (`single_draw.py`, `sep_fix.py`). `theory/local_record/xi_shallow.py` and `feas.py` evaluate the anticoncentration constant and the separation of the local record at shallow depth.

## Drawing the figures from the stored results

```bash
cd code
python plot_sweeps_combined.py   # Fig. 2 -> ../figures/fig_location_sweeps.pdf
python plot_noise_location.py    # Fig. 3 -> ../figures/fig_noise_location.pdf
python plot_time_reversal.py     # Fig. 5 -> ../figures/fig_time_reversal.pdf
cd ../scale
python analyze.py                # Fig. 4 -> out/fig_local_record_scale.pdf, and the numbers quoted in Sec. 6
```

Table 1 is `theory/support_chain/sep_final.csv`. Table 2 lists, for each noise type and circuit family, the largest `max_violation` over the ten seeds in `code/results/time_reversal_flip_n4.csv`. Its first row is the largest value over the scenarios `clean`, `Pauli noise at every cut`, `Pauli noise inside the first ring`, `single-qubit coherent error at every cut`, `symmetric readout error 0.02` and `SWAP routing with Pauli noise after every gate`.

## Running the simulations

A script writes its results into the folder it reads from, so a run replaces the stored file of the paper. Pass `--results` or `--out` to write elsewhere.

```bash
cd code
python location_sweep.py --n_qubits 4 --circuit single_enc_D3   # trains ten seeds and sweeps p; also two_layer and --n_qubits 8
python dephasing_sweep.py --n_qubits 4 --circuit single_enc_D3 --gamma 0.025
python fakefez_sweep.py
python two_design.py
python two_design.py --entangler chain --settings B --kmax 8 --draws_B 200 --tag _chain
python noise_location.py
python noise_location_record.py
python noise_location_shots.py
python time_reversal.py --part all
python coherent_background.py --scale 1 --out results/coherent_s1   # also --scale 0 and 0.25, and --types zz, cz or over
python coherent_summary.py results results/coherent_s0 results/coherent_s0.25 results/coherent_s1 \
    results/coherent_s1_zz results/coherent_s1_cz results/coherent_s1_over

cd ../theory/support_chain
python check_chain.py
python sep.py scale
python gamma16.py > gamma16_out.txt
python sep_final.py              # Table 1
python apply_trained.py 4

cd ../local_record
python local_exact.py
bash run_mc.sh                   # raw Monte Carlo draws (about 150 MB, not stored here) and mc_stats.json
python shots_sim.py 8 3 20 70008 3 mc/shots_n8_D3.json
python shots_sim.py 10 3 20 70010 3 mc/shots_n10_D3.json

cd ../../scale
python validate_small.py 10 2 20 21000 4 1000 out/validate_n10_D2.json
python run_scale.py 16 2 30 31000 4 out/scale_n16_D2.npz        # n = 64, 256, 1024 with seeds 32000, 33000, 34000
python analyze.py
```

## License

MIT License, see `LICENSE`.
