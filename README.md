# Time-Series Anomaly Detection: LSTM Autoencoder vs. Classical ML Baselines (SMD)


## Dataset

- **Source**: [SMD (Server Machine Dataset)](https://github.com/NetManAIOps/OmniAnomaly/tree/master/ServerMachineDataset),
  published with the OmniAnomaly paper (Su et al., 2019, KDD).
- **Machine used**: `machine-1-3` (one of 28 machines across 3 groups in SMD; each is an
  independent, valid subset of the benchmark).
- **Provenance**: files were downloaded directly by the paper's author from the URLs below and
  supplied for this pipeline:
  - `https://raw.githubusercontent.com/NetManAIOps/OmniAnomaly/master/ServerMachineDataset/train/machine-1-3.txt`
  - `https://raw.githubusercontent.com/NetManAIOps/OmniAnomaly/master/ServerMachineDataset/test/machine-1-3.txt`
  - `https://raw.githubusercontent.com/NetManAIOps/OmniAnomaly/master/ServerMachineDataset/test_label/machine-1-3.txt`
- **Shape**: 38 monitored server metrics (multivariate) per timestep. Training file: 23,702
  timesteps. Test file: 23,703 timesteps, with point-level binary anomaly labels.
- **Train/test split**: SMD ships with its own official, pre-defined train/test files. The training file is assumed anomaly-free by the
  benchmark's own protocol — no anomaly labels exist for it, unlike the test file. This assumption
  is inherited from the dataset design and stated explicitly rather than independently verified.

## Hardware Requirements

All experiments are reproducible on a **Google Colab T4 GPU (15GB VRAM)** or equivalent
consumer hardware — no proprietary cluster access is required or assumed. The pipeline also
runs fully on CPU, since the model is small enough not to need GPU acceleration.

| Requirement | Status |
|---|---|
| GPU | Google Colab T4 (15GB VRAM) — also CPU-compatible |
| Mixed precision (FP16/BF16) | Not applicable — required only above 1B parameters; this model has 19,470 |
| Gradient checkpointing | Not applicable — batch size never approaches available memory at this scale |
| Peak VRAM usage | 38.142464 MB (measured via `torch.cuda.max_memory_allocated()`) |
| Training wall-clock time | 27.59 seconds per seed |
| Batch size | 64 |

Peak VRAM and wall-clock time are recorded automatically in `results/train_meta.json` after
each run (`peak_vram_mb`, `lstm_train_seconds`). Full hyperparameters are in
`configs/experiment_config.json`.
  
## Setup and reproduction

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python3 train.py --seed 42
python3 evaluate.py
```

Runtime: ~2-2.5 minutes on CPU 
## Results (seed 42)

| Model | F1 | Precision | Recall | AUC-ROC | False Alarm Rate/1000 |
|---|---|---|---|---|---|
| LSTM Autoencoder | 0.126 | 0.157 | 0.105 | **0.914** | 27.6 |
| Isolation Forest | 0.196 | 0.209 | 0.185 | 0.776 | 34.6 |
| One-Class SVM | **0.476** | 0.394 | 0.601 | 0.868 | 45.4 |



All numbers independently recomputed from raw saved scores and confirmed to match exactly;
reproducibility confirmed via repeated identical runs at the same seed.
