# DeepEF: A Thermodynamic Hypothesis-Based GNN for Protein Free Energy Estimation

### Overview
**DeepEF** is a Graph Neural Network (GNN) that approximates protein free energy, using the thermodynamic hypothesis of protein folding as its foundation. According to the thermodynamic hypothesis, a protein's native structure corresponds to the global minimum of its free energy landscape. Proposed by Anfinsen in the 1960s, this hypothesis has become a cornerstone of structural biology and provides a framework for interpreting protein stability and folding.

### Problem Statement
Predicting protein stability and free energy is a fundamental challenge in biochemistry and structural biology. Existing methods often rely on experimental stability data and transfer learning, which may limit how well they generalize. DeepEF addresses this with a physics-inspired, data-driven model built on fundamental thermodynamic principles, with the potential for broader applicability in stability prediction across diverse protein structures.

### Approach
DeepEF is trained on synthetic data generated from corollaries of the thermodynamic hypothesis. Instead of direct experimental energy measurements, physics-based approximations guide the model. Key components:

- **Input**: protein sequences and structural representations.
- **Output**: an energy value for each protein, approximating its free energy.
- **Synthetic data**: extended (unfolded) chains, shuffled and cyclically permuted sequences, and structures of other proteins (decoys) simulate non-native conditions.
- **Loss function**: thermodynamic corollaries that enforce expected energy differences, gradient behavior and stability.

### Key Features
- **Thermodynamic hypothesis foundation**: DeepEF is designed to respect thermodynamic principles, predicting lower energy for native structures than for modified sequences or structures.
- **Synthetic loss function**: based on the hypothesis, the loss enforces that:
  - wild-type sequences in their native conformation have minimal energy;
  - non-native conformations have higher energy;
  - the energy gradient approaches zero at the native conformation.
- **Extrapolation**: DeepEF generalizes to stability measures beyond the synthetic dataset, which closely mirror experimental stability observations.

### Significance
To our knowledge, DeepEF is the first model to use thermodynamic principles as the foundation for protein stability prediction, a step towards physics-inspired deep learning models in structural biology. Its design lets it predict stability outcomes beyond the training domain, making it a tool for protein engineering, variant stability assessment and structural biology research.

## Repository layout

| Path | Contents |
|---|---|
| `model/hydro_net.py` | The protein energy model (`PEM`, GCN + GAT layers over a residue graph) and `build_energy_model` |
| `model/model_cfg.py` | Configuration (`CFG`): device, paths, hyperparameters, `cb_mode`, `graph_mode` |
| `model/cbeta.py` | Virtual C-beta construction (see [C-beta conventions](#c-beta-conventions)) |
| `model/data_loader.py` | PyTorch datasets and loaders for the per-protein tensor folders |
| `Utils/train_utils.py` | Graph construction (`get_graph`, `get_unfolded_graph`), checkpointing, helpers |
| `Utils/pdb_parser.py` | Read a PDB chain and compute its ProtT5 embedding |
| `Training/train.py` | Energy-model training on native structures and synthetic decoys |
| `dataset/` | Data preparation and an example inference script |
| `Megascale-fineTuning/` | Fine-tuning and evaluation on the Megascale (K50) stability data |
| `benchmarks/` | Baselines (FoldX, Rosetta, BLOSUM62, DSSP, S669) |
| `notebooks/tutorial.ipynb` | Tutorial: load the trained model and score proteins |
| `data/Trained_models/25_final_model.pt` | The released trained model |
| `data/casp12_data_30/valid-10/` | Two example proteins in the tensor format |
| `data/pdb_files/1A0F.pdb` | Example PDB file used by the tutorial |

## Setup

Python 3.10 or later with PyTorch 2.x is recommended.

```bash
pip install -r requirements.txt
```

`requirements.txt` pins the main packages (PyTorch 2.1.1, PyTorch Geometric 2.4.0, pandas, scikit-learn, wandb, ...). For a GPU build of PyTorch or PyTorch Geometric, follow their install instructions for your CUDA version first.

`environment.yml` is a conda export of an older macOS environment (PyTorch 1.12) and is kept for reference; it is not tested with the current code, which needs `torch.load(..., weights_only=...)` (PyTorch 1.13 or later). Prefer `requirements.txt`.

`CFG.device` picks CUDA, then Apple MPS, then CPU, so no code change is needed between machines. On Apple Silicon, run with `PYTORCH_ENABLE_MPS_FALLBACK=1`.

Weights & Biases is used for logging. Run `wandb login` first, or set `WANDB_MODE=disabled` to turn logging off.

Run all scripts from the repository root (the code imports `model`, `Utils` and `constants` from there).

## Data

The training and fine-tuning data are on the Hugging Face Hub in the dataset [`shaharec/deepef-data`](https://huggingface.co/datasets/shaharec/deepef-data). Download it into `./data/`, for example:

```bash
pip install huggingface_hub
huggingface-cli download shaharec/deepef-data --repo-type dataset --local-dir ./data
```

See the dataset card for the available splits and their sizes. Unauthenticated downloads can be rate-limited (HTTP 429); logging in with `huggingface-cli login` helps.

### Protein tensor format

Each protein is a folder of `.pt` tensors:

```
protein_name/
├── id.pt              # protein identifier
├── seq.pt             # amino-acid sequence (string)
├── seq_one_hot.pt     # one-hot sequence [L, 20]
├── crd_backbone.pt    # backbone coordinates N, CA, C [L, 3, 3]
├── mask.pt            # residue mask ('+' = present, '-' = missing)
├── ang.pt             # dihedral angles
├── proT5_emb.pt       # ProtT5 embeddings [L, 1024]
├── seq_mut.pt         # mutated sequence used as a training decoy
├── proT5_emb_mut.pt   # ProtT5 embeddings of the mutated sequence
└── proT5_emb_cycle*.pt  # ProtT5 embeddings of cyclically permuted sequences
```

The CASP12 sets are expected under `./data/casp12_data_30/` or `./data/casp12_data_100/` (`train`, `test`, `valid-10` ... `valid-90`). `CFG.data_path` in `model/model_cfg.py` selects the set (`./data/casp12_data_100/` by default; point it to `./data/casp12_data_30/` for the smaller set). The validation split reads `valid-10` to `valid-50`. The data loader also reads `./data/megascale_proteins.csv` (a `protein_name` column) to drop proteins that appear in the Megascale data from training.

### Bundled examples

The repository includes two example proteins in this format, `data/casp12_data_30/valid-10/10#1HF2_1_A` and `data/casp12_data_30/valid-10/10#1JB0_12_X`, the PDB file `data/pdb_files/1A0F.pdb`, and the trained model `data/Trained_models/25_final_model.pt`. They are enough to run the tutorial notebook.

## Inference

The quickest start is `notebooks/tutorial.ipynb`, which loads `25_final_model.pt`, scores the bundled example proteins (folded energy, unfolded energy and their difference, dG) and scores a PDB file. The core steps:

```python
import torch
from model.hydro_net import PEM
from model.model_cfg import CFG
from Utils.train_utils import get_item_data, get_graph, get_unfolded_graph

model = PEM(layers=CFG.num_layers, gaussian_coef=CFG.gaussian_coef).to(CFG.device)
ckpt = torch.load('data/Trained_models/25_final_model.pt', map_location=CFG.device, weights_only=False)
model.load_state_dict(ckpt['model_state_dict'])
model.eval()

id, crd, mask, one_hot, seq, emb = get_item_data('data/casp12_data_30/valid-10/10#1HF2_1_A')
folded = get_graph(crd.squeeze(), one_hot.squeeze(), emb.squeeze(), mask.squeeze())
unfolded = get_unfolded_graph(crd.squeeze(), one_hot.squeeze(), emb.squeeze(), mask.squeeze())
with torch.no_grad():
    E = model(torch.stack([folded, unfolded]).to(CFG.device))
print('G folded', E[0].item(), 'G unfolded', E[1].item(), 'dG', (E[1] - E[0]).item())
```

The released model needs the default `CFG.cb_mode = "legacy"` and `CFG.graph_mode = "legacy"` (see below). `Utils.train_utils.load_checkpoint` can be used instead of `load_state_dict`; it also restores the optimizer and warns when the checkpoint's `cb_mode` or `graph_mode` differs from the current configuration.

To score your own structure, `Utils/pdb_parser.get_pdb_data(pdb_path, chain_id)` reads the backbone of a chain and computes its ProtT5 embedding (downloads `Rostlab/prot_t5_xl_half_uniref50-enc` on first use). `dataset/protein_inference.py` is a longer example (native vs mutant vs decoy energies); adjust its paths before running it.

## Training

```bash
python -m Training.train            # full run, settings from model/model_cfg.py
python -m Training.train --debug    # small run: first 50 proteins of each split, 20 epochs, no wandb
```

Each training step scores the native structure and a set of synthetic decoys: the extended (unfolded) chain, a shuffled sequence, the structure of another protein, and cyclically permuted sequences. The loss combines

- a pairwise ranking term that pushes the native energy below every decoy energy,
- a finite-difference denoising score-matching term on the distance features, which keeps the native structure near a minimum of the energy (its weight is scaled to match the ranking term's gradient norm),
- a small L2 regularizer on the energy values.

Useful options: `--num_epochs`, `--max_steps`, `--seq_len` (proteins longer than this are skipped), `--emb_projection {none,mlp,low_rank}`, `--model_arch {pem,graph_transformer}`. The script also supports multi-GPU training with `torchrun` (DistributedDataParallel). Checkpoints go to `CFG.model_path` (`./res/...`), per-step and per-epoch CSV logs to `./logs/`.

`Training/train.py` builds the model with light attention and the embedding projection set in `CFG`, and uses `CFG.graph_mode = "current"`, so its checkpoints are not drop-in replacements for `25_final_model.pt`: build the model with the same options to load them. Checkpoints record `cb_mode` and `graph_mode`.

## Megascale fine-tuning

`Megascale-fineTuning/` fine-tunes a trained energy model on the Megascale (K50) stability data, predicting dG = E(unfolded) - E(folded) for every variant of a protein. It expects

- `./data/Processed_K50_dG_datasets/training_data/<protein>/` (coordinates, dG, mask, one-hot and ProtT5 embedding tensors per protein),
- `./data/Processed_K50_dG_datasets/mutation_datasets/<protein>.csv` (variants, `mut_type` column),
- `./data/ThermoMPNN/mega_test.csv`, the proteins held out as the test set.

```bash
# 5-fold cross-validation; only the last layers are trained (freeze phase)
python Megascale-fineTuning/train.py
# train on all training proteins, with a held-out split for epoch selection
python Megascale-fineTuning/train.py --full_data
# phase 2: unfreeze all layers and continue at a low learning rate
python Megascale-fineTuning/train.py --unfreeze_from Megascale-fineTuning/models/<run>/kf_all_epoch_<n>.pt
# evaluate a checkpoint; writes per-variant and per-protein CSVs to Megascale-fineTuning/evaluation/
python Megascale-fineTuning/evaluate.py --trained_model_path <checkpoint>
```

By default both scripts start from `data/Trained_models/25_final_model.pt`. Pass `--trained_model_path` for another checkpoint and `--light_attention` when that checkpoint was trained with light attention (for example by `Training/train.py`). Other options of `train.py`: `--loss_mode {dg,ddg,joint}`, `--epochs`, `--fold`, `--max_folds`, `--no_freeze`, `--run_tag`. Validation reports the dG Pearson correlation and the ddG Pearson correlation (pooled and per protein) and RMSE.

## C-beta conventions

The model input uses four atoms per residue: N, CA, C and a C-beta. How the C-beta is obtained depends on the data source.

| Data | C-beta | Distance from CA |
|---|---|---|
| CASP12 tensors, PDB files (`model/data_loader.py`, `Utils/train_utils.add_cb`, `Utils/pdb_parser.py`) | virtual C-beta built from N, CA, C by `model/cbeta.py`, mode set by `CFG.cb_mode` | `"legacy"` about 0.015 Å, `"ideal"` 1.53 Å |
| Megascale data (`Processed_K50_dG_datasets`) | measured C-beta read from the PDB; for glycine the HA2 hydrogen is stored in the C-beta slot | measured about 1.53 Å, glycine about 1.09 Å |

`CFG.cb_mode` in `model/model_cfg.py`:

- `"legacy"` (default) reproduces the original construction, in which the fitted constants are divided by 100. This places the "C-beta" about 0.015 Å from CA, so its distance channels nearly duplicate the CA channels. `25_final_model.pt` and every other checkpoint of this pipeline were trained this way, so keep `"legacy"` when evaluating or fine-tuning them.
- `"ideal"` builds the correct ideal C-beta, 1.53 Å from CA. Use it for new training runs.

`save_checkpoint` records the `cb_mode` in each checkpoint, and `load_checkpoint` prints a warning when it differs from `CFG.cb_mode`. Checkpoints saved before this field existed, including `25_final_model.pt`, are treated as `"legacy"`.

### Graph conventions (`CFG.graph_mode`)

The released checkpoint also depends on how the GAT branch of `PEM` builds its input:

- `"legacy"` (default): the GAT branch reads the second half of the bonded features and uses one directed edge per residue pair. `25_final_model.pt` needs this mode.
- `"current"`: the GAT branch reads the summed distance features and uses edges in both directions. `Training/train.py` uses it for new runs.

Like `cb_mode`, the mode is recorded in checkpoints and checked by `load_checkpoint`; older checkpoints are treated as `"legacy"`. `PEM(..., graph_mode=...)` overrides `CFG.graph_mode` for one model.

## Known limitations

- **C-beta placement.** The original virtual C-beta construction divides its fitted constants by 100, so the "C-beta" sits about 0.015 Å from CA instead of 1.53 Å and adds almost no information beyond CA. The released model was trained with this input, so `CFG.cb_mode = "legacy"` stays the default to keep its predictions unchanged. Set `CFG.cb_mode = "ideal"` for new training runs; the mode is stored in checkpoints and `load_checkpoint` warns on a mismatch. Megascale data are not affected: they use the measured C-beta.

## License

MIT, see [LICENSE](LICENSE).
