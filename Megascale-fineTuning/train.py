# fine tuning the existing model with mega-scale data
# Path: Megascale-fineTuning/train.py
# Run from the repository root: python Megascale-fineTuning/train.py [options]

import os
import sys
sys.path.append('./')
import glob
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset
from torch.utils.data import DataLoader, Subset
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from model.hydro_net import PEM
from model.model_cfg import CFG
from Utils.train_utils import get_graph, get_unfolded_graph, load_checkpoint
import wandb
from tqdm import tqdm
from sklearn.model_selection import KFold
import gc

# Command line options (parse_known_args keeps unrelated launcher args intact)
_p = argparse.ArgumentParser(add_help=False)
_p.add_argument('--trained_model_path', default='./data/Trained_models/25_final_model.pt',
                help='pretrained energy model checkpoint to fine-tune')
_p.add_argument('--light_attention', action='store_true',
                help='build the model with the light-attention block (needed for checkpoints trained with it, e.g. by Training/train.py)')
_p.add_argument('--loss_mode', default='dg', choices=['dg', 'ddg', 'joint'],
                help='dg: fit dG of every variant; ddg: fit ddG = dG_mut - dG_wt; joint: dg + ddg_weight * ddg')
_p.add_argument('--ddg_weight', type=float, default=1.0, help='weight of the ddG term when --loss_mode joint')
_p.add_argument('--epochs', type=int, default=None, help='override EPOCHS (freeze phase)')
_p.add_argument('--max_folds', type=int, default=None, help='run only the first N folds')
_p.add_argument('--fold', type=int, default=None, help='run ONLY this k-fold index (e.g. to run folds in parallel)')
_p.add_argument('--run_tag', default='', help='suffix appended to MODEL_NAME to keep runs in separate directories')
_p.add_argument('--full_data', action='store_true', help='train on ALL train proteins (no k-fold split); the test proteins stay held out')
_p.add_argument('--val_frac', type=float, default=0.1, help='with --full_data: fraction of train proteins held out for epoch selection; 0 validates on the test proteins')
_p.add_argument('--no_freeze', action='store_true', help='train the whole network from the start (no freeze phase)')
_p.add_argument('--unfreeze_from', default=None, help='phase 2: load this freeze-phase checkpoint, unfreeze ALL layers and train the whole net at low LR')
_p.add_argument('--unfreeze_lr', type=float, default=1e-5, help='LR for the unfreeze phase')
_p.add_argument('--unfreeze_epochs', type=int, default=6, help='epochs for the unfreeze phase')
_a, _ = _p.parse_known_args()

# Constants
COORDS = 'coords_tensor.pt'
DELTA_G = 'deltaG.pt'
MASKS = 'mask_tensor.pt'
ONE_HOT = 'one_hot_encodings.pt'
PROTT5_EMBEDDINGS = 'prott5_embeddings'
VAL_RATIO = 0.2
RANDOM_SEED = 42
NANO_TO_ANGSTROM = 0.1
DEBUG  = False
EPOCHS = 50 if not DEBUG else 1
FREEZE_LAYERS = not _a.no_freeze
CRITERION = "L1"
MODEL_PATH = './Megascale-fineTuning/models'
MINI_BATCH_SIZE = 64
DEVICE = CFG.device
TRAINED_MODEL_PATH = _a.trained_model_path
BASE_MODEL_NAME = os.path.splitext(os.path.basename(TRAINED_MODEL_PATH))[0]
MODEL_NAME = 'PEM_fine_tuned-'+BASE_MODEL_NAME if FREEZE_LAYERS else 'PEM_full_trained-'+BASE_MODEL_NAME
MODEL_NAME += 'kf'
if _a.run_tag:
    MODEL_NAME += f'_{_a.run_tag}'
PRETRAINED = True
TM_PATH = "./data/ThermoMPNN/mega_test.csv"
LR = 1e-4
DROP_OUT = 0.2
REG_LAMBDA = 0
E_REG_LAMBDA = 0.001
UNSTABLE_MUT = True
LIGHT_ATTENTION = _a.light_attention
LOSS_MODE = _a.loss_mode
DDG_WEIGHT = _a.ddg_weight
PILOT_EPOCHS = _a.epochs
MAX_FOLDS = _a.max_folds
ONLY_FOLD = _a.fold
FULL_DATA = _a.full_data
VAL_FRAC = _a.val_frac
UNFREEZE_FROM = _a.unfreeze_from
UNFREEZE_LR = _a.unfreeze_lr
UNFREEZE_EPOCHS = _a.unfreeze_epochs

# config wandb
config = {
    'coords': COORDS,
    'delta_g': DELTA_G,
    'masks': MASKS,
    'one_hot': ONE_HOT,
    'prott5_embeddings': PROTT5_EMBEDDINGS,
    'val_ratio': VAL_RATIO,
    'random_seed': RANDOM_SEED,
    'nano_to_angstrom': NANO_TO_ANGSTROM,
    'debug': DEBUG,
    'epochs': EPOCHS,
    'freeze_layers': FREEZE_LAYERS,
    'model_path': MODEL_PATH,
    'model_name': MODEL_NAME,
    'mini_batch_size': MINI_BATCH_SIZE,
    'device': str(DEVICE),
    'trained_model_path': TRAINED_MODEL_PATH,
    'pretrained': PRETRAINED,
    'lr': LR,
    'dropout': DROP_OUT,
    'reg_lambda': REG_LAMBDA,
    'e_reg_lambda': E_REG_LAMBDA,
    'unstable_mut': UNSTABLE_MUT,
    'light_attention': LIGHT_ATTENTION,
    'loss_mode': LOSS_MODE,
    'val_frac': VAL_FRAC,
    'cb_mode': CFG.cb_mode,
    'graph_mode': CFG.graph_mode,
}

if not os.path.exists(os.path.join(MODEL_PATH, MODEL_NAME)):
    os.makedirs(os.path.join(MODEL_PATH, MODEL_NAME))


def wandb_log(log_dict,run = None):
    if not DEBUG:
        if run is not None:
            run.log(log_dict)
        else:
            wandb.log(log_dict)

def normalize_batch(batch, LLM_EMB = True):
    batch['one_hot'] = batch['one_hot'][:, :, :, :-1]
    batch['coords'] = batch['coords'] * NANO_TO_ANGSTROM
    if not LLM_EMB: # zero prot5 embedding
         batch['prott5'] = torch.zeros_like(batch['prott5'])
    return batch

def build_model():
    """Build the PEM model and load the pretrained weights."""
    model = PEM(layers=CFG.num_layers, gaussian_coef=CFG.gaussian_coef, dropout_rate=CFG.dropout_rate,
                light_attention=LIGHT_ATTENTION).to(DEVICE)
    if PRETRAINED:
        try:
            model, _, _, _, _ = load_checkpoint(TRAINED_MODEL_PATH, model, device=DEVICE)
        except Exception:
            # plain state_dict checkpoints (e.g. the per-epoch files saved by this script)
            model.load_state_dict(torch.load(TRAINED_MODEL_PATH, map_location=DEVICE, weights_only=False))
    return model

class AllProteinValidationDataset(Dataset):

    def __init__(self, tensor_root_dir, mutations_root_dir, train  = True, one_mut = True ):
        self.tensor_root_dir = tensor_root_dir
        self.train = train
        self.mutations_root_dir = mutations_root_dir
        self.protein_dirs = [protein for i, protein in enumerate(os.listdir(self.tensor_root_dir))]
        self.one_mut = one_mut # remove the mutations with more than one mutation
        self.unstable_mut = UNSTABLE_MUT
        # remove the ThermoMPNN test proteins (kept as the held-out test set)
        tm_proteins = pd.read_csv(TM_PATH)
        tm_proteins = tm_proteins['name'].apply(lambda x: x.split(".")[0]).unique().tolist()
        self.test_protein = [protein for protein in self.protein_dirs if protein in tm_proteins]
        self.protein_dirs = [protein for protein in self.protein_dirs if protein not in tm_proteins]
        if DEBUG:
            self.protein_dirs = self.protein_dirs[:5]

    def __len__(self):
        if self.train:
            return len(self.protein_dirs)
        else:
            return len(self.test_protein)

    def __getitem__(self, idx):
        if self.train:
            return self.load_protein_data(self.protein_dirs[idx])
        else:
            return self.load_protein_data(self.test_protein[idx])

    def load_protein_data(self, protein_name):
        protein_dir = os.path.join(self.tensor_root_dir, protein_name)
        mutations_path = os.path.join(self.mutations_root_dir, f'{protein_name}.csv')
        mutations = pd.read_csv(mutations_path)
        mutations = mutations[~mutations['mut_type'].str.contains('ins|del')].reset_index(drop=True)
        # Load and preprocess the data for each protein
        coords_tensor = torch.load(os.path.join(protein_dir, COORDS),weights_only=True)
        delta_g_tensor = torch.load(os.path.join(protein_dir, DELTA_G),weights_only=True)
        mask_tensor = torch.load(os.path.join(protein_dir, MASKS),weights_only=True)
        one_hot_tensor = torch.load(os.path.join(protein_dir, ONE_HOT),weights_only=True)
        embedding_tensor = self.load_embedding_tensor(os.path.join(protein_dir, PROTT5_EMBEDDINGS))

        indexes = set(mutations.index)
        # remove unstable mut
        if not self.unstable_mut:
            indexes -= set(mutations[mutations['ddG_ML'] == '-'].index)

        # remove the mutations with more than one mutation
        if self.one_mut:
            indexes -= set(mutations[mutations['mut_type'].str.contains(':')].index)

        # keep the original order so that row 0 stays the wild type
        indexes = sorted(indexes)
        mutations = mutations.loc[indexes]
        delta_g_tensor = delta_g_tensor[indexes]
        one_hot_tensor = one_hot_tensor[indexes]
        embedding_tensor = embedding_tensor[indexes]

        mutations_data = {
            'name': protein_name,
            'mutations': mutations['mut_type'].to_list(),
            'prott5': embedding_tensor,
            'coords': coords_tensor,
            'one_hot': one_hot_tensor,
            'delta_g': delta_g_tensor,
            'masks': mask_tensor
        }
        return mutations_data

    def load_embedding_tensor(self, embeddings_dir):
        embeddings = []
        all_embedding_files = sorted(glob.glob(os.path.join(embeddings_dir, 'prott5_embedding_*.pt')),
                                     key=lambda x: int(os.path.splitext(x)[0].split('_')[-1]))
        for filename in all_embedding_files:
            if filename.endswith('.pt'):
                embedding_tensor = torch.load(filename,weights_only=True).to('cpu') # load the tensor to cpu memory
                embeddings.append(embedding_tensor)
        return torch.vstack(embeddings)


# Trainer class

class Trainer():
    def __init__(self, model, train_ds, val_ds, device = DEVICE):
        self.model = model.to(device)
        self.train_ds = train_ds
        self.val_ds = val_ds
        self.device = device
        # self.criterion = nn.MSELoss()
        self.criterion = nn.L1Loss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=LR)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, mode='max', factor=0.1, patience=5)
        self.model.to(self.device)
        self.mini_batch_size = MINI_BATCH_SIZE
        self.model_name = 'PEM_fine_tuned' if FREEZE_LAYERS else 'PEM_full_trained'

    def train(self, epochs = 10, kf = 0):
        """
        Train the model
        args:
        epochs: int, number of epochs
        kf: int, kfold number
        """
        run = None
        if not DEBUG:
            run = wandb.init(project='KF-1MUT-MegaScaleFineTuning', config=config, name=MODEL_NAME + f'Kfold{kf}')

        # Freeze the layers and only train the last layers
        if FREEZE_LAYERS:
            for param in self.model.parameters():
                param.requires_grad = False
            for param in self.model.fc2.parameters():
                param.requires_grad = True
            for param in self.model.fc1.parameters():
                param.requires_grad = True
            if LIGHT_ATTENTION:
                for param in self.model.LA.parameters():
                    param.requires_grad = True
        else:
            for param in self.model.parameters():
                param.requires_grad = True
        running_loss = 0
        wandb_step = 0
        pc_corr = torch.tensor(float('nan'))
        for epoch in range(epochs):
            self.model.train()
            for i, batch in enumerate(tqdm(self.train_ds, desc=f'Training Epoch: {epoch}')):
                batch = normalize_batch(batch, True)
                batch_loss = 0
                batch_idx = 1
                for j in range(0, batch['prott5'].size(1), self.mini_batch_size):
                    self.optimizer.zero_grad()
                    output,u_energy,f_energy = self.get_deltaG(batch, j)
                    delta_g = batch['delta_g'][0, j: j + self.mini_batch_size].to(self.device)
                    l1_loss = self.criterion(output, delta_g)
                    # ddG term (the wild type is row 0 of the protein tensors)
                    if LOSS_MODE in ('ddg', 'joint'):
                        wt_dg, _, _ = self.get_wt_deltaG(batch)
                        delta_g_wt = batch['delta_g'][0, 0].to(self.device)
                        ddg_loss = self.criterion(output - wt_dg, delta_g - delta_g_wt)
                    else:
                        ddg_loss = torch.zeros((), device=self.device)
                    if FREEZE_LAYERS:
                        reg_loss = REG_LAMBDA * (F.mse_loss(self.model.fc1.weight,torch.zeros_like(self.model.fc1.weight)) + F.mse_loss(self.model.fc2.weight,torch.zeros_like(self.model.fc2.weight)))
                    else:
                        reg_loss = REG_LAMBDA * sum([F.mse_loss(param,torch.zeros_like(param)) for param in self.model.parameters()])
                    energys = torch.cat((u_energy,f_energy),dim=0)
                    energy_reg = E_REG_LAMBDA * (F.mse_loss(energys,torch.zeros_like(energys)))
                    data_loss = l1_loss if LOSS_MODE == 'dg' else (ddg_loss if LOSS_MODE == 'ddg' else l1_loss + DDG_WEIGHT * ddg_loss)
                    loss = data_loss + reg_loss + energy_reg
                    loss.backward()
                    self.optimizer.step()
                    train_pc_corr = torch.corrcoef(torch.cat((output[None,:],delta_g[None,:])))[0, 1]
                    batch_loss += loss.item()
                    wandb_step += 1
                    wandb_log({'loss': loss.item(), 'epoch': epoch, 'batch': i,'l1_loss': l1_loss.item(), 'reg_loss': float(reg_loss),
                               'energy_reg': energy_reg.item(), 'ddg_loss': float(ddg_loss), 'wandb_step': wandb_step,
                               'train_pc_corr': train_pc_corr},run)
                batch_loss /= batch_idx
                running_loss += batch_loss
                if (i+1) % 100 == 0:
                    wandb_log({'epoch': epoch, 'running_loss': running_loss/100},run)
                    running_loss = 0

            # save the model
            if not DEBUG:
                torch.save(self.model.state_dict(), os.path.join(MODEL_PATH, MODEL_NAME, f'kf_{kf}_epoch_{epoch}.pt'))

            pc_corr, val_loss = self.validate(epoch,run)
            self.model.train()
            # update the learning rate
            self.scheduler.step(pc_corr)
            current_lr = self.optimizer.param_groups[0]['lr']
            wandb_log({'epoch': epoch, 'lr': current_lr}, run)
        return self.model, pc_corr

    def validate(self, epoch, run = None, test = False):
        """
        Validate the model
        args:
        epoch: int, the current epoch
        run: wandb run object
        returns:
        pc_corr: float, pearson correlation of dG
        val_loss: float, validation loss
        """
        self.model.eval()
        val_loss = 0
        val_dg = torch.tensor([],device=self.device)
        val_dg_pred = torch.tensor([],device=self.device)
        ddg_exp_all, ddg_pred_all, perprot_pcc = [], [], []
        with torch.no_grad():
            for i, batch in enumerate(tqdm(self.val_ds,desc=f'Validation Epoch: {epoch}')):
                batch = normalize_batch(batch, True)
                batch_loss = 0
                batch_idx = 1
                prot_dg, prot_pred = [], []   # this protein's variants (for per-protein ddG)
                for j in range(0, batch['prott5'].size(1), self.mini_batch_size):
                    batch_idx += 1
                    delta_g = batch['delta_g'][0, j: j + self.mini_batch_size].to(self.device)
                    output,u_energy,f_energy = self.get_deltaG(batch, j)
                    loss = self.criterion(output,delta_g)
                    energys = torch.cat((u_energy,f_energy),dim=0)
                    energy_reg = E_REG_LAMBDA * (F.mse_loss(energys,torch.zeros_like(energys)))
                    loss += energy_reg
                    batch_loss += loss.item()
                    val_dg = torch.cat((val_dg, delta_g), dim=0)
                    val_dg_pred = torch.cat((val_dg_pred, output), dim=0)
                    prot_dg.append(delta_g); prot_pred.append(output)
                    # clear memory
                    if self.device.type == 'cuda':
                        torch.cuda.empty_cache()
                    gc.collect()
                batch_loss /= batch_idx
                val_loss += batch_loss
                # ddG = variant - wild type (row 0 of this protein)
                pdg = torch.cat(prot_dg); ppred = torch.cat(prot_pred)
                ddg_e = (pdg - pdg[0]); ddg_p = (ppred - ppred[0])
                ddg_exp_all.append(ddg_e); ddg_pred_all.append(ddg_p)
                if ddg_e.numel() >= 3 and torch.std(ddg_p) > 0:
                    perprot_pcc.append(torch.corrcoef(torch.stack([ddg_e, ddg_p]))[0,1].item())
        val_loss /= len(self.val_ds)
        print(f'Validation Loss: {val_loss}')
        pc_corr = torch.corrcoef(torch.cat((val_dg[None,:],val_dg_pred[None,:])))[0, 1]
        # ddG metrics (pooled + mean per protein)
        ddg_e_all = torch.cat(ddg_exp_all); ddg_p_all = torch.cat(ddg_pred_all)
        ddg_pcc = torch.corrcoef(torch.stack([ddg_e_all, ddg_p_all]))[0,1].item()
        ddg_rmse = float(torch.sqrt(torch.mean((ddg_e_all - ddg_p_all)**2)))
        ddg_pcc_pp = float(sum(perprot_pcc)/len(perprot_pcc)) if perprot_pcc else float('nan')
        prefix = 'test' if test else 'val'
        wandb_log({f'{prefix}_loss': val_loss, 'epoch': epoch, f'{prefix}_pc_corr': pc_corr,
                   f'{prefix}_ddg_pcc': ddg_pcc, f'{prefix}_ddg_pcc_pp': ddg_pcc_pp,
                   f'{prefix}_ddg_rmse': ddg_rmse}, run)
        print(f'  ddG PCC={ddg_pcc:.3f}  ddG PCC per protein={ddg_pcc_pp:.3f}  ddG RMSE={ddg_rmse:.3f}')
        return pc_corr, val_loss

    def get_deltaG(self, batch, i, n=None):
        n = self.mini_batch_size if n is None else n
        # move all to the same device
        one_hot_minibatch = batch['one_hot'][0, i: i + n].to(self.device)
        prott5_embedding_minibatch = batch['prott5'][0, i: i + n].to(self.device)
        batch['coords'] = batch['coords'].to(self.device)
        batch['masks'] = batch['masks'].to(self.device)
        # get the graph
        folded_graph_minibatch = torch.stack(
            [get_graph(batch['coords'].squeeze(), one_hot_minibatch[k].squeeze(), prott5_embedding_minibatch[k].squeeze(), batch['masks'].squeeze()) for k in
            range(prott5_embedding_minibatch.size(0))])
        unfolded_graph_minibatch = torch.stack(
            [get_unfolded_graph(batch['coords'].squeeze(), one_hot_minibatch[k].squeeze(), prott5_embedding_minibatch[k].squeeze(), batch['masks'].squeeze()) for k in
            range(prott5_embedding_minibatch.size(0))])

        all_graph_minibatch = torch.cat([folded_graph_minibatch, unfolded_graph_minibatch], dim=0)

        minibatch_energy = self.model(all_graph_minibatch)
        folded_energy = minibatch_energy[:minibatch_energy.size(0) // 2]
        unfolded_energy = minibatch_energy[minibatch_energy.size(0) // 2:]

        return unfolded_energy - folded_energy, unfolded_energy, folded_energy

    def get_wt_deltaG(self, batch):
        """Predicted dG of the wild type (row 0), recomputed in-graph for the ddG loss."""
        one_hot_wt = batch['one_hot'][0, 0:1].to(self.device)
        prott5_wt = batch['prott5'][0, 0:1].to(self.device)
        batch['coords'] = batch['coords'].to(self.device)
        batch['masks'] = batch['masks'].to(self.device)
        folded = get_graph(batch['coords'].squeeze(), one_hot_wt[0].squeeze(), prott5_wt[0].squeeze(), batch['masks'].squeeze()).unsqueeze(0)
        unfolded = get_unfolded_graph(batch['coords'].squeeze(), one_hot_wt[0].squeeze(), prott5_wt[0].squeeze(), batch['masks'].squeeze()).unsqueeze(0)
        energy = self.model(torch.cat([folded, unfolded], dim=0))
        folded_energy = energy[:1]
        unfolded_energy = energy[1:]
        return unfolded_energy - folded_energy, unfolded_energy, folded_energy


def run_training():
    k_folds = 5
    kfold = KFold(n_splits=k_folds, shuffle=True, random_state=RANDOM_SEED)

    results = {}

    prot_ds = AllProteinValidationDataset(tensor_root_dir=tensor_root_dir,
                                          mutations_root_dir=mutations_root_dir, train=True)

    for fold, (train_ids, test_ids) in enumerate(kfold.split(prot_ds)):
        if ONLY_FOLD is not None and fold != ONLY_FOLD:
            continue
        print(f'FOLD {fold}')
        print('--------------------------------')
        # Sample elements randomly from a given list of ids, no replacement.
        train_subsampler = Subset(prot_ds, train_ids)
        test_subsampler = Subset(prot_ds, test_ids)

        # Create the dataloaders
        train_ds = DataLoader(train_subsampler, batch_size=1, shuffle=False)
        val_ds = DataLoader(test_subsampler, batch_size=1, shuffle=False)

        # Create the model
        model = build_model()

        # Train the model
        trainer = Trainer(model, train_ds, val_ds)
        model, pc_corr = trainer.train(epochs = (PILOT_EPOCHS or EPOCHS), kf=fold)
        results[fold] = pc_corr
        wandb.finish()
        if MAX_FOLDS is not None and (fold + 1) >= MAX_FOLDS:
            print(f'Stopping after {fold + 1} fold(s)')
            break

    print(f'K-FOLD CROSS VALIDATION RESULTS FOR {k_folds} FOLDS')
    print('--------------------------------')
    for key, value in results.items():
        print(f'Fold {key}: {value}')


if __name__ == '__main__':
    tensor_root_dir = r'./data/Processed_K50_dG_datasets/training_data'
    mutations_root_dir = r'./data/Processed_K50_dG_datasets/mutation_datasets'
    CFG.dropout_rate = DROP_OUT
    if UNFREEZE_FROM:
        # Phase 2: train the whole network (all layers unfrozen) from a freeze-phase checkpoint at low LR.
        # Trains on all train proteins and validates on the held-out test proteins each epoch.
        FREEZE_LAYERS = False
        LR = UNFREEZE_LR
        prot_ds = AllProteinValidationDataset(tensor_root_dir=tensor_root_dir,
                                              mutations_root_dir=mutations_root_dir, train=True)
        test_ds = AllProteinValidationDataset(tensor_root_dir=tensor_root_dir,
                                              mutations_root_dir=mutations_root_dir, train=False)
        train_dl = DataLoader(prot_ds, batch_size=1, shuffle=True)
        test_dl = DataLoader(test_ds, batch_size=1, shuffle=False)
        model = PEM(layers=CFG.num_layers, gaussian_coef=CFG.gaussian_coef, dropout_rate=CFG.dropout_rate,
                    light_attention=LIGHT_ATTENTION).to(DEVICE)
        sd = torch.load(UNFREEZE_FROM, map_location=DEVICE, weights_only=False)
        model.load_state_dict(sd['model_state_dict'] if isinstance(sd, dict) and 'model_state_dict' in sd else sd)
        print(f'Unfreeze phase from {UNFREEZE_FROM}: all layers trainable, lr={LR}, {UNFREEZE_EPOCHS} epochs, {len(prot_ds)} train proteins')
        trainer = Trainer(model, train_dl, test_dl)
        trainer.train(epochs=UNFREEZE_EPOCHS, kf='full')
    elif FULL_DATA:
        # Train on all train proteins (the ThermoMPNN test proteins are excluded by
        # AllProteinValidationDataset(train=True)). A held-out split of the train proteins is used
        # for epoch selection, so the test proteins are never seen during training
        # (score them afterwards with evaluate.py). VAL_FRAC=0 validates on the test proteins instead.
        prot_ds = AllProteinValidationDataset(tensor_root_dir=tensor_root_dir,
                                              mutations_root_dir=mutations_root_dir, train=True)
        if VAL_FRAC and VAL_FRAC > 0:
            tr_idx, va_idx = train_test_split(list(range(len(prot_ds))), test_size=VAL_FRAC,
                                              random_state=RANDOM_SEED)
            train_dl = DataLoader(Subset(prot_ds, tr_idx), batch_size=1, shuffle=True)
            val_dl = DataLoader(Subset(prot_ds, va_idx), batch_size=1, shuffle=False)
            print(f'Full data: {len(tr_idx)} train / {len(va_idx)} held-out validation proteins')
        else:
            test_ds = AllProteinValidationDataset(tensor_root_dir=tensor_root_dir,
                                                  mutations_root_dir=mutations_root_dir, train=False)
            train_dl = DataLoader(prot_ds, batch_size=1, shuffle=True)
            val_dl = DataLoader(test_ds, batch_size=1, shuffle=False)
            print(f'Full data: {len(prot_ds)} train proteins, validating on the test proteins')
        model = build_model()
        trainer = Trainer(model, train_dl, val_dl)
        trainer.train(epochs=(PILOT_EPOCHS or EPOCHS), kf='all')
    else:
        # Freeze-phase k-fold training (saves kf_{fold}_epoch_{epoch}.pt under MODEL_NAME).
        run_training()
