import os
import math
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader as TorchDataLoader

from torch_geometric.data import Data
from torch_geometric.loader import DataLoader as PyGDataLoader
from torch_geometric.nn import GCNConv, global_mean_pool as gap

from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Descriptors, Crippen, Lipinski
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

warnings.filterwarnings('ignore')

ML_params= {
    'RF': {"max_depth": 10, "max_features": "sqrt", "min_samples_leaf": 9, "min_samples_split": 2, "n_estimators": 150,
           "random_state": 42},
    'XGBoost': {"learning_rate": 0.2, "max_depth": 7, "min_child_weight": 6, "n_estimators": 200, "random_state": 42},
    'KNN': {"algorithm": "brute", "n_neighbors": 6, "weights": "uniform"},
    'SVC': {"C": 50, "gamma": 0.0001, "kernel": "rbf", "probability": True, "random_state": 42}
}


def one_hot_encoding_unk(value, known_list):
    encoding = [0] * (len(known_list) + 1)
    index = known_list.index(value) if value in known_list else -1
    encoding[index] = 1
    return encoding


def get_atom_features(atom):
    atom_features = {
        'atomic_num': list(range(100)),
        'total_degree': [0, 1, 2, 3, 4, 5],
        'formal_charge': [-3, -2, -1, 0, 1, 2, 3],
        'total_numHs': [0, 1, 2, 3, 4],
        'hybridization': [Chem.rdchem.HybridizationType.SP, Chem.rdchem.HybridizationType.SP2,
                          Chem.rdchem.HybridizationType.SP3, Chem.rdchem.HybridizationType.SP3D,
                          Chem.rdchem.HybridizationType.SP3D2]
    }
    return (one_hot_encoding_unk(atom.GetAtomicNum() - 1, atom_features['atomic_num']) +
            one_hot_encoding_unk(atom.GetTotalDegree(), atom_features['total_degree']) +
            one_hot_encoding_unk(atom.GetFormalCharge(), atom_features['formal_charge']) +
            one_hot_encoding_unk(int(atom.GetTotalNumHs()), atom_features['total_numHs']) +
            one_hot_encoding_unk(int(atom.GetHybridization()), atom_features['hybridization']) +
            [1 if atom.IsInRing() else 0, 1 if atom.GetIsAromatic() else 0, atom.GetMass() * 0.01])


def get_bond_features(bond):
    bt = bond.GetBondType()
    return [
        bt == Chem.rdchem.BondType.SINGLE, bt == Chem.rdchem.BondType.DOUBLE,
        bt == Chem.rdchem.BondType.TRIPLE, bt == Chem.rdchem.BondType.AROMATIC,
        bond.GetIsConjugated() if bt is not None else 0,
        bond.IsInRing() if bt is not None else 0
    ]


def calc_molecular_features(smiles_list):
    prop_funcs = [
        Crippen.MolLogP, AllChem.CalcNumLipinskiHBA, AllChem.CalcNumLipinskiHBD,
        AllChem.CalcNumRotatableBonds, AllChem.CalcNumAmideBonds, AllChem.CalcNumBridgeheadAtoms,
        AllChem.CalcNumHeteroatoms, Lipinski.HeavyAtomCount, AllChem.CalcNumSpiroAtoms,
        AllChem.CalcFractionCSP3, Lipinski.RingCount, AllChem.CalcNumAliphaticRings,
        AllChem.CalcNumAromaticRings, AllChem.CalcNumSaturatedRings, AllChem.CalcNumHeterocycles,
        AllChem.CalcTPSA, Descriptors.MolWt
    ]
    fps = []
    for smiles in smiles_list:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            fps.append(np.zeros(2065))
            continue
        ecfp = np.zeros(2048)
        fp_bit = AllChem.GetMorganFingerprintAsBitVect(mol, 3, nBits=2048)
        DataStructs.ConvertToNumpyArray(fp_bit, ecfp)
        props = np.array([f(mol) for f in prop_funcs])
        fps.append(np.concatenate([ecfp, props]))
    return np.array(fps)


def build_pyg_graph(smiles, label, scaled_fp):
    mol = Chem.MolFromSmiles(smiles)
    xs = [get_atom_features(atom) for atom in mol.GetAtoms()]
    x = torch.tensor(xs, dtype=torch.float)

    edge_indices, edge_attrs = [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        e = get_bond_features(bond)
        edge_indices.extend([[i, j], [j, i]])
        edge_attrs.extend([e, e])

    edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous().view(2,-1) if edge_indices else torch.empty(
        (2, 0), dtype=torch.long)
    edge_attr = torch.tensor(edge_attrs, dtype=torch.float).view(-1, 6) if edge_attrs else torch.empty((0, 6), dtype=torch.float)
    y = torch.tensor([label], dtype=torch.long)
    fp_tensor = torch.tensor(scaled_fp, dtype=torch.float).view(1, -1)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y, mol_fingerprints=fp_tensor, smiles=smiles)


class VectorDataset(Dataset):
    def __init__(self, data, labels, is_cnn=False):
        self.data = torch.tensor(data, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)
        self.is_cnn = is_cnn

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        x = self.data[idx]
        if self.is_cnn:
            x = x.unsqueeze(0)  # (1, 2065)
        return x, self.labels[idx]


class PSGCN(nn.Module):
    def __init__(self, dropout=0.5):
        super().__init__()
        self.conv1 = GCNConv(131, 64)
        self.conv2 = GCNConv(64, 64)
        self.dropout = nn.Dropout(p=dropout)
        self.linear1 = nn.Linear(64 + 2065, 128)
        self.linear2 = nn.Linear(128, 2)

    def forward(self, data):
        x, edge_index, batch, mol_fingerprints = data.x, data.edge_index, data.batch, data.mol_fingerprints
        x1 = F.relu(self.conv1(x.float(), edge_index))
        x1 = self.conv2(x1.float(), edge_index)
        x1 = gap(x1, batch)

        x = torch.cat([x1, mol_fingerprints.reshape(data.num_graphs, 2065)], dim=1)
        features = F.relu(self.linear1(x.float()))
        out = self.linear2(self.dropout(features))
        return out, features


class CrossAttention(nn.Module):
    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        self.query_proj = nn.Linear(d_model, d_model)
        self.key_proj = nn.Linear(d_model, d_model)
        self.value_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, Q, K, V):
        Q_p, K_p, V_p = self.query_proj(Q), self.key_proj(K), self.value_proj(V)
        scores = torch.matmul(Q_p, K_p.transpose(-2, -1)) / math.sqrt(K_p.size(-1))
        attn = self.dropout(torch.softmax(scores, dim=-1))
        return torch.matmul(attn, V_p)


class BiCAM_PS(nn.Module):
    def __init__(self, gcn_in=131, gcn_h1=256, gcn_h2=64, fp_dim=2065, d_model=128, n_emb1=1024, n_emb2=256, dropout=0.3):
        super().__init__()
        self.conv1 = GCNConv(gcn_in, gcn_h1)
        self.conv2 = GCNConv(gcn_h1, gcn_h2)
        self.dropout = nn.Dropout(dropout)

        self.gcn_proj = nn.Linear(1, d_model)
        self.fp_proj = nn.Linear(1, d_model)

        self.cross_attn1 = CrossAttention(d_model, dropout)
        self.cross_attn2 = CrossAttention(d_model, dropout)

        self.fc1 = nn.Linear((fp_dim + gcn_h2) * d_model, n_emb1)
        self.fc2 = nn.Linear(n_emb1, n_emb2)
        self.fc3 = nn.Linear(n_emb2, 2)

    def forward(self, data):
        x, edge_index, batch, mol_fingerprints = data.x, data.edge_index, data.batch, data.mol_fingerprints
        x1 = F.relu(self.conv1(x.float(), edge_index))
        x1 = self.conv2(x1.float(), edge_index)

        gcn_feat = gap(x1, batch).unsqueeze(-1)
        gcn_proj = self.gcn_proj(gcn_feat)
        fp_proj = self.fp_proj(mol_fingerprints.unsqueeze(-1))

        gcn_updated = self.cross_attn1(gcn_proj, fp_proj, fp_proj)
        fp_updated = self.cross_attn2(fp_proj, gcn_proj, gcn_proj)

        fused = torch.cat([fp_updated, gcn_updated], dim=1)
        fused = torch.flatten(fused, start_dim=1)
        out1 = F.relu(self.fc1(fused))
        features = F.relu(self.fc2(self.dropout(out1)))
        out = self.fc3(self.dropout(features))
        return out, features


class DNNModel(nn.Module):
    def __init__(self, dropout=0.5):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.linear1 = nn.Linear(2065, 64)
        self.linear2 = nn.Linear(64, 2)

    def forward(self, x):
        x = F.relu(self.linear1(x.float()))
        return self.linear2(self.dropout(x))


class CNNModel(nn.Module):
    def __init__(self, dropout=0.4):
        super().__init__()
        self.cnn1 = nn.Sequential(nn.Conv1d(1, 16, kernel_size=3, stride=1), nn.MaxPool1d(2))
        self.cnn2 = nn.Sequential(nn.Conv1d(16, 32, kernel_size=3, stride=1), nn.MaxPool1d(2))
        self.dropout = nn.Dropout(p=dropout)
        self.linear1 = nn.Linear(514 * 32, 1024)
        self.linear2 = nn.Linear(1024, 2)

    def forward(self, x):
        x2 = F.relu(self.cnn1(x))
        x2 = self.cnn2(x2)
        x = x2.view(x2.size(0), -1)
        x = F.relu(self.linear1(x.float()))
        return self.linear2(self.dropout(x))


def save_metrics(y_true, y_probs, model_name, output_txt):
    y_pred = np.argmax(y_probs, axis=1)

    acc = accuracy_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_probs[:, 1], average='weighted')
    prec = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    rec = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, digits=4)

    os.makedirs(os.path.dirname(output_txt), exist_ok=True)
    with open(output_txt, 'a', encoding='utf-8') as f:
        f.write(f"==================== Model: {model_name} ====================\n")
        f.write(f"ACC      : {acc:.4f}\n")
        f.write(f"AUC      : {auc:.4f}\n")
        f.write(f"Precision: {prec:.4f}\n")
        f.write(f"Recall   : {rec:.4f}\n")
        f.write(f"F1 score : {f1:.4f}\n")
        f.write(f"Confusion matrix:\n{cm}\n")
        f.write(f"Classification report:\n{report}\n\n")

    print(f"[{model_name}] ACC: {acc:.4f} | AUC: {auc:.4f} | F1: {f1:.4f} -> Saved to {output_txt}")