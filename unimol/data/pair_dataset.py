# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
import json
import os
import re

import math
from functools import lru_cache

import torch
from torch.nn.utils.rnn import pad_sequence
from unicore.data import UnicoreDataset
import numpy as np
from . import data_utils
import rdkit
from rdkit import Chem
from rdkit import DataStructs
from rdkit.Chem import rdFingerprintGenerator
from multiprocessing import Pool
from tqdm import tqdm

def get_fp(smiles):
    mol = Chem.MolFromSmiles(smiles)
    fp_numpy = np.zeros((0,), np.int8)  # Generate target pointer to fill
    if mol is None:
        return None
    fingerprints_vect = rdFingerprintGenerator.GetCountFPs(
        [mol], fpType=rdFingerprintGenerator.MorganFP
    )[0]
    DataStructs.ConvertToNumpyArray(fingerprints_vect, fp_numpy)
    return fp_numpy

class PairDataset(UnicoreDataset):
    def __init__(self, args, pocket_dataset, mol_dataset, labels, split, use_cache=True, cache_dir=None):
        self.args = args
        self.pocket_dataset = pocket_dataset
        self.mol_dataset = mol_dataset
        self.labels = labels
        self.nci_dict = None
        if getattr(args, "nci_freq_path", None):
            if os.path.exists(args.nci_freq_path):
                self.nci_dict = {}
                with open(args.nci_freq_path) as f:
                    for line in f:
                        if not line.strip():
                            continue
                        record = json.loads(line)
                        self.nci_dict.update(record)

        # use cached indices to speed up repeated loading
        if use_cache and cache_dir is not None:
            cache_root = os.path.join(cache_dir, "cache")
            os.makedirs(cache_root, exist_ok=True)
            pocket_name2idx_file = os.path.join(cache_root, "pocket_name2idx_train_blend.json")
            if os.path.exists(pocket_name2idx_file):
                self.pocket_name2idx = json.load(open(pocket_name2idx_file))
            else:
                self.pocket_name2idx = {x["pocket_name"]: i for i, x in enumerate(self.pocket_dataset)}
                json.dump(self.pocket_name2idx, open(pocket_name2idx_file, "w"))
            mol_smi2idx_file = os.path.join(cache_root, "mol_smi2idx_train_blend.json")
            if os.path.exists(mol_smi2idx_file):
                self.mol_smi2idx = json.load(open(mol_smi2idx_file))
            else:
                self.mol_smi2idx = {x["smi_name"]: i for i, x in enumerate(self.mol_dataset)}
                json.dump(self.mol_smi2idx, open(mol_smi2idx_file, "w"))
        else:
            self.pocket_name2idx = {x["pocket_name"]: i for i, x in enumerate(self.pocket_dataset)}
            self.mol_smi2idx = {x["smi_name"]: i for i, x in enumerate(self.mol_dataset)}

        # filter out label entries whose pockets are not available
        filtered = []
        for entry in self.labels:
            valid_pockets = [p for p in entry["pockets"] if p in self.pocket_name2idx]
            if valid_pockets:
                entry["pockets"] = valid_pockets
                filtered.append(entry)
        self.labels = filtered

        if len(labels) > 0:
            if "pdb_id" in labels[0]:
                self.protein_id_field = "pdb_id"
            else:
                self.protein_id_field = "uniprot"
        else:
            self.protein_id_field = "pdb_id"

        prot_ids = [x[self.protein_id_field] for x in self.labels]
        self.prot_id_dict = {x: i for i, x in enumerate(set(prot_ids))}
        self.split = split
        if self.split == "train":
            self.max_lignum = args.max_lignum # default=16
        else:
            self.max_lignum = args.test_max_lignum # default 512

        if self.split == "train":
            trainidxmap = []
            for idx, assay_item in enumerate(self.labels):
                lig_info = assay_item["ligands"]
                trainidxmap += [idx]*math.ceil(len(lig_info)/max(self.max_lignum, 32))
            self.trainidxmap = trainidxmap

            world_size = int(os.environ.get("WORLD_SIZE", "1"))
            div = self.args.batch_size * world_size
            trunc = (len(self.trainidxmap)//div) * div
            if trunc == 0:
                raise ValueError(f"No training samples remain after truncation, batch_size*world_size={div}")
            self.trainidxmap = self.trainidxmap[:trunc]

        self.epoch = 0

    def __len__(self):
        if self.split == "train":
            return len(self.trainidxmap)
        else:
            return len(self.labels)

    def set_epoch(self, epoch):
        self.epoch = epoch
        self.pocket_dataset.set_epoch(epoch)
        self.mol_dataset.set_epoch(epoch)
        super().set_epoch(epoch)

    def _make_nci_targets(self, prot_id: str, prot_seq: str, n_types: int = 7):
        """
        Build residue-aligned NCI targets for a single protein sequence.
        Returns:
          nci_freq: FloatTensor[L, n_types]
          nci_mask: BoolTensor[L]
        """
        L = len(prot_seq)
        nci_freq = torch.zeros(L, n_types, dtype=torch.float32)
        nci_mask = torch.zeros(L, dtype=torch.bool)

        if self.nci_dict is None:
            return nci_freq, nci_mask

        freq_map = self.nci_dict.get(prot_id, None)
        if freq_map is None:
            return nci_freq, nci_mask

        # Two possibilities in the wild:
        # 1) dict with keys like "A_84": [7-dim]
        # 2) list/array with shape [L?, 7]
        if isinstance(freq_map, dict):
            for key, vec in freq_map.items():
                # key example: "A_84"
                m = re.match(r"([A-Za-z])_(\d+)", key)
                if not m:
                    continue
                # chain = m.group(1)  # currently unused
                resid = int(m.group(2))
                idx = resid - 1  # minimal heuristic: residues are 1-based and contiguous
                if 0 <= idx < L and isinstance(vec, (list, tuple)) and len(vec) == n_types:
                    v = torch.tensor(vec, dtype=torch.float32)
                    s = float(v.sum())
                    if s > 0:
                        v = v / s
                    nci_freq[idx] = v
                    nci_mask[idx] = True
        else:
            # treat as a raw [L?, 7] array
            try:
                arr = torch.tensor(freq_map, dtype=torch.float32)
                if arr.dim() == 2 and arr.size(-1) == n_types:
                    Lc = min(L, arr.size(0))
                    nci_freq[:Lc] = arr[:Lc]
                    nci_mask[:Lc] = True
            except Exception:
                pass

        return nci_freq, nci_mask

    def collater(self, samples):
        ret_pocket = []
        ret_lig = []
        batch_list = []
        act_list = []
        protein_id_list = []
        ret_protein = []
        ret_nci = []
        ret_nci_mask = []
        assay_id_list = []

        if len(samples) == 0:
            return {}
        for pocket, ligs, acts, prot_id, assay_id, prot_seq in samples:
            ret_pocket.append(pocket)
            lignum_old = len(ret_lig)
            ret_lig += ligs
            batch_list.append([lignum_old, len(ret_lig)])
            protein_id_list.append(self.prot_id_dict[prot_id])
            assay_id_list.append(assay_id)
            act_list.append(acts)
            ret_protein.append(prot_seq)

            # Build residue-aligned NCI targets + mask
            if self.nci_dict is not None:
                nci_freq, nci_mask = self._make_nci_targets(prot_id, prot_seq, n_types=7)
                ret_nci.append(nci_freq)
                ret_nci_mask.append(nci_mask)
            # else: nothing appended; we gate below when adding to output

        ret_pocket = self.pocket_dataset.collater(ret_pocket)
        ret_lig = self.mol_dataset.collater(ret_lig)
        out = {"pocket": ret_pocket, "lig": ret_lig, "protein": ret_protein,
               "batch_list": batch_list, "act_list": act_list,
               "protein_id_list": protein_id_list, "assay_id_list": assay_id_list}

        # Pack NCI tensors if present
        if len(ret_nci) > 0:
            out["nci_freq"] = pad_sequence(ret_nci, batch_first=True)            # [B, Lmax, 7]
            out["nci_mask"] = pad_sequence(ret_nci_mask, batch_first=True)       # [B, Lmax]
        return out

    # @lru_cache(maxsize=16)
    def __getitem__(self, idx):
        if self.split == "train":
            t_idx = self.trainidxmap[idx]
        else:
            t_idx = idx

        with data_utils.numpy_seed(1111, idx, self.epoch):
            pocket_name = np.random.choice(self.labels[t_idx]["pockets"], 1, replace=False)[0]

        lig_info = self.labels[t_idx]["ligands"]
        lig_info = [x for x in lig_info if x["smi"] in self.mol_smi2idx]
        prot_id = self.labels[t_idx][self.protein_id_field]
        assay_id = self.labels[t_idx].get("assay_id", "none")
        prot_seq = self.labels[t_idx]["sequence"]
        if len(lig_info) > self.max_lignum:
            with data_utils.numpy_seed(1111, idx, self.epoch):
                lig_idxes = np.random.choice(list(range(len(lig_info))), self.max_lignum, replace=False)
                lig_idxes = sorted(lig_idxes)
                lig_info = [lig_info[idx] for idx in lig_idxes]

        lig_idxes = [self.mol_smi2idx[info["smi"]] for info in lig_info]
        pocket_idx = self.pocket_name2idx[pocket_name]

        lig_act = [info["act"] for info in lig_info]
        pocket_data = self.pocket_dataset[pocket_idx]
        lig_data = [self.mol_dataset[x] for x in lig_idxes]

        return pocket_data, lig_data, lig_act, prot_id, assay_id, prot_seq
