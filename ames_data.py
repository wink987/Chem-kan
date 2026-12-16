from pathlib import Path
from collections import Counter
import pickle

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator


def add_ecfp4(graphs):
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    for graph in graphs:
        mol = Chem.MolFromSmiles(graph.smiles)
        values = np.zeros(2048, dtype=np.float32)
        DataStructs.ConvertToNumpyArray(generator.GetFingerprint(mol), values)
        graph.ecfp4 = torch.from_numpy(values).unsqueeze(0)
    return graphs

def load_data(data_dir, split_seed=0, split_file='split_input.csv'):
    data_dir = Path(data_dir)
    frame = pd.read_csv(data_dir / split_file)
    cached = {}
    for split in ['train', 'validation', 'test']:
        with (data_dir / f'{split}.pkl').open('rb') as stream:
            cached[split] = pickle.load(stream)
    labels = frame.label.to_numpy(dtype=np.int64)
    ids = np.arange(len(frame))
    train_ids, held_ids = train_test_split(
        ids, test_size=.2, random_state=split_seed, stratify=labels)
    validation_ids, test_ids = train_test_split(
        held_ids, test_size=.5, random_state=split_seed, stratify=labels[held_ids])
    indices = dict(train=train_ids, validation=validation_ids, test=test_ids)
    graphs, stats = {}, {}
    for split, selected_ids in indices.items():
        items = cached[split]
        expected = Counter(zip(frame.smiles.iloc[selected_ids], labels[selected_ids].tolist()))
        observed = Counter((graph.smiles, int(graph.y.item())) for graph in items)
        if expected != observed:
            raise ValueError(f'{split}.pkl does not match the {split_file} split for seed={split_seed}.')
        graphs[split] = add_ecfp4(items)
        positive = int(labels[selected_ids].sum())
        stats[split] = dict(rows=len(items), positive=positive, negative=len(items)-positive)
    return graphs, stats
