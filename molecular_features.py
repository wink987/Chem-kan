import torch
from torch_geometric.data import Batch


NODE_DIM = 84
EDGE_DIM = 12


def collate(data_list):
    batch = Batch.from_data_list(data_list)
    batch.labels = torch.stack([item.y for item in data_list]).view(-1).float()
    batch.smiles_str = [item.smiles for item in data_list]
    return batch
