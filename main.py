import torch
from torch import nn, optim
from torch.utils.data import Dataset, DataLoader, TensorDataset, random_split
from torchvision import transforms
from torchvision.datasets import ImageFolder
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from datasets import load_dataset, ClassLabel

labels = ["napoje","jedzenie","dom_chemia","pojazdy_paliwo","zdrowie_uroda","elektronika","rozrywka","odziez_obuwie","transport_publiczny","uslugi_oplaty"]
ds = load_dataset("json", data_files={
    "train": "data_sets/validation/train.jsonl",
    "validation": "data_sets/validation/val.jsonl",
    "test": "data_sets/validation/test.jsonl"
}, field=None)


def to_features(example):
    example["label"] = example["label_id"]
    return example
ds = ds.map(to_features)

class PurchasesDataset(Dataset):
    def __init__(self, path_jsonl, tokenizer=None, max_length=64, add_numeric=False):
        self.samples = []
        pass

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        pass


ds = ds.map(to_features)
print(ds)


