import json
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from torch import nn, optim
from torch.utils.data import Dataset, DataLoader, TensorDataset, random_split
from torchvision import transforms
from torchvision.datasets import ImageFolder
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from datasets import load_dataset, ClassLabel

tok = AutoTokenizer.from_pretrained("distilbert-base-multilingual-cased")


class PurchasesDataset(Dataset):
    def __init__(self, path_jsonl, tokenizer=None, max_length=64, target_transform=None):
        self.samples = []
        with open(path_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                self.samples.append(json.loads(line))
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.target_transform = target_transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        r = self.samples[idx]
        enc = self.tokenizer(
            r["text"],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt"
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(r["label_id"], dtype=torch.long)
        return item


train_ds = PurchasesDataset("data_sets/validation/train.jsonl", tok, max_length=64)
train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)

# b = next(iter(train_loader))
# print(b["input_ids"].shape, b["attention_mask"].shape, b["labels"].shape)
