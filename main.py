import json
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from tqdm import tqdm
from torch import nn, optim
from torch.utils.data import Dataset, DataLoader, TensorDataset, random_split
from torchvision import transforms
from torchvision.datasets import ImageFolder
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from datasets import load_dataset, ClassLabel

# data preparation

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


train_ds = PurchasesDataset("data_sets/validation/train.jsonl", tok)
val_ds   = PurchasesDataset("data_sets/validation/val.jsonl", tok)
test_ds  = PurchasesDataset("data_sets/validation/test.jsonl", tok)

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
val_loader   = DataLoader(val_ds, batch_size=64, shuffle=False)
test_loader  = DataLoader(test_ds, batch_size=64, shuffle=False)

#training model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_labels = 10

model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-multilingual-cased",
    num_labels=num_labels
).to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
epochs = 3

def accuracy(loader):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(**{k:v for k,v in batch.items() if k!="labels"}).logits
            preds = logits.argmax(dim=-1)
            correct += (preds == batch["labels"]).sum().item()
            total += batch["labels"].size(0)
    return correct / total if total else 0.0

for ep in range(1, epochs+1):
    model.train()
    pbar = tqdm(train_loader, desc=f"Epoch {ep}")
    for batch in pbar:
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**batch)
        loss = out.loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        pbar.set_postfix(loss=float(loss))
    val_acc = accuracy(val_loader)
    print(f"Val acc: {val_acc:.4f}")

id2label = {
    0:"napoje", 1:"jedzenie", 2:"dom_chemia", 3:"pojazdy_paliwo", 4:"zdrowie_uroda",
    5:"elektronika", 6:"rozrywka", 7:"odziez_obuwie", 8:"transport_publiczny", 9:"uslugi_oplaty"
}
label2id = {v:k for k,v in id2label.items()}


model.config.id2label = id2label
model.config.label2id = label2id

save_dir = "checkpoints/purchases_distilmbert"
model.save_pretrained(save_dir)
tok.save_pretrained(save_dir)
print("Saved to:", save_dir)

# b = next(iter(train_loader))
# print(b["input_ids"].shape, b["attention_mask"].shape, b["labels"].shape)
