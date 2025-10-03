import torch
from torch import nn, optim
from torch.utils.data import Dataset, DataLoader, TensorDataset, random_split
from torchvision import transforms
from torchvision.datasets import ImageFolder
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import timm


class PlayingCard(Dataset):
    def __init__(self, data_dir, transform=None):
        self.data = ImageFolder(root=data_dir, transform=transform)

    def __len__(self):
        return len(self.data)
    def __getitem__(self, index):
        return self.data[index]
    @property
    def classes(self):
        return self.data.classes

dataset = PlayingCard(data_dir="/kaggle/input/cards-image-datasetclassification/train")

print(len(dataset))
