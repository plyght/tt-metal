# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.

# SPDX-License-Identifier: Apache-2.0

import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader


class ETTDataset(Dataset):
    def __init__(
        self,
        data_path,
        context_length=512,
        prediction_length=96,
        split="train",
        target_columns=None,
        scale=True,
    ):
        self.context_length = context_length
        self.prediction_length = prediction_length
        self.split = split
        self.scale = scale

        df = pd.read_csv(data_path)

        if "date" in df.columns:
            df = df.drop(columns=["date"])

        if target_columns is None:
            target_columns = df.columns.tolist()

        self.data = df[target_columns].values

        train_size = int(0.6 * len(self.data))
        val_size = int(0.2 * len(self.data))

        if split == "train":
            self.data = self.data[:train_size]
        elif split == "val":
            self.data = self.data[train_size : train_size + val_size]
        elif split == "test":
            self.data = self.data[train_size + val_size :]

        if self.scale:
            self.mean = self.data.mean(axis=0, keepdims=True)
            self.std = self.data.std(axis=0, keepdims=True)
            self.data = (self.data - self.mean) / (self.std + 1e-8)

        self.num_channels = self.data.shape[1]

    def __len__(self):
        return len(self.data) - self.context_length - self.prediction_length + 1

    def __getitem__(self, idx):
        past_values = self.data[idx : idx + self.context_length]
        future_values = self.data[
            idx + self.context_length : idx + self.context_length + self.prediction_length
        ]

        past_values = torch.FloatTensor(past_values)
        future_values = torch.FloatTensor(future_values)

        return {
            "past_values": past_values,
            "future_values": future_values,
        }


def create_dataloader(
    data_path,
    context_length=512,
    prediction_length=96,
    batch_size=32,
    split="train",
    target_columns=None,
    scale=True,
    num_workers=0,
):
    dataset = ETTDataset(
        data_path=data_path,
        context_length=context_length,
        prediction_length=prediction_length,
        split=split,
        target_columns=target_columns,
        scale=scale,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=num_workers,
        pin_memory=True,
    )

    return dataloader


def load_etth1_dataset(
    context_length=512,
    prediction_length=96,
    batch_size=32,
    data_dir="./data",
):
    train_loader = create_dataloader(
        data_path=f"{data_dir}/ETTh1.csv",
        context_length=context_length,
        prediction_length=prediction_length,
        batch_size=batch_size,
        split="train",
    )

    val_loader = create_dataloader(
        data_path=f"{data_dir}/ETTh1.csv",
        context_length=context_length,
        prediction_length=prediction_length,
        batch_size=batch_size,
        split="val",
    )

    test_loader = create_dataloader(
        data_path=f"{data_dir}/ETTh1.csv",
        context_length=context_length,
        prediction_length=prediction_length,
        batch_size=batch_size,
        split="test",
    )

    return train_loader, val_loader, test_loader
