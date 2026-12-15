"""PyTorch Dataset and DataLoader factories for wafer maps."""

import torch
from torch.utils.data import DataLoader, Dataset

from .preprocessing import preprocess_wafer


class WaferDataset(Dataset):
    """Lazily preprocess waferMap values from a labeled DataFrame."""

    def __init__(self, dataframe, target_size=64):
        self.dataframe = dataframe.reset_index(drop=True)
        self.target_size = target_size

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):
        row = self.dataframe.iloc[index]
        image = preprocess_wafer(row["waferMap"], target_size=self.target_size)
        label = torch.tensor(row["label_id"], dtype=torch.long)
        return image, label


def create_dataloaders(train_df, val_df, test_df, batch_size=64, num_workers=0):
    """Create train/validation/test loaders with the project shuffle policy."""
    pin_memory = torch.cuda.is_available()
    datasets = (WaferDataset(train_df), WaferDataset(val_df), WaferDataset(test_df))
    loaders = (
        DataLoader(datasets[0], batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory),
        DataLoader(datasets[1], batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory),
        DataLoader(datasets[2], batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory),
    )
    return loaders
