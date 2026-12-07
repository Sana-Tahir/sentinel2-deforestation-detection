import os
import numpy as np
import torch
from torch.utils.data import Dataset

IMG_DIR = "data/tiles/images"
MSK_DIR = "data/tiles/masks"
VAL_AREAS = ["rondonia_2"]        # areas kept aside to test the model


def split_files(img_dir=IMG_DIR, val_areas=VAL_AREAS):
    """Split tile names into train and validation lists, by area."""
    files = sorted(f for f in os.listdir(img_dir) if f.endswith(".npy"))
    train = [f for f in files if not any(f.startswith(a) for a in val_areas)]
    val = [f for f in files if any(f.startswith(a) for a in val_areas)]
    return train, val


class TileDataset(Dataset):
    def __init__(self, files, img_dir=IMG_DIR, msk_dir=MSK_DIR, augment=False):
        self.files = files
        self.img_dir = img_dir
        self.msk_dir = msk_dir
        self.augment = augment

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        name = self.files[i]
        img = np.load(os.path.join(self.img_dir, name))     # (4, 256, 256), uint8
        msk = np.load(os.path.join(self.msk_dir, name))     # (256, 256), 0 or 1

        if self.augment:
            if np.random.rand() < 0.5:                      # flip left-right
                img, msk = img[:, :, ::-1], msk[:, ::-1]
            if np.random.rand() < 0.5:                      # flip up-down
                img, msk = img[:, ::-1, :], msk[::-1, :]
            k = np.random.randint(4)                        # rotate 0/90/180/270
            img = np.rot90(img, k, axes=(1, 2))
            msk = np.rot90(msk, k, axes=(0, 1))

        img = torch.from_numpy(np.ascontiguousarray(img)).float() / 255.0
        msk = torch.from_numpy(np.ascontiguousarray(msk)).float().unsqueeze(0)
        return img, msk