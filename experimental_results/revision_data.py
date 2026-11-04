"""Data module for the re-training runs: identical to ``data.mmAllLoader.mmAllSwirls`` except that the
held-out complex is a constructor argument instead of the module constant ``TEST_SITE``."""
import os
import sys
from typing import Optional, Dict, List
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from torch.utils.data import ConcatDataset, random_split
from data.mmAllLoader import mmAllSwirls, tc
from data.mmRainerGammaData import RainerGammaData
from data.mmSwirlData import SwirlData


class RevisionDataModule(mmAllSwirls):
    def __init__(self, *args, heldout_complex: str = 'swirl-rumfold-t', **kwargs):
        super().__init__(*args, **kwargs)
        assert heldout_complex in self.data_info, heldout_complex
        self.heldout_complex = heldout_complex

    def setup(self, stage: Optional[str] = None):
        seed = 42
        torch.manual_seed(seed)
        train_val_datasets, test_datasets = [], []
        self.site_lengths: Dict[str, int] = {}
        for site, site_info in self.data_info.items():
            DatasetClass = RainerGammaData if site == 'rainer-gamma' else SwirlData
            for current_id in site_info['ids']:
                current_transformation = self.transform[current_id] if (self.transform is not None and current_id in self.transform) else None
                dataset = DatasetClass(site_info['root'], current_id, self.mod_info, self.img_size, self.stride, current_transformation)
                self.site_lengths[f"{site}/{current_id}"] = len(dataset)
                (test_datasets if site == self.heldout_complex else train_val_datasets).append(dataset)

        full_dataset = ConcatDataset(datasets=train_val_datasets)
        n_total = len(full_dataset)
        n_train = int(round(n_total * 0.90))
        n_val = int(round(n_total * 0.10))
        test_dataset = ConcatDataset(datasets=test_datasets)
        tc.info(f"[heldout={self.heldout_complex}] Split: {n_train} train / {n_val} val / {len(test_dataset)} test")
        train_dataset, val_dataset = random_split(full_dataset, [n_train, n_val], generator=torch.Generator().manual_seed(seed))
        if stage == 'fit' or stage is None:
            self.train_dataset, self.val_dataset = train_dataset, val_dataset
        if stage == 'test' or stage is None:
            self.test_dataset = test_dataset
        self.split_summary = {"heldout_complex": self.heldout_complex, "n_train": n_train, "n_val": n_val, "n_test": len(test_dataset),
                              "stride": self.stride, "img_size": self.img_size, "split_seed": seed, "site_lengths": self.site_lengths}
