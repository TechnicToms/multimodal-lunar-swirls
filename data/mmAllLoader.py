import lightning as pl
from torch.utils.data import DataLoader, ConcatDataset, Dataset, random_split
import torch

from typing import Optional, Callable, Dict, Union, List
import random
import os

from .mmRainerGammaData import RainerGammaData
from .mmSwirlData import SwirlData
from helpers.terminalColor import get_logger
tc = get_logger("mmAllLoader", verbosity=1)


class mmAllSwirls(pl.LightningDataModule):
    """Multi-Modal all swirls Data Loader. Loads the data from the given directory and returns the data loader."""
    def __init__(self, data_dir: str, modality_info: Dict[str, Dict[str, Union[int, str, float, list]]], batch_size: int = 32, img_size: int = 64, 
                 stride: int = 32, num_workers: int = 4, transform: Dict[str, Dict[str, Callable]]=None):
        """Multi-Modal all swirls Data Loader. Loads the data from the given directory and returns the data loader.

        Args:
            data_dir (str): Path to the data directory (root of `rainer-gamma` and `swirl` data folder).
            modality_info (Dict[str, Dict[str, Union[int, str, float, list]]]): Information about the used modalities.
            batch_size (int, optional): Batch size, that should be used. Defaults to 32.
            img_size (int, optional): Used image size. Defaults to 64.
            stride (int, optional): Used stride to generate dataset. Defaults to 32.
            num_workers (int, optional): Number of workers for loading the data while trainnig. Defaults to 4.
            transform (Dict[str, Dict[str, Callable]], optional): Transformations that should be returned before returning data batch. Defaults to None.
        """
        super().__init__()
        self.root = data_dir
        
        # Create a large dictionary with all ids of the rainer-gamma and swirl datasets
        self.data_info = {'rainer-gamma': {'root': os.path.join(data_dir, 'rainer-gamma'), 'ids': ['01461', '01806', '01806_2', '01807', '03026', '03027', '03028', '03029', '03373']},
                          'swirl': {'root': os.path.join(data_dir, 'swirl'), 'ids': ['02082', '02608', '02609', '03648', '06602', '06603']},
                          'swirl-airy': {'root': os.path.join(data_dir, 'swirl-airy'), 'ids': ['02094', '02619', '02620', '06613', '06614', '06615', '06616']},
                          'swirl-goddard-c': {'root': os.path.join(data_dir, 'swirl-goddard-c'), 'ids': ['01671', '06538']},
                          'swirl-moscoviense': {'root': os.path.join(data_dir, 'swirl-moscoviense'), 'ids': ['02305', '02307', '02308', '02833', '05786', '06129', '06824']},
                          'swirl-mare-ingenii': {'root': os.path.join(data_dir, 'swirl-mare-ingenii'), 'ids': ['01591', '02289', '02290', '02465', '02818', '03161', '03162', '03163', '03164', '04547', '04728']},
                          'swirl-gerasimovich': {'root': os.path.join(data_dir, 'swirl-gerasimovich'), 'ids': ['02396', '02741', '02742', '02743']},
                          'swirl-rumfold-t': {'root': os.path.join(data_dir, 'swirl-rumfold-t'), 'ids': ['02263', '02266', '03137', '03138', '04521', '04702', '04704']},
                          }

        self.batch_size = batch_size
        self.num_workers = num_workers

        self.mod_info = modality_info

        self.img_size = img_size
        self.stride = stride
        self.transform = transform

    def setup(self, stage: Optional[str] = None):
        seed = 42
        torch.manual_seed(seed)

        # Build the full list of datasets across all sites once
        num_sites = len(self.data_info)
        all_ids = [ids for site_info in self.data_info.values() for ids in site_info['ids']]

        ids_str = ', '.join('\033[31m"' + str(i) + '"\033[0m' for i in all_ids)
        tc.info(f"Loading {num_sites} sites. Total dataset ids: {ids_str} | total: {len(all_ids)}")

        train_val_datasets = []
        test_datasets = []
        for site, site_info in self.data_info.items():
            current_data_dir = site_info['root']
            DatasetClass = RainerGammaData if site == 'rainer-gamma' else SwirlData
            for current_id in site_info['ids']:
                current_transformation = None
                if self.transform is not None and current_id in self.transform:
                    current_transformation = self.transform[current_id]
                dataset = DatasetClass(current_data_dir, current_id, self.mod_info, self.img_size, self.stride, current_transformation)
                if site == 'swirl-rumfold-t':
                    test_datasets.append(dataset)
                else:
                    train_val_datasets.append(dataset)

        # Split all non-test sites into train / val (90/10)
        full_dataset = ConcatDataset(datasets=train_val_datasets)
        n_total = len(full_dataset)
        n_train = int(round(n_total * 0.90))
        n_val   = int(round(n_total * 0.10))

        # Test set is exclusively swirl-rumfold-t
        test_dataset = ConcatDataset(datasets=test_datasets)

        tc.info(f"Split: {n_train} train / {n_val} val / {len(test_dataset)} test (total {n_total + len(test_dataset)})")

        train_dataset, val_dataset = random_split(
            full_dataset, [n_train, n_val],
            generator=torch.Generator().manual_seed(seed)
        )

        if stage == 'fit' or stage is None:
            self.train_dataset = train_dataset
            self.val_dataset   = val_dataset
            tc.info(f"train patches: {len(self.train_dataset)} | val patches: {len(self.val_dataset)}")

        if stage == 'test' or stage is None:
            self.test_dataset = test_dataset

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers
        )


###################################################################################################################################
#   For testing shapes and training loop without loading the actual data, we can use the following fake dataset and dataloader.   #
###################################################################################################################################
class FAKEData(Dataset):
    def __init__(self, mods: List[str], img_size: int, num_points: int):
        super().__init__()
        self.mods = mods
        self.img_size = img_size
        self.num_points = num_points

    def __len__(self):
        return self.num_points
    
    def __getitem__(self, index: int):
        # Implement your data loading logic here
        output_batch = {mod: {"tensor": torch.randn(1, self.img_size, self.img_size)} for mod in self.mods if mod != "pos"}
        if "pos" in self.mods:
            output_batch["pos"] = {"tokens": torch.randint(0, 142, (24,)), "text": "FAKE_POS_TAGS"}
        return output_batch


class mmAllSwirlsFAKE(pl.LightningDataModule):
    """Multi-Modal all swirls Data Loader. Loads the data from the given directory and returns the data loader."""
    def __init__(self, data_dir: str, modality_info: Dict[str, Dict[str, Union[int, str, float, list]]], batch_size: int = 32, img_size: int = 64, 
                 stride: int = 32, num_workers: int = 4, transform: Dict[str, Dict[str, Callable]]=None):
        """Multi-Modal all swirls Data Loader. Loads the data from the given directory and returns the data loader.

        Args:
            data_dir (str): Path to the data directory (root of `rainer-gamma` and `swirl` data folder).
            modality_info (Dict[str, Dict[str, Union[int, str, float, list]]]): Information about the used modalities.
            batch_size (int, optional): Batch size, that should be used. Defaults to 32.
            img_size (int, optional): Used image size. Defaults to 64.
            stride (int, optional): Used stride to generate dataset. Defaults to 32.
            num_workers (int, optional): Number of workers for loading the data while trainnig. Defaults to 4.
            transform (Dict[str, Dict[str, Callable]], optional): Transformations that should be returned before returning data batch. Defaults to None.
        """
        super().__init__()
        self.root = data_dir
        self.modal_info = modality_info
        self.batch_size = batch_size
        self.img_size = img_size
        self.num_workers = num_workers
        
    def setup(self, stage: Optional[str] = None):
        # Called on every GPU
        # Load your data here
        if stage == 'fit' or stage is None:
            self.train_dataset = FAKEData(mods=list(self.modal_info.keys()), img_size=self.img_size, num_points=1000)
            self.val_dataset = FAKEData(mods=list(self.modal_info.keys()), img_size=self.img_size, num_points=100)

        if stage == 'test' or stage is None:
            self.test_dataset = FAKEData(mods=list(self.modal_info.keys()), img_size=self.img_size, num_points=100)

    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers)

    def val_dataloader(self):
        return DataLoader(self.val_dataset, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers)

    def test_dataloader(self):
        return DataLoader(self.test_dataset, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers)