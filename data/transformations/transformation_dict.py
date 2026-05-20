import torch
import torchvision.transforms as transforms

from typing import Dict, Tuple

from .normalize import MeanScaler

import sys
sys.path.append(".")
from data.modalityInfo import ALL_DATA_IDS

overall_stats: Dict[str, Tuple[float, float]] = torch.load("data/transformations/overall_statistics.pt", weights_only=True)

transformation_dict = {
    cID: {mod: transforms.Normalize(mean=overall_stats[mod][0], std=overall_stats[mod][1]) if mod != 'dem' else MeanScaler()
          for mod in overall_stats.keys()} 
    for cID in ALL_DATA_IDS
}