from torch.utils.data import Dataset, default_collate
import torch
import torchvision

from .loadMAT.loadmat import load_cube, load_element_abundances, load_wac, load_stokes, load_pol, load_brightness_temperature, load_spectral_parameters, load_dem, load_degree_of_polarization, load_albedo, load_mineral_parameters, load_swirl_mask

import os
import json
# from helpers.terminalColor import terminalColor as tc
from helpers.terminalColor import get_logger
tc = get_logger("RainerGammaData", verbosity=1)

from typing import List, Dict, Callable, Union, Tuple
import re
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from tokenizer.wordpiece.tokenize import tokenize_position
# Load position vocabulary from JSON file
with open(os.path.join(os.path.dirname(__file__), '..', 'tokenizer', 'wordpiece', 'pos_vocabulary.json'), 'r') as f:
    POS_VOCAB = json.load(f)


class RainerGammaData(Dataset):
    def __init__(self, root: str, id: str, mod_info: Dict[str, Dict[str, Union[str, int, List[float]]]], img_size: int, stride: int, transform: Dict[str, Callable]=None):
        """Create a multi-modal dataset from a given set of modalities.

        Args:
            root (str): Root to the `swirl` dataset.
            id (str): ID of swirl data. e.g. `02603`, `06608`, `03648`, ...
            mod_info (Dict[str, Dict[str, Union[str, int, List[float]]]]): Modality info for selected modalities. Can be constructed using `modalityInfo.py`.
            img_size (int): Image size, that should be used accros all modalities.
            stride (int): Stride to go through largescale images. 
            transform (Dict[str, Callable], optional): Transformations, that should be applied right before returning to dataloader. Defaults to None.
        """
        super().__init__()
        self.root = root
        self.id = id
        # Modality related stuff
        self.modality_info = mod_info
        self.used_modalities = list(self.modality_info.keys())
        self.used_image_modalities = [mod for mod in self.used_modalities if self.modality_info[mod]['type'] == 'img']
        self.modality_groups = {'m3': ['wac', 'cube'], 
                                'element_abundances': ['titan', 'calcium', 'aluminum', 'iron', 'magnesium', 'oxygen', 'silicium'],
                                'mineral_abundances': ['pyroxene', 'plagioclase', 'olivine', 'ilmenite', 'orthopyroxene', 'pigeonite', 'agglutinates'],
                                'temperature': ['brightness_temperature'],
                                'geometry': ['dem'],
                                'spectral_parameters': ['lmin1', 'bd1', 'fwhm1', 'csl1', 'ibd1', 'lmin2', 'bd2', 'fwhm2', 'csl2', 'ibd2'],
                                'miniRF': ['stokes', 'sc-pol', 'op-pol', 'cp-pol'],
                                'masks': ['swirl-mask']}
        self.modality_groups_paths = {'m3': os.path.join(self.root, "m3", f"rainer_gamma_{self.id}_normalisation"),
                                      'element_abundances': os.path.join(self.root, "m3", f"rainer_gamma_{self.id}_normalisation"),
                                      'mineral_abundances': os.path.join(self.root, "m3", f"rainer_gamma_{self.id}_normalisation"),
                                      'temperature': os.path.join(self.root, "m3", f"rainer_gamma_{self.id}_normalisation"),
                                      'geometry': os.path.join(self.root, "m3", f"rainer_gamma_{self.id}_normalisation"),
                                      'spectral_parameters': os.path.join(self.root, "m3", f"rainer_gamma_{self.id}_normalisation"),
                                      'miniRF': os.path.join(self.root, "miniRF", "matlab"),
                                      'masks': os.path.join(self.root, "masks", f"rainer_gamma_{self.id}")}
        
        # Transform
        self.transform = transform

        # General parameters
        self.img_size = img_size
        self.stride = stride
        self.ppd: int = 300

        # Load data
        self.raw_data = self.__load_raw_data()

        # Contruct grid
        self.points = self.__contruct_grid()
        # Load lat / long range
        min_lat, max_lat, min_lon, max_lon = self.__load_coords()
        self.lat_range = (min_lat, max_lat)
        self.long_range = (min_lon, max_lon)

    def __load_coords(self) -> Tuple[float, float, float, float]:
        """ Load latitude and longitude range from label file.

        Raises:
            FileNotFoundError: If no label file is found for the given ID.

        Returns:
            Tuple[float, float, float, float]: (min_lat, max_lat, min_lon, max_lon)
        """
        lbl_file_str = os.path.join(self.root, "miniRF", "s1")
        files = [f for f in os.listdir(lbl_file_str) if f.endswith(".lbl") if self.id in f]
        
        if len(files) == 0:
            raise FileNotFoundError(f"No label file found for ID {self.id} in {lbl_file_str}!")

        with open(os.path.join(lbl_file_str, files[0]), 'r') as f:
            lbl_content = f.read()

        # Parse latitude and longitude from label content
        max_lat = float(re.search(r'MAXIMUM_LATITUDE\s*=\s*([-\d.]+)', lbl_content).group(1))
        min_lat = float(re.search(r'MINIMUM_LATITUDE\s*=\s*([-\d.]+)', lbl_content).group(1))
        max_lon = float(re.search(r'EASTERNMOST_LONGITUDE\s*=\s*([-\d.]+)', lbl_content).group(1))
        min_lon = float(re.search(r'WESTERNMOST_LONGITUDE\s*=\s*([-\d.]+)', lbl_content).group(1))

        return (min_lat, max_lat, min_lon, max_lon)

    def __get_lat_long_from_pixel(self, x: int, y: int) -> Tuple[str, str]:
        """ Convert pixel coordinates to latitude and longitude.

        Args:
            x (int): X pixel coordinate.
            y (int): Y pixel coordinate.
        
        Returns:
            Tuple[float, float]: (str, str) in Degrees° Minutes' Seconds" {N, E, S, W}.
        """
        lon = self.long_range[0] + (x + self.img_size // 2) / 300.0
        lat = self.lat_range[1] - (y + self.img_size // 2) / 300.0     # Latitude decreases as y increases
        # Convert decimal degrees to DMS format
        def dd_to_dms(decimal_degrees):
            degrees = int(abs(decimal_degrees))
            minutes_float = (abs(decimal_degrees) - degrees) * 60
            minutes = int(minutes_float)
            seconds = (minutes_float - minutes) * 60
            return degrees, minutes, seconds

        lon_deg, lon_min, lon_sec = dd_to_dms(lon)
        lat_deg, lat_min, lat_sec = dd_to_dms(lat)

        # Determine hemisphere
        lon_dir = 'E' if lon >= 0 else 'W'
        lat_dir = 'N' if lat >= 0 else 'S'

        # Format as DMS string
        lon_dms = f"{lon_deg}°{lon_min}'{lon_sec:.2f}\"{lon_dir}"
        lat_dms = f"{lat_deg}°{lat_min}'{lat_sec:.2f}\"{lat_dir}"
        return lon_dms, lat_dms

    def __load_raw_data(self) -> Dict[str, torch.Tensor]:
        """Load raw data from selected modalities.

        Returns:
            Dict[str, torch.Tensor]: Raw data from selected modalities.
        """
        # Define functions where to grab the data from
        modality_loaders = {
            # M3 related loaders
            'wac': lambda: load_wac(self.modality_groups_paths['m3']),
            'cube': lambda: load_cube(self.modality_groups_paths['m3'])[0],
            # Still M3 but element abundances
            'titan': lambda: load_element_abundances(self.modality_groups_paths['element_abundances'])['Ti'],
            'calcium': lambda: load_element_abundances(self.modality_groups_paths['element_abundances'])['Ca'],
            'aluminum': lambda: load_element_abundances(self.modality_groups_paths['element_abundances'])['Al'],
            'iron': lambda: load_element_abundances(self.modality_groups_paths['element_abundances'])['Fe'],
            'magnesium': lambda: load_element_abundances(self.modality_groups_paths['element_abundances'])['Mg'],
            'oxygen': lambda: load_element_abundances(self.modality_groups_paths['element_abundances'])['O2'],
            'silicium': lambda: load_element_abundances(self.modality_groups_paths['element_abundances'])['Si'],
            # Still M3 but mineral abundances
            'pyroxene': lambda: load_mineral_parameters(self.modality_groups_paths['mineral_abundances'], 'pyroxene'),
            'plagioclase': lambda: load_mineral_parameters(self.modality_groups_paths['mineral_abundances'], 'plagioclase'),
            'olivine': lambda: load_mineral_parameters(self.modality_groups_paths['mineral_abundances'], 'olivine'),
            'ilmenite': lambda: load_mineral_parameters(self.modality_groups_paths['mineral_abundances'], 'ilmenite'),
            'orthopyroxene': lambda: load_mineral_parameters(self.modality_groups_paths['mineral_abundances'], 'orthopyroxene'),
            'pigeonite': lambda: load_mineral_parameters(self.modality_groups_paths['mineral_abundances'], 'pigeonite'),
            'agglutinates': lambda: load_mineral_parameters(self.modality_groups_paths['mineral_abundances'], 'agglutinates'),
            # Still M3 but temperature related
            'brightness_temperature': lambda: load_brightness_temperature(self.modality_groups_paths['temperature']),
            # Still M3 but geometry related
            'dem': lambda: load_dem(self.modality_groups_paths['geometry']),
            'albedo': lambda: load_albedo(self.modality_groups_paths['geometry']),
            # Still M3 but spectral parameters
            'lmin1': lambda: load_spectral_parameters(self.modality_groups_paths['spectral_parameters'], 'lmin1'),
            'bd1': lambda: load_spectral_parameters(self.modality_groups_paths['spectral_parameters'], 'bd1'),
            'fwhm1': lambda: load_spectral_parameters(self.modality_groups_paths['spectral_parameters'], 'fwhm1'),
            'csl1': lambda: load_spectral_parameters(self.modality_groups_paths['spectral_parameters'], 'csl1'),
            'ibd1': lambda: load_spectral_parameters(self.modality_groups_paths['spectral_parameters'], 'ibd1'),
            'lmin2': lambda: load_spectral_parameters(self.modality_groups_paths['spectral_parameters'], 'lmin2'),
            'bd2': lambda: load_spectral_parameters(self.modality_groups_paths['spectral_parameters'], 'bd2'),
            'fwhm2': lambda: load_spectral_parameters(self.modality_groups_paths['spectral_parameters'], 'fwhm2'),
            'csl2': lambda: load_spectral_parameters(self.modality_groups_paths['spectral_parameters'], 'csl2'),
            'ibd2': lambda: load_spectral_parameters(self.modality_groups_paths['spectral_parameters'], 'ibd2'),

            # miniRF related loaders
            'stokes': lambda: load_stokes(self.modality_groups_paths['miniRF'], self.id),
            'sc-pol': lambda: load_pol(self.modality_groups_paths['miniRF'], self.id, 'sc-pol'),
            'op-pol': lambda: load_pol(self.modality_groups_paths['miniRF'], self.id, 'op-pol'),
            'cp-pol': lambda: load_pol(self.modality_groups_paths['miniRF'], self.id, 'cp-pol'),
            'degree-pol': lambda: load_degree_of_polarization(self.modality_groups_paths['miniRF'], self.id),

            # Markings
            'swirl-mask': lambda: load_swirl_mask(self.modality_groups_paths['masks']),
        }

        # Load user selected modalities
        raw_modalities = {}
        for mod in self.used_modalities:
            if mod in modality_loaders:
                raw_modalities[mod] = modality_loaders[mod]()
        return raw_modalities

    def __contruct_grid(self):
        """Construct grid for large scale images."""
        # Extract shape of random modality
        random_mod = next(iter(self.raw_data.keys()))
        h, w = self.raw_data[random_mod].shape[:2]
        if random_mod in ['stokes']:
            h, w = self.raw_data[random_mod].shape[1:3]

        # Construct grid
        x_range = torch.arange(0, w-self.img_size, self.stride)
        y_range = torch.arange(0, h-self.img_size, self.stride)
        gird_x, gird_y = torch.meshgrid(x_range, y_range, indexing='ij')

        points = torch.stack([gird_x, gird_y], dim=-1).view(x_range.shape[0] * y_range.shape[0], -1)

        # Check if any miniRF modality is selected
        # At the moment this is sckipped, since the error is neglectable
        has_black_group = any(mod in self.modality_groups['miniRF'] or mod in self.modality_groups['temperature'] for mod in self.used_modalities)
        if has_black_group:
            used_black_group_modalities = [mod for mod in self.used_modalities if mod in self.modality_groups['miniRF'] + self.modality_groups['temperature']]

            raw_img = self.raw_data[used_black_group_modalities[-1]]
            mask = torch.where(raw_img == 0.0, 1.0, 0.0)
            
            # Create patches using unfold
            patch_sums = None
            if len(mask.shape) == 2:
                # Case: 2 dimensional tensor
                patches = mask.unfold(0, self.img_size, self.stride).unfold(1, self.img_size, self.stride)
                patch_sums = patches.sum(dim=(2,3))
            else:
                # Case: 3 dimensional tensor
                patches = mask.unfold(1, self.img_size, self.stride).unfold(2, self.img_size, self.stride)
                # Select first channel for mask generation
                patch_sums = patches.sum(dim=(3,4))[0, ...]
            
            # Create mask for valid patches (less than 15% black pixels)
            valid_mask = patch_sums < (self.img_size * self.img_size * 0.15)
            valid_mask = valid_mask.flatten()
            
            # Filter points
            points = points[valid_mask]
        
        return points

    def __repr__(self):
        return tc.info(f"SwirlData(root={self.root}, id={self.id}, mods={self.used_modalities}, img_size={self.img_size}, stride={self.stride}, transform={self.transform})")

    def __len__(self):
        return len(self.points)
    
    def __getitem__(self, index):
        if isinstance(index, torch.Tensor):
            index = index.tolist()

        # Gather data
        mod_dict = {}
        if isinstance(index, int):
            mod_dict = {mod: {"tensor": self.raw_data[mod][None, self.points[index][1]:self.points[index][1]+self.img_size, self.points[index][0]:self.points[index][0]+self.img_size]} 
                            if (mod != 'cube') and (mod != 'stokes') else 
                                {"tensor": self.raw_data[mod][:, self.points[index][1]:self.points[index][1]+self.img_size, self.points[index][0]:self.points[index][0]+self.img_size]}
                            for mod in self.used_image_modalities 
                        }
        if isinstance(index, list):
            mod_list = []
            for idx in index:
                mod_dict = {mod: {"tensor": self.raw_data[mod][None, self.points[idx][1]:self.points[idx][1]+self.img_size, self.points[idx][0]:self.points[idx][0]+self.img_size]} 
                            if (mod != 'cube') and (mod != 'stokes') else 
                                {"tensor": self.raw_data[mod][:, self.points[idx][1]:self.points[idx][1]+self.img_size, self.points[idx][0]:self.points[idx][0]+self.img_size]}
                            for mod in self.used_image_modalities 
                        }
                mod_list.append(mod_dict)
            mod_dict = default_collate(mod_list)
        if isinstance(index, slice):
            idx_start = index.start if index.start is not None else 0
            idx_stop = index.stop if index.stop is not None else len(self)
            idx_step = index.step if index.step is not None else 1
            mod_list = []
            for idx in range(idx_start, idx_stop, idx_step):
                mod_dict = {mod: {"tensor": self.raw_data[mod][None, self.points[idx][1]:self.points[idx][1]+self.img_size, self.points[idx][0]:self.points[idx][0]+self.img_size]} 
                            if (mod != 'cube') and (mod != 'stokes') else 
                                {"tensor": self.raw_data[mod][:, self.points[idx][1]:self.points[idx][1]+self.img_size, self.points[idx][0]:self.points[idx][0]+self.img_size]}
                            for mod in self.used_image_modalities 
                        }
                mod_list.append(mod_dict)
            mod_dict = default_collate(mod_list)

        # Clean up data dictionary
        mod_dict = self.__clean_up_data_dictionary(mod_dict)

        if self.transform is not None:
            mod_dict = {mod: {'tensor': self.transform[mod](mod_dict[mod]['tensor'])} if mod != 'swirl-mask' else {'tensor': mod_dict[mod]['tensor']} for mod in self.used_image_modalities}

        pos_strings = None
        if isinstance(index, int):
            lat_str, long_str = self.__get_lat_long_from_pixel(self.points[index][0], self.points[index][1]) 
            pos_strings = f"long={lat_str} lat={long_str}"
        if isinstance(index, list):
            pos_strings = [f"long={self.__get_lat_long_from_pixel(self.points[idx][0], self.points[idx][1])[0]} lat={self.__get_lat_long_from_pixel(self.points[idx][0], self.points[idx][1])[1]}" for idx in index]
        if isinstance(index, slice):
            pos_strings = [f"long={self.__get_lat_long_from_pixel(self.points[idx][0], self.points[idx][1])[0]} lat={self.__get_lat_long_from_pixel(self.points[idx][0], self.points[idx][1])[1]}" for idx in range(idx_start, idx_stop, idx_step)]

        # Tokenize position strings and pad to fixed length
        pad_token_id = POS_VOCAB['token_to_id']['[PAD]']
        max_pos_tokens = self.modality_info['pos']['max_tokens']
        
        def pad_tokens(token_list):
            """Pad or truncate token list to fixed length."""
            if len(token_list) > max_pos_tokens:
                return token_list[:max_pos_tokens]
            else:
                return token_list + [pad_token_id] * (max_pos_tokens - len(token_list))
        
        if isinstance(pos_strings, list):
            padded_tokens = [pad_tokens(tokenize_position(pos, POS_VOCAB['token_to_id'])) for pos in pos_strings]
            mod_dict['pos'] = {"text": pos_strings, "tokens": torch.tensor(padded_tokens, dtype=torch.int64)}
        else:
            padded_tokens = pad_tokens(tokenize_position(pos_strings, POS_VOCAB['token_to_id']))
            mod_dict['pos'] = {"text": pos_strings, "tokens": torch.tensor(padded_tokens, dtype=torch.int64)}
        
        return mod_dict

    def __clean_up_data_dictionary(self, mod_dict: Dict[str, Dict[str, torch.Tensor]]) -> torch.Tensor:
        """Clean up data dictionary by removing invalid values.

        Args:
            tensor (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Tensor with invalid values removed / set to zero.
        """
        updated_mod_dict = {mod: {**d, "tensor": self.__remove_invalid_values(d['tensor'], mod)} for mod, d in mod_dict.items()}
        return updated_mod_dict
    
    @staticmethod
    def __remove_invalid_values(tensor: torch.Tensor, mod: str) -> torch.Tensor:
        """Remove invalid values from tensor.

        Args:
            tensor (torch.Tensor): Input tensor.
            mod (str): Modality of tensor.

        Returns:
            torch.Tensor: Tensor with invalid values removed / set to zero.
        """
        if mod in ['stokes', 'sc-pol', 'op-pol', 'cp-pol']:
            tensor[tensor > 100] = 0.0
            tensor[tensor < -100] = 0.0
        if mod in ['titan', 'calcium', 'aluminum', 'iron', 'magnesium', 'oxygen', 'silicium']:
            tensor = torch.nan_to_num(tensor, nan=0.0, posinf=0.0, neginf=0.0)
            tensor[tensor < -1e-3] = 0.0
            tensor[tensor > 1e3] = 0.0
        if mod in ['lmin1', 'bd1', 'fwhm1', 'csl1', 'ibd1', 'lmin2', 'bd2', 'fwhm2', 'csl2', 'ibd2', 'wac', 'dem']:
            tensor = torch.nan_to_num(tensor, nan=0.0, posinf=0.0, neginf=0.0)
        if mod in ['pyroxene', 'plagioclase', 'olivine', 'ilmenite', 'orthopyroxene', 'pigeonite', 'agglutinates']:
            tensor = torch.nan_to_num(tensor, nan=0.0, posinf=0.0, neginf=0.0)
            
        return tensor


if __name__ == '__main__':
    import matplotlib.pyplot as plt
    from modalityInfo import MODALITY_INFO
    
    root = '/home/tsa/lunar-data/rainer-gamma' 
    mods = ['wac', 'brightness_temperature', 'stokes', 'sc-pol']
    modalitiy_info = {mod: MODALITY_INFO[mod] for mod in mods} 

    data = RainerGammaData(root=root, id='03373', mod_info=modalitiy_info, img_size=64, stride=32)
    print(data)
    tc.info(len(data))

    test = data[342]

    img_wac = test['wac']['tensor'][0, ...]
    img_sc = test['sc-pol']['tensor'][0, ...]
    img_bd1 = test['brightness_temperature']['tensor'][0, ...]

    plt.subplot(1, 3, 1)
    plt.imshow(img_wac, cmap='gray')
    plt.title("wac")
    plt.subplot(1, 3, 2)
    plt.imshow(img_sc)
    plt.title("sc-pol")
    plt.subplot(1, 3, 3)
    plt.imshow(img_bd1)
    plt.title("brightness_temperature")
    plt.show()

    tc.success("finished!")