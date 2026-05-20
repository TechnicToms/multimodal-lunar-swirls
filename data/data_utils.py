import torch
from typing import Tuple, Dict
from mmRainerGammaData import RainerGammaData
from mmSwirlData import SwirlData

from modalityInfo import MODALITY_INFO, ALL_DATA_IDS_RAINER_GAMMA, ALL_DATA_IDS_SWIRL, ALL_DATA_IDS_SWIRL_AIRY, ALL_DATA_IDS_SWIRL_MOSCOVIENSE, ALL_DATA_IDS_SWIRL_GODDARD_C, ALL_DATA_IDS_SWIRL_MARE_INGENII, ALL_DATA_IDS_SWIRL_GERASIMOVICH

from multiprocessing import Pool
import tqdm
import os


def get_dataset_statistics(data_root: str, data_id: str, modality: str) -> Tuple[float, float]:
    """
    Load RainerGammaData for a given ID and calculate mean and std over color axis
    for a specified input modality.

    Example:
        >>> m, s = get_dataset_statistics('path/to/data', '01461', 'wac')
    
    Args:
        data_root (str): Path to the data directory (root)
        data_id (str): The identifier for the dataset
        modality (str): Input modality to analyze (e.g., 'wac', 'dem', etc.)
        
    Returns:
        Tuple[float, float]: Mean and standard deviation values
    """
    try:
        # Create modality info dictionary
        mod_info = {mod: MODALITY_INFO[mod] for mod in [modality]}  

        # Load the dataset
        dataset = None
        if data_root.endswith('rainer-gamma'):
            dataset = RainerGammaData(root=data_root, id=data_id, mod_info=mod_info, img_size=64, stride=32)
        elif 'swirl' in data_root:
            dataset = SwirlData(root=data_root, id=data_id, mod_info=mod_info, img_size=64, stride=32)
        else:
            raise ValueError("Invalid data root provided / dataset not found")
        
        # Get the data for the specified modality
        # This assumes the dataset has a method to get data by modality
        data = dataset.raw_data[modality]

        if modality in ['stokes', 'sc-pol', 'op-pol', 'cp-pol']:
            data[data > 100] = 0.0
            data[data < -100] = 0.0
        if modality in ['titan', 'calcium', 'aluminum', 'iron', 'magnesium', 'oxygen', 'silicium']:
            data = torch.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
            data[data < -1e-3] = 0.0
            data[data > 1e3] = 0.0
        if modality in ['lmin1', 'bd1', 'fwhm1', 'csl1', 'ibd1', 'lmin2', 'bd2', 'fwhm2', 'csl2', 'ibd2', 'wac', 'dem']:
            data = torch.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
        if modality in ['pyroxene', 'plagioclase', 'olivine', 'ilmenite', 'orthopyroxene', 'pigeonite', 'agglutinates']:
            data = torch.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)

        # Calculate mean and std over the color axis
        # Assuming color axis is the last dimension
        mean_val = float(torch.mean(data[data != 0]))
        std_val = float(torch.std(data[data != 0]))
        if len(data.shape) > 2:
            mean_val = [float(torch.mean(data[i, ...][data[i, ...]!=0])) for i in range(data.shape[0])]
            std_val = [float(torch.std(data[i, ...][data[i, ...]!=0])) for i in range(data.shape[0])]
        
        return mean_val, std_val
    
    except Exception as e:
        print(f"Error processing dataset: {str(e)}, ID: {data_id}")
        return None, None

def process_single_dataset(args) -> Tuple[str, Tuple[float, float]]:
    """Multiprocessing helper function to process a single dataset.

    Args:
        args: data_root, cID, modality

    Returns:
        Tuple[str, Tuple[float, float]]: current dataset ID and datasets statistics
    """
    data_root, cID, modality = args
    return cID, get_dataset_statistics(data_root, cID, modality)

def get_dataset_statistics_all_ids(data_root: str, modality: str) -> Dict[str, Tuple[float, float]]:
    # Create arguments for each dataset
    args_rainer_gamma = [(os.path.join(data_root, 'rainer-gamma'), cID, modality) for cID in ALL_DATA_IDS_RAINER_GAMMA]
    args_swirl = [(os.path.join(data_root, 'swirl'), cID, modality) for cID in ALL_DATA_IDS_SWIRL]
    args_swirl_airy = [(os.path.join(data_root, 'swirl-airy'), cID, modality) for cID in ALL_DATA_IDS_SWIRL_AIRY]
    args_swirl_moscoviens = [(os.path.join(data_root, 'swirl-moscoviense'), cID, modality) for cID in ALL_DATA_IDS_SWIRL_MOSCOVIENSE]
    args_swirl_goddard_c = [(os.path.join(data_root, 'swirl-goddard-c'), cID, modality) for cID in ALL_DATA_IDS_SWIRL_GODDARD_C]
    args_swirl_mare_ingenii = [(os.path.join(data_root, 'swirl-mare-ingenii'), cID, modality) for cID in ALL_DATA_IDS_SWIRL_MARE_INGENII]
    args_swirl_gerasimovich = [(os.path.join(data_root, 'swirl-gerasimovich'), cID, modality) for cID in ALL_DATA_IDS_SWIRL_GERASIMOVICH]
    # Combine all arguments
    args = args_rainer_gamma + args_swirl + args_swirl_airy + args_swirl_moscoviens + args_swirl_goddard_c + args_swirl_mare_ingenii + args_swirl_gerasimovich
    
    # Use multiprocessing to parallelize
    with Pool() as pool:
        results = pool.map(process_single_dataset, args)
    
    # Convert results to dictionary
    stats_dict = {cID: (m, s) for cID, (m, s) in results}
    return stats_dict

def get_dataset_statistics_everything(data_root: str) -> Dict[str, Dict[str, Tuple[float, float]]]:
    stats_dict = {}
    for modality in (pbar:=tqdm.tqdm(MODALITY_INFO.keys(), desc="Processing modalities")):
        pbar.set_description_str(f"Processing modalities ({modality})")
        stats_dict[modality] = get_dataset_statistics_all_ids(data_root, modality)
        
    return stats_dict


def compute_overall_statistics(all_stats: Dict[str, Dict[str, Tuple[float, float]]]) -> Dict[str, Tuple[float, float]]:
    """Compute overall statistics for all modalities.

    Args:
        all_stats (Dict[str, Dict[str, Tuple[float, float]]]): Dictionary containing statistics for each modality and each dataset ID

    Returns:
        Dict[str, Tuple[float, float]]: Modality-wise overall statistics
    """
    overall_statistics = {}

    for modality, stats in all_stats.items():
        current_mod_tuples = torch.zeros(2) if modality != "stokes" else torch.zeros(2, 4)
        for cID, (m, s) in stats.items():
            current_mod_tuples[0] += torch.tensor(m) 
            current_mod_tuples[1] += torch.tensor(s)
        current_mod_tuples /= len(stats)
        overall_statistics[modality] = current_mod_tuples

    return overall_statistics


if __name__ == '__main__':
    # m, s = get_dataset_statistics('/home/tsa/lunar-data/swirl-correlations/rainer-gamma', '03028', 'albedo')
    # print(f"mean: \t\033[1m {m} \033[0m")
    # print(f"std: \t\033[1m {s} \033[0m")

    # stats = get_dataset_statistics_all_ids('/home/tsa/lunar-data/swirl-correlations', 'albedo')

    all_stats = get_dataset_statistics_everything('/media/hdds/tsa/data/swirl-correlations')
    torch.save(all_stats, "data/transformations/data_statistics.pt")

    all_stats = torch.load("data/transformations/data_statistics.pt", weights_only=True)
    summarized_stats = compute_overall_statistics(all_stats)
    torch.save(summarized_stats, "data/transformations/overall_statistics.pt")

    print("Done!")