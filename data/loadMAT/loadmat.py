import torch
import numpy as np

import mat73
from scipy.io import loadmat
import h5py

import os
from PIL import Image

from numpy.typing import NDArray
from typing import Dict, Tuple, List, Literal

################
#   M3 Stuff   #
################
def load_mat(path: str, verbose: int=0) -> Tuple[Dict[str, NDArray], bool]:
    """Tries to load a matlab file. If it fails to load the newest standard with `scipy.io.loadmat` the function will try another attempt with the `mat73` library.

    Args:
        path (str): Path to matlab file.
        verbose (int): If warning should be logged set this value to greater 0. Defaults to 0

    Raises:
        ValueError: If the matlab file couldn't be loaded.

    Returns:
        Tuple[Dict[str, NDArray], bool]: Matlab file as dictionary, status, if newest version was loaded or not
    """
    newest_version = True
    try:
        mat = loadmat(path)
    except:
        if verbose > 0:
            print("Loading Error: Will attempt older matlab loading procedure!")
        try:
            mat = mat73.loadmat(path)
            newest_version = False
        except:
            raise ValueError("Still couldn't load matlab file!")
    
    return mat, newest_version

def load_element_abundances(path: str) -> Dict[str, torch.Tensor]:
    """Load the computed element abundances maps.

    Args:
        path (str): Path to element abundances results.

    Raises:
        ValueError: If file couldn't be found.

    Returns:
        Dict[str, torch.Tensor]: Dictionary of all element abundances maps, with the element being the key. 
    """
    file_string = "elem_abund.mat"
    full_path = os.path.join(path, file_string)
    if not os.path.exists(full_path):
        raise ValueError(f"Couldn't find `elem_abund.mat` in {path}!")
    
    elements, b_version = load_mat(full_path)

    elements_total: Dict[str, NDArray] = elements["structElemAbundTotal"]
    element_keys: List[str] = elements_total['ElemLabels']                      # f.e.: ['Ca', 'Al', 'Fe', 'Mg', 'Ti', 'O2', 'Si']
    element_abundances_estimated = elements_total['faElemAbundancesEst']        # shape (W, H, NUM_ELEM)
    
    elem_dict_total = {elem: torch.from_numpy(element_abundances_estimated[:, :, i]) for i, elem in enumerate(element_keys)}

    return elem_dict_total

def load_cube(path: str) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    """Attempts to load the `normalised_data.mat` from the given path. Returns all single cubes and stitched version.

    Args:
        path (str): Path to normalization results folder

    Raises:
        ValueError: If file couldn't be found.

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: stitched cube, list of all original cubes
    """
    file_string = "normalised_data.mat"
    full_path = os.path.join(path, file_string)
    if not os.path.exists(full_path):
        raise ValueError(f"Couldn't find `normalised_data.mat` in {path}!")
    
    normalized_data, b_version = load_mat(full_path)
    # Extract cube
    cubes: List[torch.Tensor] = [torch.from_numpy(single_cube[0]) for single_cube in normalized_data['cellReflCalib']]   # Shape (H, W, C)
    num_cubes: int = len(cubes)

    # convert to torch
    cube = torch.zeros(cubes[0].shape, dtype=torch.float)

    for it, cc in enumerate(cubes):
        # 0 -> Invalid pixel | 1 -> valid pixel
        mask = torch.where(torch.sum(cc, dim=-1)>0.0, 1.0, 0.0).to(torch.bool)
        cube[mask, :] = cc[mask, :].to(torch.float)

    return cube, cubes

def load_wac(path: str) -> torch.Tensor:
    """Load the WAC data from the `registered_data.mat` file.

    Args:
        path (str): Path to the registered data file.

    Raises:
        ValueError: If file couldn't be found.
        ValueError: If WAC data couldn't be loaded (invalid format).

    Returns:
        torch.Tensor: WAC data as tensor.
    """
    file_string = "registered_data.mat"
    full_path = os.path.join(path, file_string)
    if not os.path.exists(full_path):
        raise ValueError(f"Couldn't find `normalised_data.mat` in {path}!")
    
    registered_data, b_version = load_mat(full_path)

    wac = None
    if isinstance(registered_data['cellReflRegistration'][-1], np.ndarray):
        wac = torch.from_numpy(registered_data['cellReflRegistration'][-1])
    elif isinstance(registered_data['cellReflRegistration'][-1], list):
        wac = torch.from_numpy(registered_data['cellReflRegistration'][-1][0])
    else:
        raise ValueError("Couldn't load WAC data!")
    
    return wac

def load_albedo(path: str) -> torch.Tensor:
    """Load the albedo data from the `reconstructed_dem.mat` file.

    Args:
        path (str): Path to the albedo file.

    Raises:
        ValueError: If file couldn't be found.
        ValueError: If albedo data couldn't be loaded (invalid format).

    Returns:
        torch.Tensor: Albedo data as tensor.
    """
    file_string = "reconstructed_dem.mat"
    full_path = os.path.join(path, file_string)
    if not os.path.exists(full_path):
        raise ValueError(f"Couldn't find `reconstructed_dem.mat` in {path}!")
    
    # DEM needs different loading procedure, because of unconvient data structure
    dem_mat_object = h5py.File(full_path)

    # Get albedo data from all elements and combine them
    albedo_arrays: List[NDArray] = []
    
    # Get the reference to cellReflParam
    cellReflParam_ref = dem_mat_object['cellReflParam']
    
    # Loop through all elements in cellReflParam
    for i in range(cellReflParam_ref.shape[0]):
        if len(cellReflParam_ref.shape):
            ref = cellReflParam_ref[i, 0]
        else:
            ref = cellReflParam_ref[i, 0, 0]

        # Check if the reference is a valid h5py.Reference
        if isinstance(ref, h5py.Reference):
            current_albedo = dem_mat_object[ref][()]
            
            # Convert to float64 if it's an object array
            if current_albedo.dtype == np.dtype('O'):
                if isinstance(current_albedo, h5py.Reference):
                    current_albedo = np.array([dem_mat_object[sub_ref][()] for sub_ref in current_albedo], dtype=np.float64)
                else:
                    current_albedo = np.array(current_albedo, dtype=np.float64)
            
            albedo_arrays.append(current_albedo)

        # If the reference is not a valid h5py.Reference, it might be an object array
        elif ref.dtype == np.dtype('O'):
            # Extract the reference object
            obj_ref = ref[0] if ref.size == 1 else ref
            
            # Convert HDF5 reference(s) to actual data
            if isinstance(obj_ref, h5py.Reference):
                current_albedo = dem_mat_object[obj_ref][()]
                albedo_arrays.append(current_albedo)
            elif isinstance(obj_ref, np.ndarray) and obj_ref.dtype == np.dtype('O'):
                # For arrays of references
                current_albedo = np.array([dem_mat_object[r][()] for r in obj_ref if isinstance(r, h5py.Reference)])
                if current_albedo.size > 0:
                    albedo_arrays.append(current_albedo)

    # Initialize albedo with zeros of appropriate shape
    if albedo_arrays:
        albedo = torch.zeros(albedo_arrays[0].shape, dtype=torch.float)
        
        # Combine all arrays (place overlapping)
        for arr in albedo_arrays:
            arr_tensor = torch.from_numpy(arr)
            # Only replace zeros in the target with values from current array
            mask = (albedo == 0) & (arr_tensor != 0)
            albedo[mask] = arr_tensor[mask].to(torch.float)
    else:
        raise ValueError("No valid albedo data found in the file!")

    return albedo.T

#################
#   Temp Stuff  #
#################
def load_brightness_temperature(path: str) -> torch.Tensor:
    """Loads the brightness temperature from the `surface_roughness.mat` file.

    Args:
        path (str): Path to the surface roughness file.

    Raises:
        ValueError: If file couldn't be found.
        ValueError: If brightness temperature data couldn't be loaded (incorrect format).

    Returns:
        torch.Tensor: Brightness temperature as tensor.
    """
    file_string = "surface_roughness.mat"
    full_path = os.path.join(path, file_string)
    if not os.path.exists(full_path):
        raise ValueError(f"Couldn't find `surface_roughness.mat` in {path}!")
    
    surface_roughness_data, b_version = load_mat(full_path)

    num_cube_temperatures = len(surface_roughness_data['cellTrough'])

    brightness_temperature = None
    if isinstance(surface_roughness_data['cellTrough'][0], np.ndarray):
        brightness_temperature = torch.zeros(surface_roughness_data['cellTrough'][0].shape)
    elif isinstance(surface_roughness_data['cellTrough'][0], list):
        brightness_temperature = torch.zeros(surface_roughness_data['cellTrough'][0][0].shape)
    else:
        raise ValueError("Couldn't load brightness temperature data! (incorrect format)")
    
    for i in range(num_cube_temperatures):
        current_bt = torch.from_numpy(surface_roughness_data['cellTrough'][i][0]) if isinstance(surface_roughness_data['cellTrough'][i], list) else torch.from_numpy(surface_roughness_data['cellTrough'][i])
        brightness_temperature = torch.where(brightness_temperature == 0.0, current_bt, brightness_temperature)

    return brightness_temperature

#############################
#    Spectral Parameters    #
#############################
def load_spectral_parameters(path: str, param_name: Literal['lmin1', 'bd1', 'fwhm1', 'csl1', 'ibd1', 'lmin2', 'bd2', 'fwhm2', 'csl2', 'ibd2']) -> torch.Tensor:
    """Load spectral parameters from the `spectral_param.mat` file, given the parameter name.

    Args:
        path (str): Path to the spectral parameters file.
        param_name (Literal['lmin1', 'bd1', 'fwhm1', 'csl1', 'ibd1', 'lmin2', 'bd2', 'fwhm2', 'csl2', 'ibd2']): Name of the spectral parameter to load.

    Raises:
        ValueError: If file couldn't be found.
        ValueError: If spectral parameter data couldn't be loaded (incorrect format).

    Returns:
        torch.Tensor: Spectral parameter as tensor.
    """
    file_string = "spectral_param.mat"
    full_path = os.path.join(path, file_string)
    if not os.path.exists(full_path):
        raise ValueError(f"Couldn't find `spectral_param.mat` in {path}!")
    
    spectral_mat, b_version = load_mat(full_path)
    
    num_cubes_parameter = len(spectral_mat['structSF'][param_name])

    parameter_array = None
    if isinstance(spectral_mat['structSF'][param_name], np.ndarray):
        parameter_array = torch.from_numpy(spectral_mat['structSF'][param_name])
    elif isinstance(spectral_mat['structSF'][param_name], list):
        parameter_array = torch.zeros(spectral_mat['structSF'][param_name][0].shape)
        for i in range(num_cubes_parameter):
            current_param = torch.from_numpy(spectral_mat['structSF'][param_name][i])
            parameter_array = torch.where(current_param > 0.0, current_param, parameter_array)
    else:
        raise ValueError("Couldn't load spectral parameter data! (incorrect format)")

    return parameter_array

##########################
#   Mineral Parameters   #
##########################
def load_mineral_parameters(path: str, param_name: Literal['pyroxene', 'plagioclase', 'olivine', 'ilmenite', 'orthopyroxene', 'pigeonite', 'agglutinates']) -> torch.Tensor:
    """Load mineral composition parameters from the `mineral_composition.mat` file, given the parameter name.

    Args:
        path (str): Path to the mineral composition file.
        param_name (Literal[&#39;pyroxene&#39;, &#39;plagioclase&#39;, &#39;olivine&#39;, &#39;ilmenite&#39;, &#39;orthopyroxene&#39;, &#39;pigeonite&#39;, &#39;agglutinates&#39;]): Name of the mineral parameter to load. Choose from ['pyroxene', 'plagioclase', 'olivine', 'ilmenite', 'orthopyroxene', 'pigeonite', 'agglutinates'].

    Raises:
        ValueError: If file couldn't be found.
        ValueError: If spectral parameter data couldn't be loaded (incorrect format).

    Returns:
        torch.Tensor: Mineral parameter map as tensor.
    """
    file_string = "mineral_composition.mat"
    full_path = os.path.join(path, file_string)
    if not os.path.exists(full_path):
        raise ValueError(f"Couldn't find `mineral_composition.mat` in {path}!")

    if param_name == 'pyroxene':
        param_name = 'pyroxeneTotal'

    spectral_mat, b_version = load_mat(full_path)

    num_cubes_parameter = len(spectral_mat['structMineral'][param_name])

    parameter_array = None
    if isinstance(spectral_mat['structMineral'][param_name], np.ndarray):
        parameter_array = torch.from_numpy(spectral_mat['structMineral'][param_name][0, 0])
    elif isinstance(spectral_mat['structMineral'][param_name], list):
        parameter_array = torch.zeros(spectral_mat['structMineral'][param_name][0].shape)
        for i in range(num_cubes_parameter):
            current_param = torch.from_numpy(spectral_mat['structMineral'][param_name][i])
            parameter_array = torch.where(current_param > 0.0, current_param, parameter_array)
    else:
        raise ValueError("Couldn't load spectral parameter data! (incorrect format)")

    return parameter_array

###############################
#   Digital Elevation Model   #
###############################
def load_dem(path: str) -> torch.Tensor:
    """Load the digital elevation model from the `reconstructed_dem.mat` file.

    Args:
        path (str): Path to the DEM matlab file.

    Raises:
        ValueError: If file couldn't be found.

    Returns:
        torch.Tensor: DEM as tensor.
    """
    file_string = "reconstructed_dem.mat"
    full_path = os.path.join(path, file_string)
    if not os.path.exists(full_path):
        raise ValueError(f"Couldn't find `reconstructed_dem.mat` in {path}!")
    
    # DEM needs different loading procedure, because of unconvient data structure
    dem_mat_object = h5py.File(full_path)
    dem_data = dem_mat_object.get('fmZ')
    dem = torch.from_numpy(np.array(dem_data)).T

    return dem

#############################
#   MiniRF dataset loading  #
#############################
def load_stokes(path: str, rf_id: str) -> torch.Tensor:
    """Load stokes parameters from miniRF data.

    Args:
        path (str): Path to miniRF dataset.
        rf_id (str): ID of the miniRF data.

    Raises:
        ValueError: If file couldn't be found.

    Returns:
        torch.Tensor: Stokes parameters as tensor.
    """
    file_string = f"miniRF_{rf_id}.mat"
    full_path = os.path.join(path, file_string)
    if not os.path.exists(full_path):
        raise ValueError(f"Couldn't find `{file_string}` in {path}!")

    all_params, b_version = load_mat(full_path)

    s1 = np.concatenate(all_params["registered_mini_rf_images"]['s1'][0])
    s2 = np.concatenate(all_params["registered_mini_rf_images"]['s2'][0])
    s3 = np.concatenate(all_params["registered_mini_rf_images"]['s3'][0])
    s4 = np.concatenate(all_params["registered_mini_rf_images"]['s4'][0])

    stokes = torch.from_numpy(np.stack([s1, s2, s3, s4], axis=0))

    return stokes

def load_degree_of_polarization(path: str, rf_id: str) -> torch.Tensor:
    """Loads the degree of polarization from miniRF data.

    Args:
        path (str): Path to miniRF dataset.
        rf_id (str): ID of the miniRF data.

    Raises:
        ValueError: If file couldn't be found.

    Returns:
        torch.Tensor: Stokes parameters as tensor.
    """
    file_string = f"miniRF_{rf_id}.mat"
    full_path = os.path.join(path, file_string)
    if not os.path.exists(full_path):
        raise ValueError(f"Couldn't find `{file_string}` in {path}!")

    all_params, b_version = load_mat(full_path)

    s1 = torch.from_numpy(np.concatenate(all_params["registered_mini_rf_images"]['s1'][0]))
    s2 = torch.from_numpy(np.concatenate(all_params["registered_mini_rf_images"]['s2'][0]))
    s3 = torch.from_numpy(np.concatenate(all_params["registered_mini_rf_images"]['s3'][0]))
    s4 = torch.from_numpy(np.concatenate(all_params["registered_mini_rf_images"]['s4'][0]))

    m = torch.sqrt(s2**2 + s3**2 + s4**2) / (s1 + 0.0001)  # Avoid division by zero

    # Remove invalid border values
    m[m> 1.0] = 1.0  # Clamp values to [0, 1]
    m[m < 0.0] = 0.0  # Clamp values to [0, 1]

    return m

def load_pol(path: str, rf_id: str, pol: Literal['sc-pol', 'op-pol', 'cp-pol']) -> torch.Tensor:
    """Load polarisation data from miniRF dataset.

    Args:
        path (str): Path to miniRF dataset.
        rf_id (str): ID of the miniRF data.
        pol (Literal['sc-pol', 'op-pol', 'cp-pol']): Polarisation type. Choose from ['sc-pol', 'op-pol', 'cp-pol']

    Raises:
        ValueError: If file couldn't be found.
        ValueError: If polarisation type is unknown.

    Returns:
        torch.Tensor: Polarisation data as tensor.
    """

    file_string = f"miniRF_{rf_id}.mat"
    full_path = os.path.join(path, file_string)
    if not os.path.exists(full_path):
        raise ValueError(f"Couldn't find `{file_string}` in {path}!")

    all_params, b_version = load_mat(full_path)

    if pol not in ['sc-pol', 'op-pol', 'cp-pol']:
        raise ValueError("Unknown polarisation type! Choose from ['sc-pol', 'op-pol', 'cp-pol']")

    pol_data = None
    if pol == 'sc-pol':
        pol_data = np.concatenate(all_params["registered_mini_rf_images"]['sc'][0])
    elif pol == 'op-pol':
        pol_data = np.concatenate(all_params["registered_mini_rf_images"]['oc'][0])
    elif pol == 'cp-pol':
        pol_data = np.concatenate(all_params["registered_mini_rf_images"]['cp'][0])
    
    return torch.from_numpy(pol_data)

###################
#   Swirl masks   #
###################
def load_swirl_mask(path: str) -> torch.Tensor:
    """Load swirl mask from the `swirl_XXXXX.png` file.

    Args:
        path (str): Path to swirl mask file.

    Raises:
        ValueError: If file couldn't be found.

    Returns:
        torch.Tensor: Swirl mask as tensor.
    """
    file_string = "swirls.png"
    full_path = os.path.join(path, file_string)
    if not os.path.exists(full_path):
        raise ValueError(f"Couldn't find `swirls.png` in {path}!")
    
    pil_image = Image.open(full_path).convert("L")  # Convert to grayscale
    swirl_mask = torch.from_numpy(np.array(pil_image)).float() / 255.0
    swirl_mask = torch.where(swirl_mask > 0.5, 1.0, 0.0)
    swirl_mask = swirl_mask.to(torch.bool)
    return swirl_mask


if __name__ == "__main__":
    path = "/home/tsa/lunar-data/swirl-correlations/rainer-gamma/m3/rainer_gamma_03028_normalisation"
    
    # mat = load_wac(path)
    # t = load_brightness_temperature(path)
    # dem = load_dem(path)
    # albedo = load_albedo(path)
    # path = "/Users/tsa/Documents - planck/data/swirl/miniRF/matlab"
    # stokes = load_stokes(path, "03648")
    # sc_pol = load_pol(path, "03648", "cp-pol")
    
    pyroxene = load_mineral_parameters(path, "pyroxene")

    # path = "/home/tsa/lunar-data/swirl-correlations/swirl-mare-ingenii/miniRF/matlab"
    # m = load_degree_of_polarization(path, "01591")
    print("finished!")
