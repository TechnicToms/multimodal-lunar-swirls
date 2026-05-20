import os
from helpers.terminalColor import get_logger
tc = get_logger("dataset", verbosity=1)
from typing import List, Dict, Tuple
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt


def extract_sites_rectangles(dataset_path: str, subdirs: List[str]) -> Dict[str, List[Tuple[int, int, int, int]]]:
    """Extracts rectangles from the given dataset path and subdirectories.

    Args:
        dataset_path (str): Path to the dataset directory.
        subdirs (List[str]): List of subdirectory names to process.

    Returns:
        Dict[str, List[Tuple[int, int, int, int]]]: A dictionary mapping subdirectory names to lists of rectangles, where each rectangle is represented as a tuple of ``(min_lon, max_lon, min_lat, max_lat)``.
    """
    rectangles = {}
    for subdir in subdirs:
        subdir_path = os.path.join(dataset_path, subdir)
        if os.path.isdir(subdir_path):
            tc.info(f"Processing directory: {subdir_path}")

            # Create MiniRF path (check only in s1 subsubdirectory)
            mini_rf_path = os.path.join(subdir_path, "miniRF/s1")
            if not os.path.exists(mini_rf_path):
                tc.warn(f"MiniRF path {mini_rf_path} does not exist. Skipping...")
                continue

            # List all .lbl files in the miniRF path
            lbl_files = [f for f in os.listdir(mini_rf_path) if f.endswith('.lbl')]
            if not lbl_files:
                tc.warn(f"No .lbl files found in {mini_rf_path}. Skipping...")
                continue
            
            # Loop over each .lbl file and extract rectangle coordinates
            for lbl_file in lbl_files:
                lbl_file_path = os.path.join(mini_rf_path, lbl_file)
                with open(lbl_file_path, 'r') as file:
                    lines = file.readlines()

                # Extract rectangle coordinates from the .lbl file
                min_lon, max_lon, min_lat, max_lat = None, None, None, None
                for line in lines:
                    if "WESTERNMOST_LONGITUDE" in line:
                        min_lon = float(line.split('=')[1].split(' ')[1])
                    elif "EASTERNMOST_LONGITUDE" in line:
                        max_lon = float(line.split('=')[1].split(' ')[1])
                    elif "MINIMUM_LATITUDE" in line:
                        min_lat = float(line.split('=')[1].split(' ')[1])
                    elif "MAXIMUM_LATITUDE" in line:
                        max_lat = float(line.split('=')[1].split(' ')[1])

                if None not in (min_lon, max_lon, min_lat, max_lat):
                    rectangles.setdefault(subdir, []).append((min_lon, max_lon, min_lat, max_lat))
                else:
                    tc.warn(f"Could not extract rectangle from {lbl_file_path}. Missing coordinates.")

            tc.info(f"Extracting rectangles from {subdir_path}...")

    return rectangles

def export_sites_to_latex(rectangles: Dict[str, List[Tuple[int, int, int, int]]], output_path: str) -> None:
    """Exports all sites and their coordinates as a LaTeX table.

    Args:
        rectangles (Dict[str, List[Tuple[int, int, int, int]]]): Dictionary of rectangles.
        output_path (str): Path to the output .tex file.
    """
    # Requires: \usepackage{booktabs, multirow, xcolor}
    lines = []
    lines.append(r"% Requires: \usepackage{booktabs,multirow,arydshln}")
    lines.append(r"\begin{table}[ht]")
    lines.append(r"    \centering")
    lines.append(r"    \caption{Extracted Sites and Coordinates}")
    lines.append(r"    \label{tab:extracted_sites}")
    lines.append(r"    \begin{tabular}{llrrrr}")
    lines.append(r"        \toprule")
    lines.append(r"        \textbf{Site} & \textbf{\#} & \textbf{Min Lon ($^\circ$)} & \textbf{Max Lon ($^\circ$)} & \textbf{Min Lat ($^\circ$)} & \textbf{Max Lat ($^\circ$)} \\")
    lines.append(r"        \midrule")

    sorted_sites = sorted(rectangles.items())
    for s_idx, (site, rects) in enumerate(sorted_sites):
        site_label_tex = site.replace("_", r"\_")
        n = len(rects)
        for i, (min_lon, max_lon, min_lat, max_lat) in enumerate(rects):
            if n > 1:
                if i == 0:
                    site_col = rf"\multirow{{{n}}}{{*}}{{\textit{{{site_label_tex}}}}}"
                else:
                    site_col = ""
            else:
                site_col = rf"\textit{{{site_label_tex}}}"
            idx_col = str(i + 1)
            lines.append(f"        {site_col} & {idx_col} & {min_lon:.4f} & {max_lon:.4f} & {min_lat:.4f} & {max_lat:.4f} \\\\")
        # Add a thin rule between sites (except after the last one)
        if s_idx < len(sorted_sites) - 1:
            lines.append(r"        \addlinespace[4pt]")
            lines.append(r"        \hdashline")
            lines.append(r"        \addlinespace[4pt]")

    lines.append(r"        \bottomrule")
    lines.append(r"    \end{tabular}")
    lines.append(r"\end{table}")

    with open(output_path, "w") as f:
        f.write("\n".join(lines) + "\n")

    tc.info(f"LaTeX table written to {output_path}")


def map_rectangles_to_image(rectangles: Dict[str, List[Tuple[int, int, int, int]]], image_size: Tuple[int, int], resoultion: float, test_sites: List[str] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Maps rectangles to an image array, separating train and test sites.

    Args:
        rectangles (Dict[str, List[Tuple[int, int, int, int]]]): Dictionary of rectangles.
        image_size (Tuple[int, int]): Size of the image as (width, height).
        resoultion (float): Resolution of the image in degrees per pixel.
        test_sites (List[str]): List of site names to mark as test sites.

    Returns:
        Tuple[np.ndarray, np.ndarray]: Two arrays representing train and test site rectangles.
    """
    if test_sites is None:
        test_sites = []
    train_array = np.zeros(image_size)
    test_array = np.zeros(image_size)
    for site_name, list_rects in rectangles.items():
        target = test_array if site_name in test_sites else train_array
        for rect in list_rects:
            min_lon, max_lon, min_lat, max_lat = rect
            # Convert coordinates to pixel indices
            x1 = int((min_lon + 180) / resoultion) if min_lon < 180 else int((min_lon - 180) / resoultion)
            x2 = int((max_lon + 180) / resoultion) if max_lon < 180 else int((max_lon - 180) / resoultion)
            y1 = int((90 - min_lat) / resoultion)
            y2 = int((90 - max_lat) / resoultion)

            target[y2:y1, x1:x2] = 1  # Mark rectangle area
    return train_array, test_array


if __name__ == "__main__":
    # Enter the dataset path
    dataset_path = "/home/tsa/lunar-data/swirl-correlations"

    # Find subdirectories
    subdirs = [d for d in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, d))]

    # Extract all sites rectangles
    rectanlges_dict = extract_sites_rectangles(dataset_path, subdirs)

    # Export sites as LaTeX table
    export_sites_to_latex(rectanlges_dict, "moon_chosen_swirls_sites.tex")

    # Load moon background image
    try:
        Image.MAX_IMAGE_PIXELS = 5958389450  # Increase the limit for large images
        moon_background_path = "/home/tsa/lunar-data/global100m/wac/Lunar_LRO_LROC-WAC_Mosaic_global_100m_June2013.tif"  # Update this path to your TIF file
        tc.info(f"Loading moon background image from {moon_background_path}...")
        moon_background_image = Image.open(moon_background_path)
        # Calculate new dimensions for 0.5 degree per pixel resolution
        # Moon is 360 degrees around (longitude) and 180 degrees (latitude)
        resolution = 0.25  # degrees per pixel
        new_width = int(360 / resolution)  # 720 pixels for 360 degrees
        new_height = int(180 / resolution)  # 360 pixels for 180 degrees

        tc.info(f"Resizing moon background image to {new_width}x{new_height} ({resolution} degree per pixel)...")
        moon_background_image = moon_background_image.resize((new_width, new_height), Image.LANCZOS)
        # Convert the PIL Image to a numpy array
        moon_background_array = np.array(moon_background_image)
    except Exception as e:
        tc.error(f"Error loading moon background image: {e}")
        moon_background_image = None

    # map places
    test_sites = ["swirl-rumfold-t"]
    train_sites, test_sites_img = map_rectangles_to_image(rectanlges_dict, (new_height, new_width), resolution, test_sites=test_sites)

    # Darken the background
    moon_darkened = (moon_background_array * 0.5).astype(np.uint8)

    # Create RGBA overlays for full color control
    # Train sites: bright copper/orange glow
    train_rgba = np.zeros((*train_sites.shape, 4))
    train_rgba[train_sites == 1] = [1.0, 0.859375, 0.640625, 0.6]
    # Test sites: bright green glow
    test_rgba = np.zeros((*test_sites_img.shape, 4))
    test_rgba[test_sites_img == 1] = [0.75, 1.0, 0.65, 0.6]

    # Plot rectangles on the moon background
    plt.imshow(moon_darkened, extent=(-180, 180, -90, 90), cmap='gray', vmin=0, vmax=255)
    plt.imshow(train_rgba, extent=(-180, 180, -90, 90), interpolation='none')
    plt.imshow(test_rgba, extent=(-180, 180, -90, 90), interpolation='none')
    plt.ylabel('Latitude (degrees)')
    plt.xlabel('Longitude (degrees)')
    plt.title('Extracted Sites Rectangles on Moon Background')
    plt.tight_layout()
    plt.savefig("moon_chosen_swirls.png", dpi=300)

    plt.figure(figsize=(new_width/100, new_height/100), dpi=100)
    plt.imshow(moon_darkened, extent=(-180, 180, -90, 90), cmap='gray', vmin=0, vmax=255)
    plt.imshow(train_rgba, extent=(-180, 180, -90, 90), interpolation='none')
    plt.imshow(test_rgba, extent=(-180, 180, -90, 90), interpolation='none')
    plt.axis('off')
    plt.tight_layout(pad=0)
    plt.savefig("moon_chosen_swirls_no_axis.png", dpi=300, bbox_inches='tight')
    plt.close()



    tc.success("finished!")