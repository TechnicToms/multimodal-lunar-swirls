import torch


def compute_surface_normals(matrix: torch.Tensor, spacing: torch.Tensor) -> torch.Tensor:
    """
    Compute the surface normals of a 2D PyTorch tensor.

    Args:
        matrix (torch.Tensor): 2D PyTorch tensor.

    Returns:
        torch.Tensor: Surface normals of the input tensor. In shape (3, H, W)
    """
    # Compute gradients in x and y directions
    grad_x = torch.gradient(matrix, spacing=spacing, dim=1)[0]
    grad_y = torch.gradient(matrix, spacing=spacing, dim=0)[0]

    # Compute cross product to get surface normal
    normal_z = torch.ones_like(matrix)

    # Normalize the surface normal
    normal = torch.stack((-grad_x, grad_y, normal_z), dim=-1)
    normal = normal / torch.norm(normal, dim=-1, keepdim=True)

    return normal.permute(2, 0, 1)

def lambert_shading(dem: torch.Tensor, L: torch.Tensor, spacing: float=0.5) -> torch.Tensor:
    """Computes the Lambertian reflectance of a given 2D DEM (shape: `[H, W]`) and a given incident light vector `L`.
    For this the spacing of the given DEM is needed to compute the surface normals. 

    Args:
        dem (torch.Tensor): DEM input array of shape `(H, W)`.
        L (torch.Tensor): input solar incidence vectors of shape `(3,)`.
        spacing (float, optional): spacing between the values in `dem` array. Defaults to 0.5.

    Returns:
        torch.Tensor: Lambertian reflectance values
    """
    device = dem.device 

    # Surface normals are already returned normalized
    normals = compute_surface_normals(dem, spacing=spacing)
    
    # Normalize L vector
    l_normalized = L / torch.norm(L)

    # Compute dot product between both
    r = torch.einsum("cij, c -> ij", normals.to(device), l_normalized.to(device))

    return r

def batched_lambert_shading(batched_dem: torch.Tensor, L: torch.Tensor, spacing=0.5) -> torch.Tensor:
    """Wrapper around the `lambert_shading` function. 

    Args:
        batched_dem (torch.Tensor): Batched dem's in shape `(N, C, H, W)`.
        L (torch.Tensor): Solar incidence vector of shape `(3,)`.
        spacing (float, optional): Spacing of DEM values. Defaults to 0.5.

    Returns:
        torch.Tensor: batched lambertian reflectances. 
    """
    n, c, h, w = batched_dem.shape
    device = batched_dem.device

    lambertian_reflectances = torch.zeros((n, c, h, w), device=device)
    # Could the map() function of python be used here?
    for i in range(n):
        lambertian_reflectances[i, 0, ...] = lambert_shading(batched_dem[i, 0, ...], L=L, spacing=spacing)
    return lambertian_reflectances

