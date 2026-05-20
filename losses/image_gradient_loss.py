import torch


def gradientLoss(target: torch.Tensor, prediction: torch.Tensor) -> torch.Tensor:
    """Computes the gradient between the `target` and `prediction` and computes the error between both.

    Args:
        target (torch.Tensor): Target image batch of shape `(N, C, H, W)`
        prediction (torch.Tensor): Predicions of shape `(N, C, H, W)`

    Returns:
        torch.Tensor: gradient loss
    """
    grad_x_target = torch.gradient(target, dim=-2)[0]
    grad_y_target = torch.gradient(target, dim=-1)[0]
    
    grad_x_prediciton = torch.gradient(prediction, dim=-2)[0]
    grad_y_prediciton = torch.gradient(prediction, dim=-1)[0]
    
    grad_x_loss = torch.nn.functional.l1_loss(grad_x_prediciton, grad_x_target)
    grad_y_loss = torch.nn.functional.l1_loss(grad_y_prediciton, grad_y_target)
    
    return  grad_x_loss + grad_y_loss

