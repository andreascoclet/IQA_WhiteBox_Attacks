import numpy as np
import torch

from utils.masks import make_mask


# Masked iterative FGSM: I-FGSM whose additive is multiplied by a dilated Sobel mask,
# so the noise goes into detailed regions and stays out of smooth ones (sky, walls, ...)
def attack(image, model=None, metric_range=100, device='cpu',
           eps=10 / 255,
           iters=10,
           alpha=1 / 255,
           masking_func=make_mask):
    """
    Attack function.
    Args:
    image: (torch.Tensor of shape [1,3,H,W]) clear image to be attacked.
    model: (PyTorch model): Metric model to be attacked. Should be an object of a class that inherits torch.nn.module and has a forward method that supports backpropagation.
    metric_range: (float) approximate range of metric values (used to normalize the loss).
    device (str or torch.device()): Device to use in computaions.
    eps: (float) maximum allowed pixel-wise difference between clear and attacked images (in 0-1 scale).
    iters: (int) number of iterations.
    alpha: (float) step size for signed gradient methods.
    masking_func: (callable) takes the clear image and returns np.ndarray [H,W] with values in [0,1].
    Returns:
        torch.Tensor of shape [1,3,H,W]: adversarial image with same shape as image argument.
    """
    image = image.clone().to(device)

    # The mask is computed once on the clear image and does not change during the attack
    mask = masking_func(image)
    mask = torch.tensor(mask.astype(np.float32))[None, None].to(device)

    additive = torch.zeros_like(image).requires_grad_(True)

    for i in range(iters):
        tmp = torch.clamp(image + mask * additive, 0, 1)
        loss = 1 - model(tmp).mean() / metric_range
        loss.backward()

        additive.data = additive.data - alpha * torch.sign(additive.grad)
        additive.data.clamp_(-eps, eps)
        additive.grad.zero_()

    # mask is in [0,1], so mask * additive stays within [-eps, eps]
    res_image = image + mask * additive

    res_image = res_image.data.clamp_(min=0, max=1)
    return res_image
