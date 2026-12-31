import torch


# Iterative attack (I-FGSM): several small signed-gradient steps, additive kept in [-eps, eps]
def attack(image, model=None, metric_range=100, device='cpu',
           eps=10 / 255,
           iters=10,
           alpha=1 / 255):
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
    Returns:
        torch.Tensor of shape [1,3,H,W]: adversarial image with same shape as image argument.
    """
    image = image.clone().to(device)
    additive = torch.zeros_like(image).requires_grad_(True)

    for i in range(iters):
        tmp = torch.clamp(image + additive, 0, 1)
        loss = 1 - model(tmp).mean() / metric_range
        loss.backward()

        # Step against the loss gradient, then project back to the eps-ball
        additive.data = additive.data - alpha * torch.sign(additive.grad)
        additive.data.clamp_(-eps, eps)
        additive.grad.zero_()

    res_image = image + additive

    res_image = res_image.data.clamp_(min=0, max=1)
    return res_image
