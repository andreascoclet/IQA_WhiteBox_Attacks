import torch


# FGSM attack: one step of size eps in the direction of the gradient sign
def attack(image, model=None, metric_range=100, device='cpu',
           eps=10 / 255):
    """
    Attack function.
    Args:
    image: (torch.Tensor of shape [1,3,H,W]) clear image to be attacked.
    model: (PyTorch model): Metric model to be attacked. Should be an object of a class that inherits torch.nn.module and has a forward method that supports backpropagation.
    metric_range: (float) approximate range of metric values (used to normalize the loss).
    device (str or torch.device()): Device to use in computaions.
    eps: (float) maximum allowed pixel-wise difference between clear and attacked images (in 0-1 scale).
    Returns:
        torch.Tensor of shape [1,3,H,W]: adversarial image with same shape as image argument.
    """
    image = image.clone().to(device)
    perturbed_image = image.clone().requires_grad_(True)

    # Maximizing the metric is the same as minimizing this loss
    loss = 1 - model(perturbed_image).mean() / metric_range
    loss.backward()

    signed_data_grad = torch.sign(perturbed_image.grad)
    res_image = image - eps * signed_data_grad

    res_image = res_image.data.clamp_(min=0, max=1)
    return res_image
