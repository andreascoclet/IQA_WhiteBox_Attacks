"""
Common interface for the attacked NR-IQA metrics.

Every metric returned by ``load_metric`` is a ``torch.nn.Module`` whose forward
takes a batch of images (torch.Tensor of shape [B,3,H,W], values in [0,1]) and
returns a tensor of shape [B] with the predicted quality. Gradients flow back to
the input, and a higher value means better predicted quality for both metrics.
"""
import os
import warnings

import torch

# Harmless one-time notice from torch's autograd worker thread (it then creates the CUDA context itself)
warnings.filterwarnings('ignore', message='Attempting to run cuBLAS, but there was no current CUDA context')

# Approximate value ranges of the metrics (used to normalize losses)
PAQ2PIQ_METRIC_RANGE = 150
TOPIQ_METRIC_RANGE = 1

METRIC_RANGES = {
    'paq2piq': PAQ2PIQ_METRIC_RANGE,
    'topiq': TOPIQ_METRIC_RANGE,
}

METRIC_NAMES = {
    'paq2piq': 'PAQ-2-PIQ',
    'topiq': 'TOPIQ',
}

curdir = os.path.abspath(os.path.join(__file__, os.pardir))
DEFAULT_PAQ2PIQ_WEIGHTS = os.path.join(curdir, '..', 'models', 'weights', 'RoIPoolModel.pth')


class TopIQMetric(torch.nn.Module):
    """
    TOPIQ (no-reference, ``topiq_nr``) from pyiqa, wrapped to return a [B] tensor
    with gradients (pyiqa's ``as_loss=True`` mode reduces the batch to its mean).
    """
    def __init__(self, device='cpu'):
        super().__init__()
        import pyiqa
        from huggingface_hub.utils import logging as hf_logging
        # pyiqa downloads the TOPIQ weights from the HF Hub anonymously; hide the "unauthenticated" notice
        hf_logging.set_verbosity_error()
        self.iqa_model = pyiqa.create_metric('topiq_nr', as_loss=False, device=device)
        self.net = self.iqa_model.net
        self.net.eval()
        self.lower_better = False
        self.full_reference = False

    def forward(self, image):
        # CFANet normalizes its input internally, so the [0,1] image is passed as is
        return self.net(image).view(-1)


def load_metric(name, device='cpu', paq2piq_weights=DEFAULT_PAQ2PIQ_WEIGHTS):
    """
    Load metric by name.
    Args:
    name: ('paq2piq' or 'topiq') metric to load.
    device: (str or torch.device()) Device to use in computations.
    paq2piq_weights: (str) path to RoIPoolModel.pth (only used for PAQ-2-PIQ).
    Returns:
        (torch.nn.Module, float): metric model in eval mode and its metric range.
    """
    if str(device).startswith('cuda'):
        torch.cuda.set_device(device)
    if name == 'paq2piq':
        from metrics.paq2piq_standalone import MetricModel
        model = MetricModel(device, model_path=paq2piq_weights).to(device)
    elif name == 'topiq':
        model = TopIQMetric(device=device).to(device)
    else:
        raise ValueError(f'Unknown metric "{name}". Only {list(METRIC_RANGES.keys())} are supported.')
    model.eval()
    # Weights are never trained here: freeze them so only the input gets gradients.
    # (MetricModel keeps its network inside a plain-object InferenceModel, so it is reached explicitly.)
    net = model.model.model if name == 'paq2piq' else model
    for p in net.parameters():
        p.requires_grad_(False)
    return model, METRIC_RANGES[name]
