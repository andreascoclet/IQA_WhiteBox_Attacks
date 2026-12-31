import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

IMAGE_EXTS = ('.png', '.jpg', '.jpeg', '.bmp')

transform_to_tensor = transforms.Compose([
    transforms.ToTensor()
    ])


def list_images(path):
    return sorted([x for x in Path(path).rglob('*') if x.suffix.lower() in IMAGE_EXTS and not x.name.startswith('.')])


def read_image(image_path, device='cpu'):
    """Reads image as torch.Tensor of shape [1,3,H,W] in [0,1]."""
    im = Image.open(image_path).convert('RGB')
    return transform_to_tensor(im).unsqueeze(0).to(device)


def to_torch(x, device='cpu'):
    if isinstance(x, np.ndarray):
        x = torch.from_numpy(x)
        if len(x.shape) == 3:
            x = x.permute(2, 0, 1).unsqueeze(0)
        else:
            x = x.permute(0, 3, 1, 2)
        x = x.type(torch.FloatTensor).to(device)
    return x


def to_numpy(x):
    if torch.is_tensor(x):
        x = x.cpu().detach().permute(0, 2, 3, 1).numpy()
    return x if len(x.shape) == 4 else x[np.newaxis]


# Returns image compressed with JPEG with quality factor q (np.array if return_torch=False, torch.Tensor otherwise)
def compress(img, q, return_torch=False):
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), int(q)]
    np_batch = to_numpy(img)
    if len(np_batch.shape) == 3:
        np_batch = np_batch[np.newaxis]
    jpeg_batch = np.empty(np_batch.shape)
    for i in range(len(np_batch)):
        # OpenCV expects uint8 BGR images
        im_uint8 = np.clip(np.round(np_batch[i] * 255), 0, 255).astype(np.uint8)
        result, encimg = cv2.imencode('.jpg', cv2.cvtColor(im_uint8, cv2.COLOR_RGB2BGR), encode_param)
        jpeg_batch[i] = cv2.cvtColor(cv2.imdecode(encimg, 1), cv2.COLOR_BGR2RGB) / 255
    return torch.nan_to_num(to_torch(jpeg_batch), nan=0) if return_torch else np.nan_to_num(jpeg_batch, nan=0)


# Converts [1,3,H,W] float tensor to [H,W,3] uint8 array that can be visualized / saved
def image_to_numpy(x):
    return np.clip(x.permute(0, 2, 3, 1).squeeze(0).detach().cpu().numpy() * 255, 0, 255).astype(np.uint8)


def save_image(x, path):
    cv2.imwrite(str(path), cv2.cvtColor(image_to_numpy(x), cv2.COLOR_RGB2BGR))


def sync_time(device):
    """time.perf_counter() that waits for pending CUDA work first, for honest timings."""
    if torch.cuda.is_available() and str(device).startswith('cuda'):
        torch.cuda.synchronize(device)
    return time.perf_counter()
