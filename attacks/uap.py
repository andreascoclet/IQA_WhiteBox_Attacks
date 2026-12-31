import os
import random

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
from torch.utils.data import Dataset
from torchvision import transforms
from tqdm import tqdm

from utils.common import list_images

# Patch values are kept in [-UAP_TRAIN_EPS, UAP_TRAIN_EPS] during training.
# At attack time they are rescaled to [-eps, eps] with multiplier eps / UAP_TRAIN_EPS.
UAP_TRAIN_EPS = 0.1
UAP_SIZE = 256


# Utils for training
def center_crop(image):
    center = image.shape[0] / 2, image.shape[1] / 2
    if center[1] < 128 or center[0] < 128:
        return cv2.resize(image, (UAP_SIZE, UAP_SIZE))
    x = center[1] - 128
    y = center[0] - 128

    return image[int(y):int(y + 256), int(x):int(x + 256)]


class MyCustomDataset(Dataset):
    def __init__(self,
                 path_gt,
                 max_images=None
                 ):

        self._items = []
        for img_path in list_images(path_gt):
            self._items.append(str(img_path))
        random.shuffle(self._items)
        if max_images is not None:
            self._items = self._items[:max_images]

    def __len__(self):
        return len(self._items)

    def __getitem__(self, index):
        gt_path = self._items[index]
        image = Image.open(gt_path).convert('RGB')
        image = np.array(image).astype(np.float32)

        image = center_crop(image)

        image = image / 255.
        image = transforms.ToTensor()(image)
        return image


# UAP training function
def train(metric_model, path_train, batch_size=8, metric_range=100, device='cpu',
          n_epoch=5, lr=0.001, num_workers=4, max_images=None):
    """
    UAP adversarial patch training function.
    Args:
    model: (PyTorch model) Metric model to be attacked. Should be an object of a class that inherits torch.nn.module and has a forward method that supports backpropagation.
    path_train: (str) Path to train dataset (Directory with images).
    batch_size: (int) Batch size to train UAP with.
    device: (str or torch.device()) Device to use in computations.
    metric_range: (float) Approximate metric value's range.
    n_epoch: (int) Number of passes over the train set.
    lr: (float) Adam learning rate.
    num_workers: (int) DataLoader workers.
    max_images: (int or None) Use only the first max_images (shuffled) images, for quick runs.
    Returns:
        np.ndarray of shape [H,W,3]: UAP patch with values in [-UAP_TRAIN_EPS, UAP_TRAIN_EPS]
    """
    ds_train = MyCustomDataset(path_gt=path_train, max_images=max_images)
    dl_train = DataLoader(ds_train, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    eps = UAP_TRAIN_EPS
    # You can also try random noise
    universal_noise = torch.zeros((1, 3, UAP_SIZE, UAP_SIZE)).to(device)
    universal_noise += 0.0001
    universal_noise.requires_grad_(True)
    optimizer = torch.optim.Adam([universal_noise], lr=lr)
    for epoch in range(n_epoch):
        total_loss = 0
        for batch in tqdm(dl_train, desc=f'epoch {epoch}'):
            batch = batch.to(device)
            attacked = torch.clamp(batch + universal_noise, 0, 1)
            loss = 1 - metric_model(attacked).mean() / metric_range

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            universal_noise.data.clamp_(-eps, eps)

            total_loss += loss.item() * len(batch)
        total_loss /= len(ds_train)
        print(f'[{epoch} epoch] Mean loss: {total_loss:.5f}')
    return universal_noise.squeeze(0).data.cpu().numpy().transpose(1, 2, 0)


def save_uap_patch(uap_patch, save_path):
    """Saves patch as .npy (exact) and as .png ((patch + 0.5) * 255, for viewing / original format)."""
    base, _ = os.path.splitext(save_path)
    np.save(base + '.npy', uap_patch.astype(np.float32))
    png = np.clip((uap_patch + 0.5) * 255, 0, 255).astype(np.uint8)
    cv2.imwrite(base + '.png', cv2.cvtColor(png, cv2.COLOR_RGB2BGR))
    return base + '.npy', base + '.png'


# Function to read pretrained patch
def read_uap_patch(trained_data_path='./models/uap/uap_paq2piq.npy'):
    """
    Function to read pretrained patch.
    Args:
    trained_data_path: (str) path to your pretrained UAP (.npy, or .png saved as (patch + 0.5) * 255).
    Returns:
        np.ndarray of shape [H,W,3]: additive that will be passed to attack() during testing.
    """
    if trained_data_path.endswith('.npy'):
        return np.load(trained_data_path).astype('float32')
    uap = cv2.imread(trained_data_path)
    uap = cv2.cvtColor(uap, cv2.COLOR_BGR2RGB)
    uap = uap.astype('float32') / 255.
    uap -= 0.5
    return uap


# UAP attack function. Applies pretrained adversarial additive to image
def attack(image, uap_patch, device='cpu',
           eps=10 / 255,
           fit_mode='tile'):
    """
    Attack function.
    Args:
    image: (torch.Tensor of shape [1,3,H,W]) clear image to be attacked.
    uap_patch: adversarial additive read with read_uap_patch(). Should be same for all images.
    device (str or torch.device()): Device to use in computaions.
    eps: (float) maximum allowed pixel-wise difference between clear and attacked images (in 0-1 scale).
    fit_mode: ('tile' or 'resize') how the 256x256 patch is fitted to the image resolution.
    Returns:
        torch.Tensor of shape [1,3,H,W]: adversarial image with same shape as image argument.
    """
    image = image.to(device)

    h, w = image.shape[2], image.shape[3]
    uap = torch.from_numpy(uap_patch).permute(2, 0, 1).unsqueeze(0).to(device)
    uap_h, uap_w = uap.shape[2], uap.shape[3]

    # Resize UAP patch or tile it to match image resolution
    if fit_mode == 'resize':
        uap_resized = F.interpolate(uap, size=(h, w), mode='bilinear', align_corners=False)
    elif fit_mode == 'tile':
        reps_h, reps_w = -(-h // uap_h), -(-w // uap_w)
        uap_resized = uap.repeat(1, 1, reps_h, reps_w)[:, :, :h, :w]
    else:
        raise ValueError('fit_mode should be "tile" or "resize"')

    # UAP pixels after training are in [-UAP_TRAIN_EPS, UAP_TRAIN_EPS], so this multiplier limits them to [-eps, eps]
    uap_multiplier = eps / UAP_TRAIN_EPS
    attacked_image = image + uap_resized * uap_multiplier
    return torch.clamp(attacked_image, 0, 1)
