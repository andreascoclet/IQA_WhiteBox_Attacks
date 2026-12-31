import cv2
import numpy as np
from scipy import ndimage


def rgb2ycbcr(im_rgb):
    im_rgb = im_rgb.astype(np.float32)
    im_ycrcb = cv2.cvtColor(im_rgb, cv2.COLOR_RGB2YCR_CB)
    im_ycbcr = im_ycrcb[:, :, (0, 2, 1)].astype(np.float32)
    im_ycbcr[:, :, 0] = (im_ycbcr[:, :, 0] * (235 - 16) + 16) / 255.0
    im_ycbcr[:, :, 1:] = (im_ycbcr[:, :, 1:] * (240 - 16) + 16) / 255.0
    return im_ycbcr


def sobel_mask(im):
    """Sobel edge magnitude of the luma (Y) channel, normalized to [0,1]. im: torch.Tensor [1,3,H,W]."""
    im = im.cpu().detach().permute(0, 2, 3, 1).numpy()[0]
    im = rgb2ycbcr(im)
    im_sob_h = ndimage.sobel(im[:, :, 0], axis=0)
    im_sob_w = ndimage.sobel(im[:, :, 0], axis=1)
    sob_magnitude = np.sqrt(im_sob_h ** 2 + im_sob_w ** 2)

    maxval = sob_magnitude.max()
    if maxval == 0:
        sob_magnitude = sob_magnitude + 1
        maxval = 1
    return sob_magnitude / maxval


def dilate_mask(mask):
    DF = np.array([[0, 1, 1, 1, 0],
                   [1, 1, 1, 1, 1],
                   [1, 1, 1, 1, 1],
                   [1, 1, 1, 1, 1],
                   [0, 1, 1, 1, 0]]).astype('uint8')

    out_im = cv2.dilate(mask, DF)
    return out_im


def make_mask(im):
    """Dilated Sobel mask, np.ndarray [H,W] with values in [0,1]."""
    return dilate_mask(sobel_mask(im))
