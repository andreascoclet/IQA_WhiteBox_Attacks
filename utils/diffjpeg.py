"""
Differentiable JPEG (after Shin & Song, "JPEG-resistant adversarial images", 2017, and the DiffJPEG module
shown in the seminar). It follows the libjpeg / OpenCV encoder used in evaluation:
RGB -> YCbCr (JFIF), 4:2:0 chroma subsampling, 8x8 DCT, quantization with the standard tables scaled by
the libjpeg quality formula, then the inverse steps. Only the rounding in quantization is not
differentiable; it is replaced by round(x) + (x - round(x))^3 ('cubic', as in DiffJPEG) or by a
straight-through estimator ('ste').

Input and output: torch.Tensor [B,3,H,W] in [0,1], any H and W (padded to a multiple of 16 internally).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Standard JPEG quantization tables (ITU-T T.81, Annex K), row-major
_Y_TABLE = np.array([
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77],
    [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103, 99]], dtype=np.float32)
_C_TABLE = np.full((8, 8), 99, dtype=np.float32)
_C_TABLE[:4, :4] = np.array([[17, 18, 24, 47], [18, 21, 26, 66], [24, 26, 56, 99], [47, 66, 99, 99]])


def quality_tables(quality):
    """Luma and chroma tables for a quality factor in [1,100], as libjpeg's jpeg_set_quality computes them."""
    quality = int(np.clip(quality, 1, 100))
    scale = 5000 / quality if quality < 50 else 200 - 2 * quality
    y = np.clip(np.floor((_Y_TABLE * scale + 50) / 100), 1, 255)
    c = np.clip(np.floor((_C_TABLE * scale + 50) / 100), 1, 255)
    return torch.from_numpy(y), torch.from_numpy(c)


def _dct_matrix():
    # Orthonormal 8-point DCT-II; D @ X @ D.T is exactly the JPEG forward DCT of an 8x8 block
    k = np.arange(8)
    d = np.cos((2 * k[None, :] + 1) * k[:, None] * np.pi / 16) * np.sqrt(2 / 8)
    d[0] /= np.sqrt(2)
    return torch.from_numpy(d.astype(np.float32))


def diff_round(x, rounding='cubic'):
    if rounding == 'cubic':
        return torch.round(x) + (x - torch.round(x)) ** 3
    if rounding == 'ste':
        return x + (torch.round(x) - x).detach()
    raise ValueError('rounding should be "cubic" or "ste"')


def _to_blocks(x):
    # [B,H,W] -> [B,H/8,W/8,8,8]
    b, h, w = x.shape
    return x.view(b, h // 8, 8, w // 8, 8).permute(0, 1, 3, 2, 4)


def _from_blocks(x):
    b, nh, nw = x.shape[:3]
    return x.permute(0, 1, 3, 2, 4).reshape(b, nh * 8, nw * 8)


class DiffJPEG(nn.Module):
    def __init__(self, height=None, width=None, differentiable=True, quality=80, rounding='cubic'):
        """height / width are accepted for compatibility with the seminar's DiffJPEG; any size works."""
        super().__init__()
        self.quality = quality
        self.rounding = rounding if differentiable else 'exact'
        y_table, c_table = quality_tables(quality)
        self.register_buffer('y_table', y_table)
        self.register_buffer('c_table', c_table)
        self.register_buffer('dct', _dct_matrix())

    def _round(self, x):
        return torch.round(x) if self.rounding == 'exact' else diff_round(x, self.rounding)

    def _code_channel(self, ch, table):
        blocks = _to_blocks(ch - 128)
        coeffs = self.dct @ blocks @ self.dct.T
        coeffs = self._round(coeffs / table) * table
        return _from_blocks(self.dct.T @ coeffs @ self.dct) + 128

    def forward(self, image):
        b, _, h, w = image.shape
        # libjpeg pads the last MCU by repeating edge pixels
        ph, pw = (-h) % 16, (-w) % 16
        x = F.pad(image * 255, (0, pw, 0, ph), mode='replicate') if ph or pw else image * 255

        r, g, bl = x[:, 0], x[:, 1], x[:, 2]
        y = 0.299 * r + 0.587 * g + 0.114 * bl
        cb = -0.168736 * r - 0.331264 * g + 0.5 * bl + 128
        cr = 0.5 * r - 0.418688 * g - 0.081312 * bl + 128

        # 4:2:0 subsampling (OpenCV's default): average 2x2, code at half size, upsample back
        cb = F.avg_pool2d(cb.unsqueeze(1), 2).squeeze(1)
        cr = F.avg_pool2d(cr.unsqueeze(1), 2).squeeze(1)

        y = self._code_channel(y, self.y_table)
        cb = self._code_channel(cb, self.c_table)
        cr = self._code_channel(cr, self.c_table)
        cb = F.interpolate(cb.unsqueeze(1), scale_factor=2, mode='bilinear', align_corners=False).squeeze(1)
        cr = F.interpolate(cr.unsqueeze(1), scale_factor=2, mode='bilinear', align_corners=False).squeeze(1)

        r = y + 1.402 * (cr - 128)
        g = y - 0.344136 * (cb - 128) - 0.714136 * (cr - 128)
        bl = y + 1.772 * (cb - 128)
        out = torch.stack([r, g, bl], dim=1)[:, :, :h, :w]
        return torch.clamp(out, 0, 255) / 255


class JpegAwareMetric(nn.Module):
    """
    Wraps a metric so that attacks optimize it through compression:
    forward(x) = mean over q in qualities of M(DiffJPEG_q(x)), with q=None meaning no compression.
    All compressed versions go through the metric in one batch. Returns [B], like the wrapped metric.
    """
    def __init__(self, model, qualities=(None, 10, 30, 50, 70, 90), rounding='cubic'):
        super().__init__()
        self.model = model
        self.qualities = list(qualities)
        self.jpegs = nn.ModuleList([DiffJPEG(quality=q, rounding=rounding) for q in self.qualities
                                    if q is not None])

    def forward(self, image):
        views, jpegs = [], iter(self.jpegs)
        for q in self.qualities:
            views.append(image if q is None else next(jpegs)(image))
        scores = self.model(torch.cat(views, dim=0))
        return scores.view(len(views), -1).mean(dim=0)


def parse_qualities(text):
    """'0,10,30,50,70,90' -> [None, 10, 30, 50, 70, 90]; 0 or 'none' means the uncompressed image."""
    out = []
    for item in text.split(','):
        item = item.strip().lower()
        out.append(None if item in ('0', 'none', '') else int(item))
    return out
