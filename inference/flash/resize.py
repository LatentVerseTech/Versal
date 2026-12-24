"""PIL RGB BICUBIC on the GPU. Both separable passes round to uint8."""

import torch

from .exact import library


def _bicubic(x):
    x = abs(x)
    if x < 1.0:
        return (1.5 * x - 2.5) * x * x + 1.0
    if x < 2.0:
        return -0.5 * (((x - 5.0) * x + 8.0) * x - 4.0)
    return 0.0


def taps(source, target, device):
    # Same half-pixel centers, edge truncation, scale and integer coefficient
    # precision used by ImagingResample's 8-bit BICUBIC filter.
    scale = source / target
    radius = 2.0 * max(scale, 1.0)
    inv = 1.0 / max(scale, 1.0)
    table = []
    for i in range(target):
        middle = (i + 0.5) * scale
        first = max(0, int(middle - radius + 0.5))
        last = min(source, int(middle + radius + 0.5))
        vals = [_bicubic((j - middle + 0.5) * inv) for j in range(first, last)]
        total = 0.0
        for v in vals:
            total += v
        row = []
        for j, v in enumerate(vals):
            c = v / total * (1 << 22)
            row.append((first + j, int(c + (0.5 if c >= 0 else -0.5))))
        table.append(row)
    width = max(map(len, table))
    if width <= 10:
        width = 10
    table = [row + [(0, 0)] * (width - len(row)) for row in table]
    return torch.tensor(table, device=device, dtype=torch.int32).transpose(0, 1).contiguous()


class Bicubic:
    def __init__(self, source, target, device):
        self.x = taps(source[0], target[0], device)
        self.y = taps(source[1], target[1], device)
        self.width, self.height = target

    def __call__(self, images):
        n, h, w, c = images.shape
        assert c == 3 and images.dtype == torch.uint8 and images.is_contiguous()
        mid = images.new_empty((n, h, self.width, 3))
        out = images.new_empty((n, self.height, self.width, 3))
        library().resize_rgb(
            images.data_ptr(),
            self.x.data_ptr(),
            self.y.data_ptr(),
            mid.data_ptr(),
            out.data_ptr(),
            n,
            h,
            w,
            self.height,
            self.width,
            self.x.size(0),
            self.y.size(0),
            torch.cuda.current_stream().cuda_stream,
        )
        return out
