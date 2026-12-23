"""Bounded, weight-independent vision geometry; never cache learned features."""
from collections import OrderedDict

import torch


class VisionGeometryCache:
    def __init__(self, max_entries=64, max_bytes=8 * 1024 * 1024):
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self.entries = OrderedDict()
        self.batch_entries = OrderedDict()
        self.nbytes = 0

    def clear(self):
        self.entries.clear()
        self.batch_entries.clear()
        self.nbytes = 0

    @torch.inference_mode(False)
    @torch.no_grad()
    def get(self, grid, merge, side, device):
        # Normal tensors are needed even when first populated in inference_mode:
        # subsequent training must be able to save indices for embedding backward.
        from .vision_qwen35_mot import (
            _vision_position_ids, _vision_interpolation_indices_and_weights,
        )
        device = torch.device(device)
        key = (tuple(grid), merge, side, device.type, device.index)
        if key in self.entries:
            self.entries.move_to_end(key)
            return self.entries[key]
        tensor = torch.tensor([grid], device=device, dtype=torch.long)
        positions = _vision_position_ids(tensor, merge)
        indices, weights = _vision_interpolation_indices_and_weights(tensor, side, merge)
        value = (positions, indices, weights)
        size = sum(x.numel() * x.element_size() for x in value)
        if size <= self.max_bytes and self.max_entries > 0:
            while self.entries and (
                len(self.entries) >= self.max_entries or self.nbytes + size > self.max_bytes
            ):
                _, old = self.entries.popitem(last=False)
                self.nbytes -= sum(x.numel() * x.element_size() for x in old)
            self.entries[key] = value
            self.nbytes += size
        return value

    @torch.inference_mode(False)
    @torch.no_grad()
    def prepare(self, grids, merge, side, device, expected_tokens):
        if torch.is_tensor(grids):
            grids = grids.detach().cpu().tolist()
        grids = tuple(tuple(int(v) for v in grid) for grid in grids)
        if not grids or any(len(g) != 3 or min(g) <= 0 or g[1] % merge or g[2] % merge for g in grids):
            raise ValueError('Vision grids must be positive THW triples divisible by spatial merge')
        if sum(t * h * w for t, h, w in grids) != expected_tokens:
            raise ValueError('Vision grids disagree with patch token count')
        device = torch.device(device)
        batch_key = (grids, merge, side, device.type, device.index)
        cached = self.batch_entries.get(batch_key)
        if cached is not None:
            self.batch_entries.move_to_end(batch_key)
            return cached
        parts = [self.get(grid, merge, side, device) for grid in grids]
        if len(parts) == 1:
            positions, indices, weights = parts[0]
        else:
            positions, indices, weights = (torch.cat(items, dim=0) for items in zip(*parts))
        lengths = [h * w for t, h, w in grids for _ in range(t)]
        cumulative = [0]
        for length in lengths:
            cumulative.append(cumulative[-1] + length)
        cu = torch.tensor(cumulative, dtype=torch.int32, device=device)
        value = (positions, indices, weights, cu, max(lengths))
        if self.max_entries > 0:
            while len(self.batch_entries) >= self.max_entries:
                self.batch_entries.popitem(last=False)
            self.batch_entries[batch_key] = value
        return value
