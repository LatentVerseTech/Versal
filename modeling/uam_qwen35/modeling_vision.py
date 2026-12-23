"""Original Qwen3.5 vision tower behind UAM's 32px HWC patch contract."""
import torch
from torch import nn
from .configuration_uam_qwen35 import UAMQwen35VisionConfig
from .loading import load_component
from .vision_qwen35_mot import Qwen3_5VisionModel
from .visual_context import infer_merged_grids


class UAMQwen35VisionModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.vision_model = Qwen3_5VisionModel(config)
        self._visual_context = None

    @classmethod
    def from_pretrained(cls, path, config=None, torch_dtype=None, **kwargs):
        model = cls(config or UAMQwen35VisionConfig.from_pretrained(path))
        if torch_dtype is not None:
            model.to(dtype=torch_dtype)
        def map_key(key):
            for prefix in ("model.visual.", "visual."):
                if key.startswith(prefix):
                    return "vision_model." + key[len(prefix):]
        model.pretrained_audit = load_component(model, path, map_key, set(model.state_dict()))
        return model

    def bind_visual_context(self, context):
        self._visual_context = context

    def _superpatches_to_official_patches(self, values):
        c = self.config
        p, m, t, channels = c.patch_size, c.spatial_merge_size, c.temporal_patch_size, c.in_channels
        side = p * m
        if values.ndim != 2 or values.shape[1] != side * side * channels:
            raise ValueError(f"Expected UAM HWC superpatch width {side * side * channels}")
        values = values.reshape(-1, side, side, channels).permute(0, 3, 1, 2)
        values = values.reshape(-1, channels, m, p, m, p).permute(0, 2, 4, 1, 3, 5)
        return values.unsqueeze(4).expand(-1, -1, -1, -1, t, -1, -1).reshape(-1, channels*t*p*p).contiguous()

    def forward(self, packed_pixel_values, packed_flattened_position_ids, cu_seqlens, max_seqlen):
        if packed_pixel_values.shape[0] == 0:
            return self.vision_model.patch_embed.proj.weight.new_empty((0, self.config.out_hidden_size))
        lengths = cu_seqlens[1:] - cu_seqlens[:-1]
        grids = None
        if self._visual_context is not None:
            grids = self._visual_context.consume_merged_grids(
                expected_tokens=packed_pixel_values.shape[0], expected_images=lengths.numel())
        if grids is None:
            grids = infer_merged_grids(packed_flattened_position_ids, lengths,
                                      self.config.max_num_patches_per_side)
        merge = self.config.spatial_merge_size
        grid = [[1, h*merge, w*merge] for h, w in grids]
        if not self.vision_model.use_geometry_cache:
            grid = torch.tensor(grid, device=packed_pixel_values.device)
        patches = self._superpatches_to_official_patches(packed_pixel_values)
        # One packed call for all observations, with separate image boundaries.
        return self.vision_model(patches, grid).pooler_output
