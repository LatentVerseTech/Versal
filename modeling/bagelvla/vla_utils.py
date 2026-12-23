import os
import numpy as np
import torch
from torch import nn
from transformers.activations import ACT2FN

from .modeling_utils import get_1d_sincos_pos_embed_from_grid


def configure_action_expert(llm_config, model_args):
    """Restore dense action expert architecture flags from model args."""
    get_value = (
        model_args.get
        if isinstance(model_args, dict)
        else lambda key, default: getattr(model_args, key, default)
    )
    for key, default in (("action_adaln", True), ("action_hidden_size", 0)):
        setattr(llm_config, key, get_value(key, default))
    return llm_config


class ActionFlowSampler:
    def __init__(self, action_flow_sampling="beta"):
        self.action_flow_sampling = action_flow_sampling
        assert self.action_flow_sampling in ["randn", "beta", "uniform", "no_flowmatching"]
        if self.action_flow_sampling == "beta":
            self.flow_alpha = 1.5
            self.flow_beta = 1
            self.flow_sig_min = 0.001
            self.flow_t_max = 1 - self.flow_sig_min
            self.flow_beta_dist = torch.distributions.Beta(self.flow_alpha, self.flow_beta)

    def sample_fm_time(self, bsz=1, noise=True) -> torch.LongTensor:
        if self.action_flow_sampling == "no_flowmatching":
            return 0
        if noise:
            if self.action_flow_sampling == "uniform":
                eps = 1e-5
                t = (torch.rand(1) + torch.arange(bsz) / bsz) % (1 - eps)
            elif self.action_flow_sampling == "beta":
                z = self.flow_beta_dist.sample((bsz,))
                t = self.flow_t_max * z + self.flow_sig_min
            elif self.action_flow_sampling == "randn":
                t = torch.randn(bsz)
        else:
            if self.action_flow_sampling == "randn":
                t = float("-inf")
            elif self.action_flow_sampling in ["beta", "uniform"]:
                t = 0.0
        return t

    def process_timestep(self, timestep: torch.LongTensor, timestep_shift: float = 1.0) -> torch.LongTensor:
        if self.action_flow_sampling == "randn":
            timestep = torch.sigmoid(timestep)
            timestep = timestep_shift * timestep / (1 + (timestep_shift - 1) * timestep)
        return timestep


class Qwen2ActionMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, config.action_intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, config.action_intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.action_intermediate_size, self.hidden_size, bias=False)
        self.hidden_act = config.hidden_act
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, hidden_state):
        if (
            self.training
            and hidden_state.is_cuda
            and self.hidden_act == "silu"
            and os.environ.get("UAM_BAGEL_FUSED_SWIGLU", "0") == "1"
        ):
            from modeling.qwen2.modeling_qwen2 import _compiled_swiglu
            return self.down_proj(_compiled_swiglu(self.gate_proj(hidden_state), self.up_proj(hidden_state)))
        return self.down_proj(self.act_fn(self.gate_proj(hidden_state)) * self.up_proj(hidden_state))


class PositionEmbedding1D(nn.Module):
    def __init__(self, max_num_patch_per_side, hidden_size):
        super().__init__()
        self.max_num_patch_per_side = max_num_patch_per_side
        self.hidden_size = hidden_size
        self.register_buffer("pos_embed", torch.zeros(max_num_patch_per_side, hidden_size))
        self._init_weights()

    def _init_weights(self):
        pos_embed = get_1d_sincos_pos_embed(self.hidden_size, self.max_num_patch_per_side)
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float())

    def forward(self, position_ids):
        return self.pos_embed[position_ids]


def get_1d_sincos_pos_embed(embed_dim, grid_size, cls_token=False, extra_tokens=0):
    grid_h = np.arange(grid_size, dtype=np.float32)
    pos_embed = get_1d_sincos_pos_embed_from_grid(embed_dim, grid_h)
    if cls_token and extra_tokens > 0:
        pos_embed = np.concatenate([np.zeros([extra_tokens, embed_dim]), pos_embed], axis=0)
    return pos_embed
