"""Instance-local, differentiable inference kernels for the robot fullgraph path.

These preserve the checkpoint's RMSNorm/AdaLN math and full RTC input gradient.
They never switch the model to training mode or patch training implementations.
Set UAM_ROBOT_FUSED_KERNELS=0 before starting a server to use the eager kernels.
"""
import os
import types
import torch
from torch.nn import functional as F


@torch.compile(fullgraph=True, dynamic=True)
def qwen2_norm(x, weight, eps):
    values = x.float()
    values = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + eps)
    return weight * values.to(x.dtype)


def _rms(self, x):
    if self.training or not x.is_cuda or not self._robot_fused_enabled:
        return self._robot_original_forward(x)
    from modeling.uam_qwen35.training_kernels import compiled_rms_norm
    return compiled_rms_norm(x, self.weight, self.eps)


def _gated(self, x, gate):
    if self.training or not x.is_cuda or not self._robot_fused_enabled:
        return self._robot_original_forward(x, gate)
    from modeling.uam_qwen35.training_kernels import compiled_gated_norm
    return compiled_gated_norm(x, gate, self.weight, self.variance_epsilon)


def _rms2(self, x):
    if self.training or not x.is_cuda or not self._robot_fused_enabled:
        return self._robot_original_forward(x)
    return qwen2_norm(x, self.weight, self.variance_epsilon)


def _modulation(self, time):
    from modeling.action_expert import ActionTimeProjection, CompactActionModulation
    if (not self.training and self._robot_fused_enabled
            and isinstance(time, ActionTimeProjection) and time.embedding.is_cuda
            and os.environ.get("UAM_ACTION_SHARED_MODULATION", "1") == "1"):
        # Project the one unique time row once; fuse its gather with AdaLN/gate.
        # Both CFG branches keep their independent activations and cache state.
        projections = getattr(time.embedding, "_uam_projections", None)
        value = projections.get(self) if projections is not None else None
        if value is None:
            value = F.linear(time.embedding, self.weight, self.bias)
        return CompactActionModulation(value, time.inverse, time.rowmap)
    return self._robot_original_modulation(time)


def configure(model, enabled):
    from modeling.action_expert import ActionAdaLN
    from modeling.qwen2.modeling_qwen2 import Qwen2RMSNorm
    from modeling.uam_qwen35.packed_gated_attention_mot import Qwen3_5RMSNorm
    from modeling.uam_qwen35.packed_gated_deltanet_mot import Qwen3_5RMSNormGated
    enabled = bool(enabled and os.environ.get("UAM_ROBOT_FUSED_KERNELS", "1") == "1")
    for module in model.modules():
        forward = None
        if isinstance(module, Qwen3_5RMSNorm):
            forward = _rms
        elif isinstance(module, Qwen3_5RMSNormGated):
            forward = _gated
        elif isinstance(module, Qwen2RMSNorm):
            forward = _rms2
        if forward is not None:
            if not hasattr(module, "_robot_original_forward"):
                module._robot_original_forward = module.forward
                module.forward = types.MethodType(forward, module)
            module._robot_fused_enabled = enabled
        if isinstance(module, ActionAdaLN):
            if not hasattr(module, "_robot_original_modulation"):
                module._robot_original_modulation = module.modulation
                module.modulation = types.MethodType(_modulation, module)
            module._robot_fused_enabled = enabled
    return enabled
