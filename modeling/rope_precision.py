"""Keep analytic RoPE frequencies FP32 across model dtype/device conversions.

FSDP bypasses ``Module._apply`` for buffers: its buffer policy must also be
FP32. This mixin protects ordinary .to(), .half(), .bfloat16() and to_empty().
No persistent state-dict keys or learned parameter dtypes are changed.
"""

import torch


class FP32RotaryMixin:
    def _rebuild_rope_frequency(self, name, device):
        kwargs = dict(getattr(self, "rope_kwargs", {}))
        if name == "inv_freq" and "dynamic" in self.rope_type:
            kwargs["seq_len"] = self.max_seq_len_cached
        return self.rope_init_fn(self.config, device, **kwargs)[0]

    def _apply(self, fn, recurse=True):
        # Save the values BEFORE super applies a potentially lossy conversion.
        # original_inv_freq is an ordinary tensor in HF, not a registered buffer.
        originals = {
            name: getattr(self, name)
            for name in ("inv_freq", "original_inv_freq")
            if hasattr(self, name)
        }
        super()._apply(fn, recurse=recurse)
        device = self.inv_freq.device
        for name, value in originals.items():
            if value.is_meta and device.type != "meta":
                value = self._rebuild_rope_frequency(name, device)
            setattr(self, name, value.to(device=device, dtype=torch.float32))
        return self
