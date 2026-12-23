# Copyright 2026
# SPDX-License-Identifier: Apache-2.0

"""Route-aware depthwise causal convolution for packed Qwen3.5 MoT."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - exercised only in environments without Triton
    triton = None
    tl = None


@dataclass(frozen=True)
class RoutedConvBackendStatus:
    requested: str
    resolved: str
    triton_available: bool


_LAST_BACKEND_STATUS = RoutedConvBackendStatus(
    requested="torch",
    resolved="torch",
    triton_available=triton is not None,
)


def get_routed_conv_backend_status() -> RoutedConvBackendStatus:
    return _LAST_BACKEND_STATUS


if triton is not None:

    @triton.jit
    def _routed_conv_forward_kernel(
        x_ptr,
        route_ptr,
        weight_ptr,
        state_ptr,
        length_ptr,
        output_ptr,
        sequence_length,
        channels: tl.constexpr,
        kernel_size: tl.constexpr,
        block_channels: tl.constexpr,
    ):
        packed_index = tl.program_id(0)
        channel_block = tl.program_id(1)
        batch_index = packed_index // sequence_length
        time_index = packed_index - batch_index * sequence_length
        channel = channel_block * block_channels + tl.arange(0, block_channels)
        channel_mask = channel < channels
        length = tl.load(length_ptr + batch_index)
        active = time_index < length
        route = tl.load(route_ptr + packed_index, mask=active, other=0).to(tl.int64)
        raw = tl.zeros((block_channels,), dtype=tl.float32)
        for kernel_index in range(kernel_size):
            source_time = time_index - (kernel_size - 1 - kernel_index)
            from_sequence = source_time >= 0
            sequence_value = tl.load(
                x_ptr
                + (batch_index * sequence_length + source_time) * channels
                + channel,
                mask=channel_mask & active & from_sequence,
                other=0.0,
            )
            state_value = tl.load(
                state_ptr
                + (batch_index * channels + channel) * kernel_size
                + kernel_size
                + source_time,
                mask=channel_mask & active & ~from_sequence,
                other=0.0,
            )
            source = tl.where(from_sequence, sequence_value, state_value)
            weight = tl.load(
                weight_ptr
                + (route * channels + channel) * kernel_size
                + kernel_index,
                mask=channel_mask & active,
                other=0.0,
            )
            raw += source.to(tl.float32) * weight.to(tl.float32)
        sigmoid = 1.0 / (1.0 + tl.exp(-raw))
        tl.store(
            output_ptr + packed_index * channels + channel,
            raw * sigmoid,
            mask=channel_mask & active,
        )

    @triton.jit
    def _routed_conv_backward_x_kernel(
        x_ptr,
        route_ptr,
        weight_ptr,
        state_ptr,
        length_ptr,
        grad_output_ptr,
        grad_x_ptr,
        sequence_length,
        channels: tl.constexpr,
        kernel_size: tl.constexpr,
        block_channels: tl.constexpr,
    ):
        packed_index = tl.program_id(0)
        channel_block = tl.program_id(1)
        batch_index = packed_index // sequence_length
        input_time = packed_index - batch_index * sequence_length
        channel = channel_block * block_channels + tl.arange(0, block_channels)
        channel_mask = channel < channels
        length = tl.load(length_ptr + batch_index)
        input_active = input_time < length
        grad_x = tl.zeros((block_channels,), dtype=tl.float32)
        for delay in range(kernel_size):
            output_time = input_time + delay
            output_active = input_active & (output_time < length)
            route = tl.load(
                route_ptr + batch_index * sequence_length + output_time,
                mask=output_active,
                other=0,
            ).to(tl.int64)
            raw = tl.zeros((block_channels,), dtype=tl.float32)
            for kernel_index in range(kernel_size):
                source_time = output_time - (kernel_size - 1 - kernel_index)
                from_sequence = source_time >= 0
                sequence_value = tl.load(
                    x_ptr
                    + (batch_index * sequence_length + source_time) * channels
                    + channel,
                    mask=channel_mask & output_active & from_sequence,
                    other=0.0,
                )
                state_value = tl.load(
                    state_ptr
                    + (batch_index * channels + channel) * kernel_size
                    + kernel_size
                    + source_time,
                    mask=channel_mask & output_active & ~from_sequence,
                    other=0.0,
                )
                source = tl.where(from_sequence, sequence_value, state_value)
                weight = tl.load(
                    weight_ptr
                    + (route * channels + channel) * kernel_size
                    + kernel_index,
                    mask=channel_mask & output_active,
                    other=0.0,
                )
                raw += source.to(tl.float32) * weight.to(tl.float32)
            sigmoid = 1.0 / (1.0 + tl.exp(-raw))
            silu_derivative = sigmoid * (1.0 + raw * (1.0 - sigmoid))
            grad_output = tl.load(
                grad_output_ptr
                + (batch_index * sequence_length + output_time) * channels
                + channel,
                mask=channel_mask & output_active,
                other=0.0,
            )
            kernel_index = kernel_size - 1 - delay
            selected_weight = tl.load(
                weight_ptr
                + (route * channels + channel) * kernel_size
                + kernel_index,
                mask=channel_mask & output_active,
                other=0.0,
            )
            grad_x += (
                grad_output.to(tl.float32)
                * silu_derivative
                * selected_weight.to(tl.float32)
            )
        tl.store(
            grad_x_ptr + packed_index * channels + channel,
            grad_x,
            mask=channel_mask,
        )

    @triton.jit
    def _routed_conv_backward_state_kernel(
        x_ptr,
        route_ptr,
        weight_ptr,
        state_ptr,
        length_ptr,
        grad_output_ptr,
        grad_state_ptr,
        sequence_length,
        channels: tl.constexpr,
        kernel_size: tl.constexpr,
        block_channels: tl.constexpr,
    ):
        state_row = tl.program_id(0)
        channel_block = tl.program_id(1)
        batch_index = state_row // kernel_size
        state_index = state_row - batch_index * kernel_size
        channel = channel_block * block_channels + tl.arange(0, block_channels)
        channel_mask = channel < channels
        length = tl.load(length_ptr + batch_index)
        grad_state = tl.zeros((block_channels,), dtype=tl.float32)
        for output_time in range(kernel_size):
            output_active = (output_time < length) & (output_time < state_index)
            route = tl.load(
                route_ptr + batch_index * sequence_length + output_time,
                mask=output_active,
                other=0,
            ).to(tl.int64)
            raw = tl.zeros((block_channels,), dtype=tl.float32)
            for kernel_index in range(kernel_size):
                source_time = output_time - (kernel_size - 1 - kernel_index)
                from_sequence = source_time >= 0
                sequence_value = tl.load(
                    x_ptr
                    + (batch_index * sequence_length + source_time) * channels
                    + channel,
                    mask=channel_mask & output_active & from_sequence,
                    other=0.0,
                )
                state_value = tl.load(
                    state_ptr
                    + (batch_index * channels + channel) * kernel_size
                    + kernel_size
                    + source_time,
                    mask=channel_mask & output_active & ~from_sequence,
                    other=0.0,
                )
                source = tl.where(from_sequence, sequence_value, state_value)
                weight = tl.load(
                    weight_ptr
                    + (route * channels + channel) * kernel_size
                    + kernel_index,
                    mask=channel_mask & output_active,
                    other=0.0,
                )
                raw += source.to(tl.float32) * weight.to(tl.float32)
            sigmoid = 1.0 / (1.0 + tl.exp(-raw))
            silu_derivative = sigmoid * (1.0 + raw * (1.0 - sigmoid))
            grad_output = tl.load(
                grad_output_ptr
                + (batch_index * sequence_length + output_time) * channels
                + channel,
                mask=channel_mask & output_active,
                other=0.0,
            )
            kernel_index = state_index - output_time - 1
            selected_weight = tl.load(
                weight_ptr
                + (route * channels + channel) * kernel_size
                + kernel_index,
                mask=channel_mask & output_active,
                other=0.0,
            )
            grad_state += (
                grad_output.to(tl.float32)
                * silu_derivative
                * selected_weight.to(tl.float32)
            )
        tl.store(
            grad_state_ptr
            + (batch_index * channels + channel) * kernel_size
            + state_index,
            grad_state,
            mask=channel_mask,
        )

    @triton.jit
    def _routed_conv_backward_weight_kernel(
        x_ptr,
        route_ptr,
        weight_ptr,
        state_ptr,
        length_ptr,
        grad_output_ptr,
        grad_weight_ptr,
        batch_size,
        sequence_length,
        channels: tl.constexpr,
        kernel_size: tl.constexpr,
        block_tokens: tl.constexpr,
        block_channels: tl.constexpr,
    ):
        expert_index = tl.program_id(0)
        kernel_target = tl.program_id(1)
        channel_block = tl.program_id(2)
        token_offset = tl.arange(0, block_tokens)
        channel = channel_block * block_channels + tl.arange(0, block_channels)
        channel_mask = channel < channels
        grad_weight = tl.zeros((block_channels,), dtype=tl.float32)
        total_tokens = batch_size * sequence_length
        for start in tl.range(0, total_tokens, block_tokens):
            flat = start + token_offset
            token_mask = flat < total_tokens
            batch_index = flat // sequence_length
            output_time = flat - batch_index * sequence_length
            length = tl.load(length_ptr + batch_index, mask=token_mask, other=0)
            route = tl.load(route_ptr + flat, mask=token_mask, other=-1).to(tl.int64)
            active = token_mask & (output_time < length) & (route == expert_index)
            raw = tl.zeros((block_tokens, block_channels), dtype=tl.float32)
            for kernel_index in range(kernel_size):
                source_time = output_time - (kernel_size - 1 - kernel_index)
                from_sequence = source_time >= 0
                sequence_value = tl.load(
                    x_ptr
                    + (
                        batch_index[:, None] * sequence_length
                        + source_time[:, None]
                    )
                    * channels
                    + channel[None, :],
                    mask=active[:, None] & channel_mask[None, :] & from_sequence[:, None],
                    other=0.0,
                )
                state_value = tl.load(
                    state_ptr
                    + (batch_index[:, None] * channels + channel[None, :])
                    * kernel_size
                    + kernel_size
                    + source_time[:, None],
                    mask=active[:, None] & channel_mask[None, :] & ~from_sequence[:, None],
                    other=0.0,
                )
                source = tl.where(
                    from_sequence[:, None], sequence_value, state_value
                )
                selected_weight = tl.load(
                    weight_ptr
                    + (route[:, None] * channels + channel[None, :])
                    * kernel_size
                    + kernel_index,
                    mask=active[:, None] & channel_mask[None, :],
                    other=0.0,
                )
                raw += source.to(tl.float32) * selected_weight.to(tl.float32)
            sigmoid = 1.0 / (1.0 + tl.exp(-raw))
            silu_derivative = sigmoid * (1.0 + raw * (1.0 - sigmoid))
            grad_output = tl.load(
                grad_output_ptr
                + flat[:, None] * channels
                + channel[None, :],
                mask=active[:, None] & channel_mask[None, :],
                other=0.0,
            )
            source_time = output_time - (kernel_size - 1 - kernel_target)
            from_sequence = source_time >= 0
            sequence_value = tl.load(
                x_ptr
                + (
                    batch_index[:, None] * sequence_length
                    + source_time[:, None]
                )
                * channels
                + channel[None, :],
                mask=active[:, None] & channel_mask[None, :] & from_sequence[:, None],
                other=0.0,
            )
            state_value = tl.load(
                state_ptr
                + (batch_index[:, None] * channels + channel[None, :])
                * kernel_size
                + kernel_size
                + source_time[:, None],
                mask=active[:, None] & channel_mask[None, :] & ~from_sequence[:, None],
                other=0.0,
            )
            source = tl.where(from_sequence[:, None], sequence_value, state_value)
            contribution = (
                grad_output.to(tl.float32)
                * silu_derivative
                * source.to(tl.float32)
            )
            grad_weight += tl.sum(contribution, axis=0)
        tl.store(
            grad_weight_ptr
            + (expert_index * channels + channel) * kernel_size
            + kernel_target,
            grad_weight,
            mask=channel_mask,
        )


class _RoutedCausalConv1dFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, route_ids, weights, initial_state, lengths, has_initial):
        x = x.contiguous()
        route_ids = route_ids.contiguous()
        weights = weights.contiguous()
        initial_state = initial_state.contiguous()
        lengths = lengths.contiguous()
        batch_size, sequence_length, channels = x.shape
        kernel_size = weights.shape[-1]
        output = torch.zeros_like(x)
        block_channels = 32
        grid = (batch_size * sequence_length, triton.cdiv(channels, block_channels))
        _routed_conv_forward_kernel[grid](
            x,
            route_ids,
            weights,
            initial_state,
            lengths,
            output,
            sequence_length,
            channels=channels,
            kernel_size=kernel_size,
            block_channels=block_channels,
        )
        ctx.save_for_backward(x, route_ids, weights, initial_state, lengths)
        ctx.has_initial = bool(has_initial)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        x, route_ids, weights, initial_state, lengths = ctx.saved_tensors
        grad_output = grad_output.contiguous()
        batch_size, sequence_length, channels = x.shape
        experts, _, kernel_size = weights.shape
        block_channels = 32

        grad_x = torch.empty_like(x)
        token_grid = (
            batch_size * sequence_length,
            triton.cdiv(channels, block_channels),
        )
        _routed_conv_backward_x_kernel[token_grid](
            x,
            route_ids,
            weights,
            initial_state,
            lengths,
            grad_output,
            grad_x,
            sequence_length,
            channels=channels,
            kernel_size=kernel_size,
            block_channels=block_channels,
        )

        grad_weights = torch.empty_like(weights)
        weight_grid = (
            experts,
            kernel_size,
            triton.cdiv(channels, block_channels),
        )
        _routed_conv_backward_weight_kernel[weight_grid](
            x,
            route_ids,
            weights,
            initial_state,
            lengths,
            grad_output,
            grad_weights,
            batch_size,
            sequence_length,
            channels=channels,
            kernel_size=kernel_size,
            block_tokens=32,
            block_channels=block_channels,
        )

        grad_state = None
        if ctx.has_initial:
            grad_state = torch.empty_like(initial_state)
            state_grid = (
                batch_size * kernel_size,
                triton.cdiv(channels, block_channels),
            )
            _routed_conv_backward_state_kernel[state_grid](
                x,
                route_ids,
                weights,
                initial_state,
                lengths,
                grad_output,
                grad_state,
                sequence_length,
                channels=channels,
                kernel_size=kernel_size,
                block_channels=block_channels,
            )
        return grad_x, None, grad_weights, grad_state, None, None


def _validate_shapes(
    x: torch.Tensor,
    route_ids: torch.Tensor,
    weights: torch.Tensor,
    initial_state: torch.Tensor | None,
    lengths: torch.Tensor | None,
) -> None:
    if x.ndim != 3:
        raise ValueError("x must have shape [batch, sequence, channels]")
    batch_size, seq_len, channels = x.shape
    if route_ids.shape != (batch_size, seq_len):
        raise ValueError("route_ids must have shape [batch, sequence]")
    if weights.ndim != 3 or weights.shape[1] != channels:
        raise ValueError("weights must have shape [experts, channels, kernel]")
    if weights.shape[-1] < 1:
        raise ValueError("causal convolution kernel must be nonempty")
    expected_state = (batch_size, channels, weights.shape[-1])
    if initial_state is not None and initial_state.shape != expected_state:
        raise ValueError(
            f"initial_state must have shape {expected_state}, got {tuple(initial_state.shape)}"
        )
    if lengths is not None and lengths.shape != (batch_size,):
        raise ValueError("lengths must have shape [batch]")


def _torch_routed_causal_conv1d(
    x: torch.Tensor,
    route_ids: torch.Tensor,
    weights: torch.Tensor,
    initial_state: torch.Tensor | None,
    lengths: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch_size, seq_len, channels = x.shape
    kernel_size = weights.shape[-1]
    route_ids = route_ids.to(device=x.device, dtype=torch.long)
    if lengths is None:
        lengths = torch.full(
            (batch_size,), seq_len, dtype=torch.long, device=x.device
        )
    else:
        lengths = lengths.to(device=x.device, dtype=torch.long)

    positions = torch.arange(seq_len, device=x.device)
    active = positions.unsqueeze(0) < lengths.unsqueeze(1)
    active_x = torch.where(active.unsqueeze(-1), x, torch.zeros_like(x))
    history = (
        x.new_zeros((batch_size, channels, kernel_size))
        if initial_state is None
        else initial_state
    )
    extended = torch.cat((history, active_x.transpose(1, 2)), dim=-1)
    windows = extended.unfold(-1, kernel_size, 1)[..., 1 : seq_len + 1, :]
    windows = windows.permute(0, 2, 1, 3)
    selected_weights = weights[route_ids]
    raw = (windows.to(weights.dtype) * selected_weights).sum(dim=-1)
    output = F.silu(raw).to(x.dtype)
    output = torch.where(active.unsqueeze(-1), output, torch.zeros_like(output))

    final_indexes = lengths[:, None] + torch.arange(
        kernel_size, device=x.device
    )[None, :]
    final_state = extended.gather(
        2, final_indexes[:, None, :].expand(-1, channels, -1)
    )
    return output, final_state


def routed_causal_conv1d(
    x: torch.Tensor,
    route_ids: torch.Tensor,
    weights: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    lengths: torch.Tensor | None = None,
    backend: str = "torch",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply route-selected depthwise causal kernels without route-run loops."""

    global _LAST_BACKEND_STATUS
    _validate_shapes(x, route_ids, weights, initial_state, lengths)
    if backend == "torch":
        _LAST_BACKEND_STATUS = RoutedConvBackendStatus(
            requested=backend,
            resolved="torch",
            triton_available=triton is not None,
        )
        return _torch_routed_causal_conv1d(
            x, route_ids, weights, initial_state, lengths
        )
    if backend != "triton":
        raise ValueError(f"unsupported routed causal convolution backend {backend!r}")
    if triton is None:
        raise ImportError("backend='triton' requires the Triton package")
    if not x.is_cuda:
        raise RuntimeError("the Triton routed causal convolution requires CUDA tensors")
    batch_size, seq_len, channels = x.shape
    route_ids = route_ids.to(device=x.device, dtype=torch.long)
    lengths = (
        torch.full((batch_size,), seq_len, dtype=torch.long, device=x.device)
        if lengths is None
        else lengths.to(device=x.device, dtype=torch.long)
    )
    has_initial = initial_state is not None
    state = (
        x.new_zeros((batch_size, channels, weights.shape[-1]))
        if initial_state is None
        else initial_state
    )
    output = _RoutedCausalConv1dFunction.apply(
        x, route_ids, weights, state, lengths, has_initial
    )

    positions = torch.arange(seq_len, device=x.device)
    active = positions.unsqueeze(0) < lengths.unsqueeze(1)
    active_x = torch.where(active.unsqueeze(-1), x, torch.zeros_like(x))
    extended = torch.cat((state, active_x.transpose(1, 2)), dim=-1)
    final_indexes = lengths[:, None] + torch.arange(
        weights.shape[-1], device=x.device
    )[None, :]
    final_state = extended.gather(
        2, final_indexes[:, None, :].expand(-1, channels, -1)
    )
    _LAST_BACKEND_STATUS = RoutedConvBackendStatus(
        requested=backend,
        resolved="triton",
        triton_available=True,
    )
    return output, final_state
