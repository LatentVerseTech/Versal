"""Batch-one, fixed-layout CUDA graph for the complete Euler action sampler.

Observation encoders always run on fresh inputs. Only static layout metadata is
reused; every replay copies new KV/GDN state, proprioception and random noise.
Both text-CFG branches and masked guidance rescaling run inside the graph.
Unsupported layouts retain the original sampler.
"""

import copy
import math
from itertools import accumulate
from collections import OrderedDict
import torch
from modeling.action_expert import ActionTimeCondition, pack_width, condition_action
from modeling.bagelvla.bagel import (
    _resolve_action_dimension_constraint,
    _constrain_inactive_action_dimensions,
)


def tensors(value):
    if torch.is_tensor(value):
        yield value
    elif isinstance(value, dict):
        for key in sorted(value, key=str):
            yield from tensors(value[key])
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from tensors(item)
    elif hasattr(value, "__dict__"):
        yield from tensors(vars(value))


def clone_tree(value):
    if torch.is_tensor(value):
        return value.clone()
    if isinstance(value, dict):
        return {k: clone_tree(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(clone_tree(v) for v in value)
    if isinstance(value, list):
        return [clone_tree(v) for v in value]
    if hasattr(value, "__dict__"):
        result = copy.copy(value)
        for k, v in vars(value).items():
            setattr(result, k, clone_tree(v))
        return result
    return value


class ActionGraph:
    def __init__(self, model, family):
        self.model = model
        self.family = family
        self.original = model.generate_action_upvla_vpp
        self.enabled = True
        self.entry = None
        self.entries = OrderedDict()
        self.captures = 0
        self.batch_cfg = True

    def __call__(self, **kw):
        if (
            not self.enabled
            or self.model.training
            or torch.is_grad_enabled()
            or len(kw["packed_seqlens"]) != 1
        ):
            return self.original(**kw)
        device = self.model.language_model.model.embed_tokens.weight.device
        if device.type != "cuda":
            return self.original(**kw)
        kw = {k: v.to(device) if torch.is_tensor(v) else v for k, v in kw.items()}
        steps = int(kw.get("num_timesteps", 10))
        shift = float(kw.get("timestep_shift", 1.0))
        cfg = float(kw.get("cfg_text_scale", 1.0))
        interval = tuple(kw.get("cfg_interval", (0.0, 1.0)))
        renorm = kw.get("cfg_renorm_type", "global")
        renorm_min = float(kw.get("cfg_renorm_min", 0.0))
        if (
            steps < 2
            or not math.isfinite(shift)
            or shift <= 0
            or not math.isfinite(cfg)
            or len(interval) != 2
            or not all(math.isfinite(v) for v in interval)
            or renorm not in {"global", "channel", "text_channel"}
            or not math.isfinite(renorm_min)
        ):
            return self.original(**kw)
        # Read and validate topology outside capture. Values remain part of the
        # key even if a new checkpoint happens to use the same tensor shapes.
        names = [
            "packed_position_ids",
            "packed_action_position_ids",
            "packed_seqlens",
            "key_values_lens",
            "packed_action_token_indexes",
            "packed_intrinsic_token_indexes",
            "packed_wrist_extrinsic_token_indexes",
            "packed_wrist_extrinsic_sides",
            "packed_wrist_intrinsic_token_indexes",
            "packed_wrist_intrinsic_sides",
            "packed_proprio_token_indexes",
            "packed_text_indexes",
            "packed_indexes",
            "packed_key_value_indexes",
        ]

        def layout(values):
            return {
                k: values[k].tolist() if values.get(k) is not None else None
                for k in names
            }

        def supported(values, topology):
            if (
                topology["packed_seqlens"] is None
                or len(topology["packed_seqlens"]) != 1
            ):
                return False
            n = topology["packed_seqlens"][0]
            act = topology["packed_action_token_indexes"] or []
            conditions = (
                (topology["packed_intrinsic_token_indexes"] or [])
                + (topology["packed_wrist_extrinsic_token_indexes"] or [])
                + (topology["packed_wrist_intrinsic_token_indexes"] or [])
                + (topology["packed_proprio_token_indexes"] or [])
            )
            return (
                sorted(act + conditions) == list(range(n))
                and not values["packed_text_ids"].numel()
            )

        topology = layout(kw)
        if not supported(kw, topology):
            return self.original(**kw)
        n = topology["packed_seqlens"][0]
        cfg_topology = None
        if cfg > 1.0:
            if (
                kw.get("cfg_text_generation_input") is None
                or kw.get("cfg_text_past_key_values") is None
            ):
                return self.original(**kw)  # preserve the model's missing-context error
            kw["cfg_text_generation_input"] = {
                k: v.to(device) if torch.is_tensor(v) else v
                for k, v in kw["cfg_text_generation_input"].items()
                if k != "packed_action_init_noises"
            }
            cfg_topology = layout(kw["cfg_text_generation_input"])
            if not supported(kw["cfg_text_generation_input"], cfg_topology) or len(
                cfg_topology["packed_action_token_indexes"]
            ) != len(topology["packed_action_token_indexes"]):
                return self.original(**kw)
        kw = dict(kw)
        if torch.is_tensor(kw.get("action_default_value")):
            return self.original(**kw)
        if kw.get("action_dim_mask") is not None:
            # Validate every replay too: boolean casts must not hide NaN/invalid
            # masks, and an all-disabled mask must keep the sampler error.
            _resolve_action_dimension_constraint(
                kw["packed_action_init_noises"],
                kw["action_dim_mask"],
                kw.get("action_default_value", 0.0),
            )
            kw["action_dim_mask"] = torch.as_tensor(
                kw["action_dim_mask"],
                device=kw["packed_action_init_noises"].device,
                dtype=torch.bool,
            )
        dynamic = {
            k: v
            for k, v in kw.items()
            if torch.is_tensor(v)
            or k == "past_key_values"
            or (
                cfg > 1.0
                and k in {"cfg_text_generation_input", "cfg_text_past_key_values"}
            )
        }
        signature = [
            (tuple(v.shape), str(v.dtype), str(v.device)) for v in tensors(dynamic)
        ]
        key = repr(
            (
                topology,
                cfg_topology,
                self.batch_cfg,
                cfg,
                interval,
                renorm,
                renorm_min,
                signature,
                steps,
                shift,
                kw.get("action_default_value", 0.0),
                torch.is_autocast_enabled(),
                torch.get_autocast_dtype("cuda"),
            )
        )
        if key not in self.entries:
            self.entry = None
            if len(self.entries) >= 2:
                self.entries.popitem(last=False)
            static = clone_tree(dynamic)
            run = self.build(
                static,
                n,
                steps,
                shift,
                kw.get("action_default_value", 0.0),
                cfg,
                interval,
                renorm,
                renorm_min,
            )
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    run()
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                output = run()
            self.entry = (key, static, graph, output, run)
            self.entries[key] = self.entry
            self.captures += 1
        self.entries.move_to_end(key)
        self.entry = self.entries[key]
        _, static, graph, output, _run = self.entry
        for target, source in zip(tensors(static), tensors(dynamic), strict=True):
            target.copy_(source)
        graph.replay()
        return (output.clone(),)

    def build_forward(self, d, n):
        m = self.model
        core = m.language_model.model
        act = d["packed_action_token_indexes"]
        device = act.device
        cond_list = [
            d[k]
            for k in (
                "packed_intrinsic_token_indexes",
                "packed_wrist_extrinsic_token_indexes",
                "packed_wrist_intrinsic_token_indexes",
                "packed_proprio_token_indexes",
            )
            if d.get(k) is not None and d[k].numel() > 0
        ]
        conditions = (
            torch.cat(cond_list)
            if cond_list
            else torch.empty(0, dtype=torch.long, device=device)
        )
        sample_lens = d["packed_seqlens"].tolist()
        action_rows = torch.arange(act.numel(), device=device)
        inverse = torch.zeros(act.numel(), dtype=torch.long, device=device)
        rowmap = torch.full((n,), -1, dtype=torch.long, device=device)
        rowmap[act] = 0
        use_workspace = False
        if self.family == "uam_qwen35":
            from modeling.uam_qwen35.gdn_route_plan import GDNRoutePlan
            from modeling.uam_qwen35.modeling_qwen35_mot import _apply_routed_modules

            route_cpu = {
                "und": torch.empty(0, dtype=torch.long),
                "gen": torch.empty(0, dtype=torch.long),
                "act": torch.arange(n),
            }
            plan = GDNRoutePlan.build(sample_lens, route_cpu, None).to(device)
            routes = {k: v.to(device) for k, v in route_cpu.items()}
            cache = d["past_key_values"].value_cache[0]
            prefix = cache.seen_tokens
            masks = d.get("_attention_masks")
            if masks is None:
                masks = [torch.ones(n, prefix + n, dtype=torch.bool, device=device)]
            # Action positions have no visual slots: current visual context has
            # already been consumed by the prefix encoders.
            positions = m.language_model.visual_context.build_mrope_position_ids(
                d["packed_position_ids"]
            )
        else:
            cache = d["past_key_values"]
            q = d["packed_seqlens"]
            k = d["key_values_lens"]
            kv_lens = k.tolist()
            lengths = [qv + kv for qv, kv in zip(sample_lens, kv_lens, strict=True)]
            cu_q = torch.tensor(
                [0] + list(accumulate(sample_lens)), dtype=torch.int32, device=device
            )
            cu_k = torch.tensor(
                [0] + list(accumulate(lengths)), dtype=torch.int32, device=device
            )
            # Only a complete, disjoint ACT + numerical-condition partition
            # may bypass routed gathers/scatters in the dense inference decoder.
            q._uam_full_act_partition = sorted(act.tolist() + conditions.tolist()) == list(range(n))
            q._uam_attention_layout = {
                False: (n, max(sample_lens), max(sample_lens), cu_q, cu_q),
                True: (sum(lengths), max(sample_lens), max(lengths), cu_q, cu_k),
            }

            # Each prefix/query partition must cover the workspace exactly.
            # Check once outside graph capture, including batched CFG offsets.
            total = sum(lengths)
            use_workspace = (
                q._uam_full_act_partition
                and all(getattr(layer, "_robot_dense_enabled", False) for layer in core.layers)
                and cache is not None and cache.key_cache.get(0) is not None
                and sorted(d["packed_key_value_indexes"].tolist() + d["packed_indexes"].tolist())
                == list(range(total))
            )

        def prepare():
            if use_workspace:
                # These copies run at replay time after refresh() has supplied
                # fresh K/V for both branches. Reuse across this chunk only.
                q._uam_action_kv = {}
                for idx, pk in cache.key_cache.items():
                    pv = cache.value_cache[idx]
                    keys = pk.new_empty((total, *pk.shape[1:]))
                    values = pv.new_empty((total, *pv.shape[1:]))
                    keys[d["packed_key_value_indexes"]] = pk
                    values[d["packed_key_value_indexes"]] = pv
                    q._uam_action_kv[idx] = keys, values
            # Hoist denoising-loop invariants (condition embeddings, action pos
            # embed, and RoPE cos/sin) once per graph replay instead of per step.
            text = m.language_model.model.embed_tokens(d["packed_text_ids"])
            base_seq = text.new_zeros((n, m.hidden_size))
            if m.use_intrinsic and d.get("packed_intrinsic_token_indexes") is not None and d["packed_intrinsic_token_indexes"].numel() > 0:
                base_seq[d["packed_intrinsic_token_indexes"]] = pack_width(
                    m.intrinsic2llm(d["packed_intrinsic_latent"].to(base_seq.dtype)),
                    m.hidden_size,
                )
            if (
                getattr(m, "use_wrist_extrinsic", False)
                and d.get("packed_wrist_extrinsic_token_indexes") is not None
                and d["packed_wrist_extrinsic_token_indexes"].numel() > 0
            ):
                embeds = m._embed_wrist_tokens(
                    d["packed_wrist_extrinsic_latent"],
                    d["packed_wrist_extrinsic_sides"],
                    m.wrist_extrinsic2llm,
                    m.wrist_extrinsic_side_embed,
                    dtype=base_seq.dtype,
                    device=base_seq.device,
                )
                base_seq[d["packed_wrist_extrinsic_token_indexes"]] = pack_width(
                    embeds, m.hidden_size
                )
            if (
                getattr(m, "use_wrist_intrinsic", False)
                and d.get("packed_wrist_intrinsic_token_indexes") is not None
                and d["packed_wrist_intrinsic_token_indexes"].numel() > 0
            ):
                embeds = m._embed_wrist_tokens(
                    d["packed_wrist_intrinsic_latent"],
                    d["packed_wrist_intrinsic_sides"],
                    m.wrist_intrinsic2llm,
                    m.wrist_intrinsic_side_embed,
                    dtype=base_seq.dtype,
                    device=base_seq.device,
                )
                base_seq[d["packed_wrist_intrinsic_token_indexes"]] = pack_width(
                    embeds, m.hidden_size
                )
            if m.use_proprio and d.get("packed_proprio_token_indexes") is not None and d["packed_proprio_token_indexes"].numel() > 0:
                base_seq[d["packed_proprio_token_indexes"]] = pack_width(
                    m.proprio2llm(d["packed_proprio_latent"].to(base_seq.dtype)),
                    m.hidden_size,
                )
            act_pos = m.action_pos_embed(d["packed_action_position_ids"])
            if self.family == "uam_qwen35":
                pos = core.rotary_emb(base_seq, positions)
            else:
                cos, sin = core.rotary_emb(base_seq, d["packed_position_ids"].unsqueeze(0))
                pos = (cos.squeeze(0), sin.squeeze(0))
            return base_seq, act_pos, pos

        def forward(x, t, prepared=None, precomputed_time_emb=None):
            if prepared is None:
                prepared = prepare()
            base_seq, act_pos, pos = prepared
            seq = base_seq.clone()
            hidden = m.act2llm(x)
            hidden = hidden + act_pos.to(hidden.dtype)
            if m.action_adaln:
                time_emb = (
                    precomputed_time_emb
                    if precomputed_time_emb is not None
                    else m.action_time_input(t.reshape(1))
                )
                time = ActionTimeCondition(
                    time_emb,
                    action_rows,
                    inverse,
                    rowmap,
                )
            else:
                hidden = hidden + (
                    precomputed_time_emb.expand(x.shape[0], -1)
                    if precomputed_time_emb is not None
                    else m.action_time_input(t.expand(x.shape[0]))
                )
                time = None
            seq[act] = pack_width(hidden, m.hidden_size).to(seq.dtype)
            if self.family == "uam_qwen35":
                for layer in core.layers:
                    seq = layer(
                        packed_sequence=seq,
                        sample_lens=sample_lens,
                        position_embeddings=pos,
                        packed_und_token_indexes=routes["und"],
                        packed_act_token_indexes=act,
                        packed_act_condition_indexes=conditions,
                        attention_mask=masks,
                        cache=cache,
                        update_context_cache=False,
                        gdn_route_plan=plan,
                        normalized_routes=routes,
                        action_time_embedding=time,
                    )
                raw = seq
                seq = _apply_routed_modules(seq, routes, core.final_norm)
                seq = condition_action(core, "action_final_adaln", seq, raw, act, time)
            else:
                for layer in core.layers:
                    seq, _ = layer(
                        packed_query_sequence=seq,
                        query_lens=d["packed_seqlens"],
                        packed_query_position_embeddings=pos,
                        packed_query_indexes=d["packed_indexes"],
                        past_key_values=cache,
                        key_values_lens=d["key_values_lens"],
                        packed_key_value_indexes=d["packed_key_value_indexes"],
                        update_past_key_values=False,
                        is_causal=False,
                        mode="act",
                        action_time_embedding=time,
                        packed_act_token_indexes=act,
                        packed_proprio_token_indexes=conditions,
                    )
                raw = seq
                normalized = torch.zeros_like(seq)
                normalized[act] = core.norm_moe_act(seq[act])
                seq = condition_action(
                    core, "action_final_adaln", normalized, raw, act, time
                )
            return m.llm2act(seq[..., : m.action_hidden_size])[act]

        forward.prepare = prepare
        return forward

    def build(self, d, n, steps, shift, default, cfg, interval, renorm, renorm_min):
        forward = self.build_forward(d, n)
        noise = d["packed_action_init_noises"]
        # Match the original sampler's CUDA FP32 Euler grid exactly.
        schedule = torch.linspace(1, 0, steps, device=noise.device)
        schedule = shift * schedule / (1 + (shift - 1) * schedule)
        dts = schedule[:-1] - schedule[1:]
        # Compare in the schedule dtype, just like the original tensor scalar
        # tests (Python float comparisons differ at non-representable boundaries).
        guided_steps = (
            ((schedule[:-1] > interval[0]) & (schedule[:-1] <= interval[1])).tolist()
            if cfg > 1.0
            else [False] * (steps - 1)
        )
        active, defaults = _resolve_action_dimension_constraint(
            noise, d.get("action_dim_mask"), default
        )
        unconditional = None
        combined = None
        refresh = None
        if any(guided_steps):
            uncond = dict(d["cfg_text_generation_input"])
            uncond["past_key_values"] = d["cfg_text_past_key_values"]
            if getattr(self, "batch_cfg", False):
                from .cfg_batch import pack_branches

                packed, refresh = pack_branches(d, uncond, self.family)
                combined = self.build_forward(
                    packed, int(packed["packed_seqlens"].sum())
                )
            else:
                unconditional = self.build_forward(
                    uncond, int(uncond["packed_seqlens"][0])
                )

        # Keep fixed-schedule tensors alive in the graph closure. The cache key
        # includes step count, shift, device and autocast type. Project one row
        # at a time to preserve the original BF16 matrix reduction order.
        fixed_times = None
        if self.family == "bagelvla" and self.model.action_adaln:
            layers = self.model.language_model.model.layers
            projections = [
                module for layer in layers
                for module in (layer.action_attn_adaln, layer.action_mlp_adaln)
                if getattr(module, "_robot_fused_enabled", False)
            ]
            if projections:
                fixed_times = self.model.action_time_input(schedule[:-1]).split(1)
                for row in fixed_times:
                    row._uam_projections = {
                        mod: torch.nn.functional.linear(row, mod.weight, mod.bias)
                        for mod in projections
                    }

        def run():
            if refresh is not None:
                refresh()
            prepared_fwd = forward.prepare() if not all(guided_steps) or combined is None else None
            prepared_uncond = unconditional.prepare() if unconditional is not None else None
            prepared_combined = combined.prepare() if combined is not None else None
            if fixed_times is None:
                time_embeds = self.model.action_time_input(schedule[:-1])
            noise = d["packed_action_init_noises"]
            x = noise
            for i in range(steps - 1):
                x = _constrain_inactive_action_dimensions(
                    x,
                    initial_noise=noise,
                    timestep=schedule[i],
                    active_mask=active,
                    inactive_default=defaults,
                )
                step_time = fixed_times[i] if fixed_times is not None else time_embeds[i : i + 1]
                if guided_steps[i] and combined is not None:
                    velocity, dropped = combined(
                        torch.cat((x, x)), schedule[i], prepared_combined, step_time
                    ).chunk(2)
                else:
                    velocity = forward(x, schedule[i], prepared_fwd, step_time)
                    if guided_steps[i]:
                        dropped = unconditional(x, schedule[i], prepared_uncond, step_time)
                if guided_steps[i]:
                    guided = dropped + cfg * (velocity - dropped)
                    conditional_norm_input, guided_norm_input = velocity, guided
                    if active is not None:
                        conditional_norm_input = torch.where(active, velocity, 0.0)
                        guided_norm_input = torch.where(active, guided, 0.0)
                    if renorm in {"channel", "text_channel"}:
                        conditional_norm = torch.norm(
                            conditional_norm_input, dim=-1, keepdim=True
                        )
                        guided_norm = torch.norm(
                            guided_norm_input, dim=-1, keepdim=True
                        )
                    else:
                        conditional_norm = torch.norm(conditional_norm_input)
                        guided_norm = torch.norm(guided_norm_input)
                    scale = (conditional_norm / (guided_norm + 1e-8)).clamp(
                        min=renorm_min, max=1.0
                    )
                    velocity = guided * scale
                if active is not None:
                    velocity = torch.where(
                        active, velocity, (noise - defaults).to(velocity.dtype)
                    )
                x = x - velocity.to(x.device) * dts[i]
                x = _constrain_inactive_action_dimensions(
                    x,
                    initial_noise=noise,
                    timestep=schedule[i + 1],
                    active_mask=active,
                    inactive_default=defaults,
                )
            return x

        return run


class QwenPrefixGraph:
    """Bounded graphs for fresh all-UND prefix encodings, including hybrid state."""

    def __init__(self, core):
        self.core = core
        self.original = core._forward_all_und_official
        self.entries = OrderedDict()
        self.enabled = True

    def __call__(
        self,
        inputs_embeds,
        position_ids,
        attention_mask,
        past_key_values,
        use_cache,
        update_context_cache,
    ):
        if not self.enabled or self.core.training or torch.is_grad_enabled():
            return self.original(
                inputs_embeds,
                position_ids,
                attention_mask,
                past_key_values,
                use_cache,
                update_context_cache,
            )
        from modeling.uam_qwen35.modeling_text import fork_cache
        from modeling.uam_qwen35.modeling_qwen35_mot import Qwen35MoTModelOutput

        values = (inputs_embeds, position_ids, attention_mask, past_key_values)
        prefix = past_key_values.seen_tokens if past_key_values is not None else 0
        key = repr(
            (
                [
                    (tuple(t.shape), str(t.dtype), str(t.device))
                    for t in tensors(values)
                ],
                prefix,
                use_cache,
                update_context_cache,
                torch.is_autocast_enabled(),
                torch.get_autocast_dtype("cuda"),
            )
        )
        if key not in self.entries:
            if len(self.entries) >= 8:
                self.entries.popitem(last=False)
            static = clone_tree(values)

            def run():
                x, pos, mask, source = static
                work = (
                    fork_cache(source, clone_states=False)
                    if source is not None
                    else None
                )
                return self.original(
                    x, pos, mask, work, use_cache, update_context_cache
                )

            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    run()
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                out = run()
            self.entries[key] = (static, graph, out, run)
        self.entries.move_to_end(key)
        static, graph, out, _ = self.entries[key]
        for target, source in zip(tensors(static), tensors(values), strict=True):
            target.copy_(source)
        graph.replay()
        result_cache = clone_tree(out.past_key_values)
        if past_key_values is not None and result_cache is not None:
            past_key_values.__dict__.update(vars(result_cache))
            result_cache = past_key_values
        return Qwen35MoTModelOutput(
            last_hidden_state=out.last_hidden_state.clone(),
            past_key_values=result_cache,
        )


class UamPrefixGraph:
    """Cache fresh UND prefix computation for the legacy UAM decoder."""

    def __init__(self, core):
        import inspect

        self.core = core
        self.original = core.forward_inference
        self.signature = inspect.signature(self.original)
        self.entries = OrderedDict()
        self.packed_plans = OrderedDict()
        self.packed_captures = self.packed_replays = 0
        self.enabled = True

    def __call__(self, *args, **kwargs):
        from .packed_prefix import collecting_prefix

        bound = self.signature.bind(*args, **kwargs)
        bound.apply_defaults()
        kw = bound.arguments
        request = collecting_prefix(self)
        if request is not None:
            return request.defer(kw)
        if (
            not self.enabled
            or self.core.training
            or torch.is_grad_enabled()
            or kw["mode"] not in ("und", "gen")
            or len(kw["query_lens"]) != 1
        ):
            return self.original(*args, **kwargs)
        from modeling.bagelvla.qwen2_navit import NaiveCache, BaseNavitOutputWithPast

        values = {
            k: v for k, v in kw.items() if torch.is_tensor(v) or k == "past_key_values"
        }
        n = kw["packed_query_sequence"].shape[0]
        prefix = (
            int(kw["key_values_lens"][0]) if kw["key_values_lens"] is not None else 0
        )
        key = repr(
            (
                [
                    (tuple(t.shape), str(t.dtype), str(t.device))
                    for t in tensors(values)
                ],
                prefix,
                kw["mode"],
                kw["is_causal"],
                kw["update_past_key_values"],
                torch.is_autocast_enabled(),
                torch.get_autocast_dtype("cuda"),
            )
        )
        if key not in self.entries:
            if len(self.entries) >= 8:
                self.entries.popitem(last=False)
            static = clone_tree(values)
            device = static["packed_query_sequence"].device
            q = static["query_lens"]
            cu = torch.tensor([0, n], device=device, dtype=torch.int32)
            q._uam_attention_layout = {
                False: (n, n, n, cu, cu),
                True: (
                    n + prefix,
                    n,
                    n + prefix,
                    cu,
                    torch.tensor([0, n + prefix], device=device, dtype=torch.int32),
                ),
            }

            def run():
                source = static["past_key_values"]
                cache = None
                if source is not None:
                    cache = NaiveCache(source.num_layers)
                    cache.key_cache = dict(source.key_cache)
                    cache.value_cache = dict(source.value_cache)
                seq = static["packed_query_sequence"]
                cos, sin = self.core.rotary_emb(
                    seq, static["packed_query_position_ids"].unsqueeze(0)
                )
                for layer in self.core.layers:
                    seq, cache = layer(
                        packed_query_sequence=seq,
                        query_lens=q,
                        packed_query_position_embeddings=(
                            cos.squeeze(0),
                            sin.squeeze(0),
                        ),
                        packed_query_indexes=static["packed_query_indexes"],
                        past_key_values=cache,
                        key_values_lens=static["key_values_lens"],
                        packed_key_value_indexes=static["packed_key_value_indexes"],
                        update_past_key_values=kw["update_past_key_values"],
                        is_causal=kw["is_causal"],
                        mode=kw["mode"],
                        action_time_embedding=None,
                        packed_vae_token_indexes=static.get("packed_vae_token_indexes"),
                        packed_text_indexes=static.get("packed_text_indexes"),
                    )
                if kw["mode"] == "und":
                    seq = self.core.norm(seq)
                else:
                    normalized = torch.zeros_like(seq)
                    text = static["packed_text_indexes"]
                    visual = static["packed_vae_token_indexes"]
                    normalized[text] = self.core.norm(seq[text])
                    normalized[visual] = self.core.norm_moe_gen(seq[visual])
                    seq = normalized
                return BaseNavitOutputWithPast(
                    packed_query_sequence=seq, past_key_values=cache
                )

            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    run()
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                out = run()
            self.entries[key] = (static, graph, out, run)
        self.entries.move_to_end(key)
        static, graph, out, _ = self.entries[key]
        for target, source in zip(tensors(static), tensors(values), strict=True):
            target.copy_(source)
        graph.replay()
        cache = clone_tree(out.past_key_values)
        if kw["past_key_values"] is not None and cache is not None:
            kw["past_key_values"].__dict__.update(vars(cache))
            cache = kw["past_key_values"]
        return BaseNavitOutputWithPast(
            packed_query_sequence=out.packed_query_sequence.clone(),
            past_key_values=cache,
        )


class TensorModuleGraph:
    """One bounded graph for a pure tensor module (UAM's fixed-size ViT)."""

    def __init__(self, module):
        self.module = module
        self.original = module.forward
        self.entry = None
        self.enabled = True

    def __call__(self, *args, **kwargs):
        if not self.enabled or self.module.training or torch.is_grad_enabled():
            return self.original(*args, **kwargs)
        device = next(self.module.parameters()).device

        def move(v):
            if torch.is_tensor(v):
                return v.to(device)
            if isinstance(v, dict):
                return {k: move(x) for k, x in v.items()}
            if isinstance(v, tuple):
                return tuple(move(x) for x in v)
            if isinstance(v, list):
                return [move(x) for x in v]
            return v

        values = move((args, kwargs))

        def signature(v):
            if torch.is_tensor(v):
                return (tuple(v.shape), str(v.dtype), str(v.device))
            if isinstance(v, dict):
                return {k: signature(x) for k, x in v.items()}
            if isinstance(v, (tuple, list)):
                return [signature(x) for x in v]
            return v

        key = repr(
            (
                signature(values),
                torch.is_autocast_enabled(),
                torch.get_autocast_dtype("cuda"),
            )
        )
        if self.entry is None or key != self.entry[0]:
            self.entry = None
            static = clone_tree(values)

            def run():
                return self.original(*static[0], **static[1])

            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    run()
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                out = run()
            self.entry = (key, static, graph, out, run)
        _, static, graph, out, _ = self.entry
        for target, source in zip(tensors(static), tensors(values), strict=True):
            target.copy_(source)
        graph.replay()
        return out.clone()


class QwenVisionGraph:
    """Bounded CUDA graph cache for Qwen3.5 vision encoder (multi-view/variable grid)."""

    def __init__(self, vision_model):
        self.module = vision_model
        self.original = vision_model.forward
        self.entries = OrderedDict()
        self.enabled = True
        self.captures = 0

    def __call__(self, hidden_states, grid_thw, return_dict=True, **kwargs):
        if (
            not self.enabled
            or self.module.training
            or torch.is_grad_enabled()
            or not hidden_states.is_cuda
            or kwargs
        ):
            return self.original(hidden_states, grid_thw, return_dict=return_dict, **kwargs)
        from transformers.modeling_outputs import BaseModelOutputWithPooling

        if torch.is_tensor(grid_thw):
            grid_key = tuple(tuple(int(v) for v in row) for row in grid_thw.tolist())
            grid_arg = grid_thw.tolist()
        else:
            grid_key = tuple(tuple(int(v) for v in row) for row in grid_thw)
            grid_arg = [list(row) for row in grid_key]
        key = repr(
            (
                tuple(hidden_states.shape),
                str(hidden_states.dtype),
                str(hidden_states.device),
                grid_key,
                bool(return_dict),
                torch.is_autocast_enabled(),
                torch.get_autocast_dtype("cuda"),
            )
        )
        if key not in self.entries:
            if len(self.entries) >= 8:
                self.entries.popitem(last=False)
            static_x = hidden_states.clone()
            # Pre-populate geometry cache outside capture so no CPU-GPU transfers occur in graph.
            self.original(static_x, grid_arg, return_dict=return_dict)

            def run():
                return self.original(static_x, grid_arg, return_dict=return_dict)

            stream = torch.cuda.Stream(device=hidden_states.device)
            stream.wait_stream(torch.cuda.current_stream(hidden_states.device))
            with torch.cuda.stream(stream):
                for _ in range(2):
                    run()
            torch.cuda.current_stream(hidden_states.device).wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                out = run()
            self.entries[key] = (static_x, graph, out, run)
            self.captures += 1
        self.entries.move_to_end(key)
        static_x, graph, out, _ = self.entries[key]
        static_x.copy_(hidden_states)
        graph.replay()
        if return_dict:
            return BaseModelOutputWithPooling(
                last_hidden_state=out.last_hidden_state.clone(),
                pooler_output=out.pooler_output.clone(),
            )
        return (out[0].clone(), out[1].clone())


class VaeContextGraph:
    """GPU FP32 encoder; retain the released CPU VAE sampling/RNG contract."""

    def __init__(self, model, vae):
        self.model = model
        self.reuse_hits = 0
        self.original = model.forward_cache_update_vae
        self.vae = vae
        self.enabled = True
        self.encoder = (
            copy.deepcopy(vae.encoder)
            .to(model.language_model.model.embed_tokens.weight.device)
            .eval()
        )
        self.graph = TensorModuleGraph(self.encoder)

    def __call__(self, vae_model, *args, **kwargs):
        if not self.enabled:
            return self.original(vae_model, *args, **kwargs)
        from .packed_prefix import active_request

        owner = self
        request = active_request(self.model)
        generator = request.generator if request is not None else None
        if kwargs.get("need_vae_type", "clean") == "pure_noise":
            # The reference sampler draws from the CPU VAE posterior before
            # discarding it. Advance the same RNG without an encoder pass.
            if request is not None:
                image = kwargs["padded_images"]
                if self.vae.reg.sample:
                    torch.randn(
                        (len(image), self.vae.encoder.conv_out.out_channels // 2,
                         image.shape[2] // 8, image.shape[3] // 8),
                        device="cpu", dtype=image.dtype, generator=generator,
                    )
                if kwargs.get("packed_latent_noise") is None:
                    width = self.model.latent_patch_size ** 2 * self.model.latent_channel
                    kwargs["packed_latent_noise"] = torch.randn(
                        (len(kwargs["packed_vae_token_indexes"]), width),
                        device="cpu", dtype=image.dtype, generator=generator,
                    )
            return self.original(vae_model, *args, **kwargs)

        class Encoder:
            def encode(self, image):
                if (request is not None and request.previous_image is not None
                        and torch.equal(image, request.previous_image)):
                    moments = request.moments
                    owner.reuse_hits += 1
                else:
                    with (
                        torch.autocast("cuda", enabled=False),
                        torch.backends.cudnn.flags(allow_tf32=False),
                    ):
                        moments = owner.graph(
                            image.to(next(owner.encoder.parameters()).device)
                        ).to(image.device)
                    if request is not None:
                        request.previous_image = image.clone()
                        request.moments = moments
                # Reuse only the distribution. Each branch gets an independent
                # posterior sample, also when a request-local seed was supplied.
                if generator is None or not owner.vae.reg.sample:
                    z = owner.vae.reg(moments)
                else:
                    mean, logvar = moments.chunk(2, dim=owner.vae.reg.chunk_dim)
                    eps = torch.randn(mean.shape, device="cpu", dtype=mean.dtype, generator=generator)
                    z = mean + torch.exp(0.5 * logvar) * eps.to(mean.device)
                return owner.vae.scale_factor * (z - owner.vae.shift_factor)

        return self.original(Encoder(), *args, **kwargs)
