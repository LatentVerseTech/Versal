"""Compact action expert and per-sample language CFG."""

import torch

from . import exact, kernels as ops
from .core import Graph, gdn_inputs, gdn_output, qkv, attn_out, mlp


class Sampler:
    """Action Expert. Two or six condition tokens precede the 50 action tokens."""

    def __init__(self, w, base, image_len, text_len):
        self.w, self.model, self.core = w, w.model, w.core
        self.rows = 56 if w.wrists else 52
        self.r = w.recipe
        self.norm = exact.norm
        self.b = 1
        self.base, self.image_len, self.text_len = base, image_len, text_len
        self.col = torch.arange(image_len + text_len + self.rows + 7, device=w.device)
        # Omitted calibration tokens advance the position counter without adding keys.
        self.offset = torch.arange(56, device=w.device).clamp_max_(6)
        if not w.wrists:
            self.offset = torch.cat((self.offset[:1], self.offset[5:]))

    def _layout(self, sources, lengths):
        # One row per (request, CFG branch). All scratch and layout metadata
        # are native graph allocations. No topology tensors return to the CPU.
        c = len(sources)
        extra = self.text_len if c == 2 or sources[0][-1][0].shape[1] > self.image_len else 0
        maxkv = self.image_len + extra
        lens = torch.cat(lengths)
        pos = self.base + lens[:, None] + self.offset[None, :]
        x = self.w.pos.new_empty(c * self.b, self.rows, 1)
        rope = self.core.rotary_emb(x, pos)
        prefix_lengths = (lens + self.image_len).int()
        cols = self.col[: maxkv + self.rows]
        allowed = (cols[None, :] < prefix_lengths[:, None]) | (cols[None, :] >= maxkv)
        mask = allowed[:, None, None, :].expand(-1, 1, self.rows, -1).contiguous()
        cache = []
        for i, layer in enumerate(self.core.layers):
            pairs = [branch[i] for branch in sources]
            if layer.block_type == "linear_attention":
                state, h = (
                    torch.cat(parts, dim=0).contiguous() if c > 1 else parts[0].contiguous()
                    for parts in zip(*pairs)
                )
                cache.append((state.transpose(1, 2).contiguous(), h.bfloat16()))
                continue

            # Keep KV in grouped-head form, reserve a fixed suffix once per
            # request and overwrite all self.rows slots on each denoising evaluation.
            def buf(parts):
                out = parts[0].new_zeros(c * self.b, maxkv + self.rows, 4, 256)
                for j, part in enumerate(parts):
                    out[j * self.b : (j + 1) * self.b, : part.size(1)].copy_(part)
                return out

            cache.append(tuple(buf(parts) for parts in zip(*pairs)))
        return tuple(cache), rope, prefix_lengths, mask

    def prepare(self, ctx, lengths, cond):
        intrinsic = self.model.intrinsic2llm(cond[:, :4].bfloat16())
        state = self.model.proprio2llm(cond[:, 4 : 4 + self.w.pro].bfloat16())
        end = 4 + self.w.pro
        parts = [intrinsic[:, None]]
        if self.w.wrists:
            for name, width in (("wrist_extrinsic", 9), ("wrist_intrinsic", 4)):
                values = cond[:, end : end + 2 * width].reshape(-1, width).bfloat16()
                emb = getattr(self.model, name + "_side_embed")
                projected = getattr(self.model, name + "2llm")(values)
                parts.append(projected.view(self.b, 2, -1) + emb.to(projected.dtype))
                end += 2 * width
        parts.append(state[:, None])
        conditions = torch.cat(parts, 1)
        layouts = {}
        zero = torch.zeros_like(lengths)
        if not self.r.guided:
            layouts["cond"] = self._layout((ctx[0],), (lengths,))
        else:
            layouts["both"] = self._layout(ctx, (lengths, zero))
        return (
            conditions,
            cond[:, end : end + 1, None],
            cond[:, end + 1 : end + 2, None],
            cond[:, None, end + 2 :].bool(),
        ), layouts

    def _gdn(self, expert, x, kv, packed):
        raw, z, beta, g = gdn_inputs(expert, x, packed)
        cs, initial = kv
        q, k, v = ops.causal_qkv(raw, cs, packed["conv"], l2=True, gva=True, tc=True, rows=4)
        y = ops.read_only_gdn(q, k, v, g, beta, initial, scanned=True)
        return gdn_output(y, z, packed, expert.norm)

    def _attention(self, expert, x, kv, packed, rope, mask, mixer):
        kc, vc = kv

        def attention(q, k, v, mask, scale):
            return mixer._attention(q[0], k[0], v[0], mask[0, 0])[None]

        q, k, v, gate = qkv(expert, x, rope, packed)
        if self.r.guided:
            # Preserve both native key lengths while packing all wide linear
            # operations and the GDN recurrence across CFG branches.
            kc[:1, -self.rows :].copy_(k[:1])
            vc[:1, -self.rows :].copy_(v[:1])
            n = self.image_len
            kc[1:, n : n + self.rows].copy_(k[1:])
            vc[1:, n : n + self.rows].copy_(v[1:])
            full = mask[:1]
            y = torch.cat(
                (
                    attention(q[:1], kc[:1], vc[:1], full, expert.scaling),
                    attention(
                        q[1:],
                        kc[1:, : n + self.rows],
                        vc[1:, : n + self.rows],
                        full[:, :, :, : n + self.rows],
                        expert.scaling,
                    ),
                )
            )
        else:
            kc[:, -self.rows :].copy_(k)
            vc[:, -self.rows :].copy_(v)
            y = attention(q, kc, vc, mask, expert.scaling)
        return attn_out(y if self.r.guided else y.contiguous(), gate, packed)

    def network(self, x, layout, mod):
        cache, rope, _, mask = layout
        update, previous = None, None
        for i, layer in enumerate(self.core.layers):
            expert = layer.token_mixer.experts["act"]
            packed = self.w.packs["act"][i]
            a, m = mod[2 * i : 2 * i + 2]
            r, hidden = self.norm(x, layer.input_layernorm["act"], a, update, previous)
            if r is not None:
                x = r
            if layer.block_type == "linear_attention":
                update = self._gdn(expert, hidden, cache[i], packed)
            else:
                update = self._attention(expert, hidden, cache[i], packed, rope, mask, layer.token_mixer)
            x, hidden = self.norm(x, layer.post_attention_layernorm["act"], m, update, a)
            update = mlp(hidden, packed)
            previous = m
        _, x = self.norm(x, self.core.final_norm["act"], mod[-1], update, previous)
        return self.model.llm2act(x)[:, -50:]

    def step(self, x, params, layouts, i, noise):
        conditions, cfg, default, active = params
        m = self.w.mod_at(i)
        seq = torch.cat((conditions, self.model.act2llm(x) + self.w.pos), 1)
        if not self.r.guided:
            velocity = self.network(seq, layouts["cond"], m)
        else:
            velocity, drop = self.network(torch.cat((seq, seq)), layouts["both"], m).chunk(2)
            # Native CFG applies a Python scalar and renormalizes active channels.
            # Preserve BF16 Euler products when the unguided path skips CFG.
            g = drop + ((velocity - drop).float() * cfg).to(velocity.dtype)
            numerator = torch.norm(torch.where(active, velocity, 0.0), dim=-1, keepdim=True)
            denominator = torch.norm(torch.where(active, g, 0.0), dim=-1, keepdim=True)
            velocity = g * (numerator / (denominator + 1.0e-8)).clamp(0.0, 1.0)
        dt = self.w.dt.index_select(0, i).view(()) if torch.is_tensor(i) else self.w.dt[i]
        t = self.w.schedule.index_select(0, i + 1).view(()) if torch.is_tensor(i) else self.w.schedule[i + 1]
        return torch.where(active, x - velocity * dt, (1.0 - t) * default + t * noise)

    def capture(self, ctx, lengths, cond, noise, stream):
        x = torch.empty_like(noise)
        index = torch.zeros(1, dtype=torch.long, device=noise.device)

        def start():
            index.zero_()
            x.copy_(noise)
            return self.prepare(ctx, lengths, cond)

        init = Graph(start, stream, True, pool=self.w.pools["init"])

        def run_one():
            x.copy_(self.step(x, *init.out, index, noise))
            index.add_(1)
            return x

        step = Graph(run_one, stream, True, pool=self.w.pools["step"])

        def sample():
            init()
            for _ in range(10):
                step()
            return x

        sample.out = x
        sample.children = (init,) + (step,) * 10
        sample._storage = (index, x)
        return sample
