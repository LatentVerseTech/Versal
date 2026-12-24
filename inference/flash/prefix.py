"""Vision and hybrid prefix. No LM logits and no cross-request state."""

import torch
import torch.nn.functional as F

from . import exact, kernels as ops
from .projection import grouped_patch
from .core import gdn_inputs, mlp, qkv, attn_out


class Vision:
    def __init__(self, weights, n, grid):
        self.tower = tower = weights.model.vit_model.vision_model
        self.tuner = weights.tuner
        self.use_flash = weights.recipe.vision_flash
        h, w = grid
        self.count = n
        self.merge_images = grid == (7, 9)
        self.norm_mode = None
        self.seqlen = h * w * 4
        self.lut = ((torch.arange(256, dtype=torch.float32) / 255.0 - 0.5) / 0.5).to(
            device=weights.device, dtype=torch.bfloat16
        )
        grids = [(1, h * 2, w * 2)] * n
        p, idx, alpha, self.cu, self.maxlen = tower._geometry_cache.prepare(
            grids, tower.spatial_merge_size, tower.num_grid_per_side, weights.device, self.seqlen * n
        )
        # Same interpolation order as the vendored geometry cache.
        self.pos = (tower.pos_embed.weight[idx] * alpha[:, :, None]).sum(1).to(torch.bfloat16)
        theta = tower.rotary_pos_emb(p).flatten(1).repeat(1, 2)
        self.rotary = (theta.cos(), theta.sin())

    def project(self, op, x):
        if self.tuner and op.weight.dtype == torch.bfloat16 and op.weight.is_contiguous():
            # Autocast runs LayerNorm in FP32, then casts just before addmm.
            return self.tuner(x.bfloat16(), op.weight)
        return op(x)

    def normalize(self, op, x):
        # ATen's vectorized CUDA layer norm accumulates BF16 inputs in
        # FP32. It can store directly to the dtype of the next projection.
        if self.norm_mode is False:
            return op(x)
        if x.dtype != torch.bfloat16 or x.dtype != op.weight.dtype or op.bias.dtype != x.dtype:
            self.norm_mode = False
            return op(x)
        with torch.autocast("cuda", enabled=False):
            y = op(x)
        if self.norm_mode is None:
            target = op(x).bfloat16()
            self.norm_mode = torch.equal(y, target)
            return target
        return y

    def __call__(self, pixels):
        x = ops.pack_rgb(pixels, self.lut)
        patch = self.tower.patch_embed
        x = grouped_patch(patch, x, warp=2, fast_start=True) + self.pos
        for block in self.tower.blocks:
            a = block.attn
            q, k, v = exact.vision_rope(self.project(a.qkv, self.normalize(block.norm1, x)), self.rotary)
            if self.use_flash:
                from flash_attn import flash_attn_varlen_func

                y = flash_attn_varlen_func(
                    q,
                    k,
                    v,
                    self.cu,
                    self.cu,
                    self.maxlen,
                    self.maxlen,
                    dropout_p=0.0,
                    softmax_scale=a.scaling,
                    causal=False,
                )
            else:
                # Keep the same projections and rotary embeddings. Apply the
                # checkpoint's ordinary attention separately within each view.
                views = []
                for start in range(0, q.shape[0], self.maxlen):
                    chunks = [z[start : start + self.maxlen].transpose(0, 1).unsqueeze(0) for z in (q, k, v)]
                    views.append(a._attention(*chunks))
                y = torch.cat(views, dim=2).squeeze(0).transpose(0, 1)
            x = x + self.project(a.proj, y.flatten(1))
            m = block.mlp
            hidden = self.project(m.linear_fc1, self.normalize(block.norm2, x))
            x = x + self.project(m.linear_fc2, m.act_fn(hidden))
        if self.merge_images:
            merger = self.tower.merger
            hidden = self.normalize(merger.norm, x).view(-1, merger.hidden_size)
            hidden = self.project(merger.linear_fc1, hidden)
            out = self.project(merger.linear_fc2, merger.act_fn(hidden))
        else:
            out = self.tower.merger(x)
        return out.reshape(self.count, self.seqlen // 4, -1)


def image_positions(h, w, base, device):
    n = h * w
    p = torch.full((3, n + 2), base + 1, dtype=torch.long, device=device)
    p[:, 0] = base
    p[:, -1] = base + max(h, w) + 1
    p[1, 1:-1] += torch.arange(n, device=device) // w
    p[2, 1:-1] += torch.arange(n, device=device) % w
    return p


def states(cache):
    result = []
    for idx, kind in enumerate(cache.layer_types):
        if kind == "linear_attention":
            st = cache.get_gdn_state(idx)
            result.append((st.conv_state.contiguous(), st.recurrent_state))
        else:
            st = cache.get_attention_state(idx)
            result.append((st.key.transpose(1, 2), st.value.transpose(1, 2)))
    return tuple(result)


class Prefix:
    def __init__(self, weights, b, grid, text):
        self.weights, self.b = weights, b
        self.norm = exact.norm
        self.text = text
        self.images = images = 4
        self.core = core = weights.core
        dev = weights.device
        h, w = grid
        self.seg = h * w + 2
        self.img_n = self.seg * images
        self.base = images * (max(h, w) + 2)
        ids = weights.runner.new_token_ids
        self.brackets = core.embed_tokens(
            torch.tensor([ids["start_of_image"], ids["end_of_image"]], device=dev)
        )
        self.positions = [image_positions(h, w, i * (max(h, w) + 2), dev) for i in range(images)]
        if text:
            self.positions.append((self.base + torch.arange(text, device=dev)).expand(3, -1))
        self.full = self.img_n + text
        self.chunks = None
        if text >= 16 and core.embed_tokens.weight.size(1) == 4096:
            from .chunks import ChunkLayout

            self.chunks = ChunkLayout(self.seg, images, text, dev, gather=True, pack_norm=True, singleton=3)
        weights.tuner.prefix = tuple(v.shape[-1] for v in self.positions) * b
        # Every image attends within itself and to earlier images only.
        # Text sees all image slots plus its causal prefix.
        cols = torch.arange(self.full, device=dev)
        rows = cols
        stop = torch.where(rows < self.img_n, (rows // self.seg + 1) * self.seg, rows + 1)
        allowed = cols[None, :] < stop[:, None]
        self.mask = torch.zeros_like(allowed, dtype=torch.bfloat16).masked_fill_(
            ~allowed, torch.finfo(torch.bfloat16).min
        )[None, None]
        self.packed_mask = allowed
        self.native_masks = []
        self.attention_parts = []
        p = 0
        for position in self.positions:
            n = position.shape[1]
            self.native_masks.append(allowed[p : p + n, : p + n].contiguous())
            # Do not add masked key tiles to an earlier attention segment.
            if self.attention_parts and (p - 1) // 128 == (p + n - 1) // 128:
                start = self.attention_parts.pop()[0]
            else:
                start = p
            mask = self.mask[:, :, start : p + n, : p + n].repeat_interleave(4, dim=2)
            self.attention_parts.append((start, p + n, mask))
            p += n
        pos = torch.cat(self.positions, -1).unsqueeze(1).expand(3, b, -1)
        self.rope = core.rotary_emb(self.brackets.new_empty(b, self.img_n + text, 1), pos)

    def native(self, x):
        cache = self.core.create_cache()
        joined = x.squeeze(0)
        pos = torch.cat(self.positions, -1)
        n = self.img_n if self.weights.recipe.guided else self.full
        self.core._forward_all_und_official(
            joined[:n], pos[:, :n], [self.packed_mask[:n, :n].contiguous()], cache, True, True
        )
        dropped = states(cache)
        if n < self.full:
            self.core._forward_all_und_official(
                joined[n:], pos[:, n:], [self.native_masks[-1]], cache, True, True
            )
        return states(cache), dropped

    def _gdn(self, expert, x, packed):
        raw, z, beta, decay = gdn_inputs(expert, x, packed)
        data, tail = expert._causal_conv(raw.transpose(1, 2), None)
        img_tail = raw[:, self.img_n - 4 : self.img_n].transpose(1, 2).contiguous()
        out, final, img = self.chunks(data, beta, decay)
        if "late_z" in packed:
            packed["fork"].end()
        gated = exact.gathered_gate(out, z, expert.norm, self.chunks.gather)
        return packed["out"](gated), (tail.contiguous(), final), (img_tail, img)

    def __call__(self, feats, ids, *, warm_group=False):
        b, n, seg = self.b, self.images, self.seg
        left, right = (v.view(1, 1, 1, -1).expand(b, n, 1, -1) for v in self.brackets.unbind(0))
        x = torch.cat((left, feats.reshape(b, n, seg - 2, -1), right), dim=2).flatten(1, 2)
        if self.text:
            words = self.core.embed_tokens(ids)
            x = torch.cat((x, words), dim=1)
        if self.chunks is None or seg < 16:
            # Short prompts and the 4B model use the native prefix. The fused
            # prefix RMSNorm assumes 4096 channels. Small rows also change the reduction block
            # width. Retain the native per-segment normalization in that case.
            return self.native(x)
        cond, drop = [], []
        update = None
        for index, layer in enumerate(self.core.layers):
            # Three GDN layers and one full-attention layer cover all
            # projection shapes for warmup. Captures always run all layers.
            if warm_group and index == 4:
                return
            pk = self.weights.packs["und"][index]
            norm = layer.input_layernorm["und"]
            if update is not None:
                x, a = self.norm(x, norm, update=update)
            else:
                a = self.norm(x, norm)[1]
            expert = layer.token_mixer.experts["und"]
            if layer.block_type == "linear_attention":
                y, state, image = self._gdn(expert, a, pk)
                cond.append(state)
                drop.append(image)
            else:
                if index + 1 == len(self.core.layers):
                    # At the top attention layer neither the gate nor the
                    # query can reach the action expert. It reads K and V.
                    key, value = pk["kv"](a).chunk(2, -1)
                    k = exact.key_rope(key, expert, self.rope)
                    v = value.unflatten(-1, (4, 256))
                    cond.append((k, v))
                    drop.append((k[:, : self.img_n], v[:, : self.img_n]))
                    break
                q, k, v, gate = qkv(expert, a, self.rope, pk)
                cond.append((k, v))
                drop.append((k[:, : self.img_n], v[:, : self.img_n]))
                # Q arrives in [T, repeat, KV head, dim] order. Preserve
                # the native per-row mask and never materialize repeated K/V.
                outputs = []
                for start, end, mask in self.attention_parts:
                    q_ = q[:, start:end].view(b, (end - start) * 4, 4, 256)
                    z = F.scaled_dot_product_attention(
                        q_.transpose(1, 2),
                        k[:, :end].transpose(1, 2),
                        v[:, :end].transpose(1, 2),
                        attn_mask=mask,
                        dropout_p=0.0,
                        is_causal=False,
                        scale=expert.scaling,
                    )
                    outputs.append(z.transpose(1, 2).contiguous().view(b, end - start, 16, 256))
                y = torch.cat(outputs, dim=1)
                y = attn_out(y, gate, pk)
            norm = layer.post_attention_layernorm["und"]
            x, a = self.norm(x, norm, update=y)
            update = mlp(a, pk)
        return tuple(cond), tuple(drop)
