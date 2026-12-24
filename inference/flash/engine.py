"""Bounded single-request CUDA graphs for the compact four-view action layout."""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from functools import lru_cache

import numpy as np
import torch
from PIL import Image

from modeling.uam_qwen35.sequence import prompt_token_ids
from .core import Graph, Weights
from .prefix import Prefix, Vision
from .projection import projected_runner
from .resize import Bicubic
from .sampler import Sampler
from .submission import Submission


def copy_image(job):
    image, size, dest = job
    if size and image.size != size:
        image = image.resize(size, Image.Resampling.BICUBIC)
    np.copyto(dest, np.asarray(image))


class Plan:
    """One layout. Refill all input buffers, including noise, before every launch."""

    def __init__(self, engine, recipe, grid, text, source):
        w = self.weights = copy(engine.weights)
        w.recipe = recipe
        w.wrists = recipe.calibrated
        self.pool = engine.pool
        self.stream = engine.stream
        self.grid = grid
        h, width = grid
        self.size = width * 32, h * 32
        self.buffers = []

        def buffer(shape, dtype):
            cpu = torch.empty(shape, dtype=dtype, pin_memory=True)
            gpu = torch.empty_like(cpu, device=w.device)
            self.buffers.append((cpu, gpu))
            return cpu.numpy(), gpu

        self.resize = Bicubic(source, self.size, w.device) if source and source != self.size else None
        sw, sh = source or self.size
        self.pixels, self.rgb = buffer((1, 4, sh, sw, 3), torch.uint8)
        self.tokens, self.ids = buffer((1, text), torch.long)
        self.lens, self.lengths = buffer((1,), torch.long)
        self.numbers, self.cond = buffer((1, 6 + w.pro + 26 * w.wrists + w.dim), torch.float32)
        self.eps, self.noise = buffer((1, 50, w.dim), torch.float32)
        self.host = torch.empty((1, 50, w.dim), dtype=torch.float32, pin_memory=True)
        self.sampler = Sampler(w, 4 * (max(h, width) + 2), 4 * (h * width + 2), text)
        self.submission = None

    def stage(self, item, ids):
        jobs = [
            (item["images_by_name"][f"vit_{i}"], None if self.resize else self.size, self.pixels[0, i])
            for i in range(4)
        ]
        list(self.pool.map(copy_image, jobs))
        self.tokens[0] = ids
        self.lens[0] = len(ids)
        row = self.numbers[0]
        row[:4] = item["intrinsic"]
        row[4:24] = item["proprio"]
        end = 24
        for field, width in (("wrist_extrinsic", 9), ("wrist_intrinsic", 4)) if self.weights.wrists else ():
            for side in ("right", "left"):
                row[end : end + width] = item[field][side]
                end += width
        row[end] = item["cfg_text_scale"]
        row[end + 1] = 0.0
        row[end + 2 :] = item["action_dim_mask"]
        self.eps[0] = item["action_noise"].numpy()

    def capture(self):
        for cpu, gpu in self.buffers:
            gpu.copy_(cpu, non_blocking=True)
        w = self.weights
        joint = self.grid == (7, 9)
        self.vision = Vision(w, 4 if joint else 1, self.grid)

        def encode():
            pixels = self.rgb.flatten(0, 1)
            if self.resize:
                pixels = self.resize(pixels)
            if joint:
                return self.vision(pixels)
            return torch.cat([self.vision(x[None]) for x in pixels.unbind(0)])

        self.vision_graph = Graph(encode, self.stream, keep=True, pool=w.pools["vision"])
        self.prefix = Prefix(w, 1, self.grid, self.tokens.shape[1])

        def prefix(warm_group=False):
            return self.prefix(self.vision_graph.out, self.ids, warm_group=warm_group)

        self.prefix_graph = Graph(
            prefix, self.stream, keep=True, warmup=lambda: prefix(True), pool=w.pools["prefix"]
        )
        self.sample_graph = self.sampler.capture(
            self.prefix_graph.out, self.lengths, self.cond, self.noise, self.stream
        )
        graphs = (self.vision_graph, self.prefix_graph, *self.sample_graph.children)
        self.submission = Submission(self.buffers, graphs, self.sample_graph.out, self.host)

    def close(self):
        if self.submission is not None:
            self.submission.close()


class Engine:
    def __init__(self, runner, max_plans=4):
        self.runner = projected_runner(runner)
        self.weights = Weights(self.runner)
        self.stream = torch.cuda.Stream(device=self.weights.device)
        self.pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="versal-rgb")
        self.plans = OrderedDict()
        self.max_plans = max_plans
        self.captures = 0
        self.tokenize = lru_cache(maxsize=256)(self._tokenize)

    def _tokenize(self, text):
        t = self.runner.tokenizer
        return prompt_token_ids(t, self.runner.new_token_ids, t.encode(text, add_special_tokens=False))

    def predict(self, item, recipe, grid, source, capture_scope):
        ids = self.tokenize(item["text"])
        key = (recipe, grid, len(ids), source)
        if key not in self.plans:
            if len(self.plans) >= self.max_plans:
                self.plans.popitem(last=False)[1].close()
            plan = Plan(self, *key)
            plan.stage(item, ids)
            with capture_scope():
                plan.capture()
            self.plans[key] = plan
            self.captures += 1
        else:
            plan = self.plans[key]
            self.plans.move_to_end(key)
            plan.stage(item, ids)
        plan.submission.replay()
        return plan.host[0].clone()

    def close(self):
        for plan in self.plans.values():
            plan.close()
        self.plans.clear()
        self.pool.shutdown(wait=True)
        self.tokenize.cache_clear()
        self.weights.tuner.close()
