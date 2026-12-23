"""Stream safetensor parameters with a complete destination/shape audit."""
import json
from pathlib import Path

import torch
from safetensors import safe_open


@torch.no_grad()
def load_component(module, path, map_key, required):
    path = Path(path)
    index = path / "model.safetensors.index.json"
    files = (sorted(set(json.loads(index.read_text())["weight_map"].values()))
             if index.exists() else ["model.safetensors"])
    destinations = module.state_dict()
    seen = set()
    for filename in files:
        with safe_open(str(path / filename), framework="pt", device="cpu") as stream:
            for source in stream.keys():
                target = map_key(source)
                if target is None:
                    continue
                if target not in destinations:
                    raise RuntimeError(f"Unrecognized pretrained parameter: {source} -> {target}")
                tensor = stream.get_tensor(source)
                if tensor.shape != destinations[target].shape:
                    raise RuntimeError(f"Shape mismatch loading {source}: {tensor.shape} != {destinations[target].shape}")
                if target in seen:
                    raise RuntimeError(f"Duplicate pretrained destination: {target}")
                destinations[target].copy_(tensor)
                seen.add(target)
    missing = set(required) - seen
    if missing:
        raise RuntimeError(f"Incomplete pretrained checkpoint: {sorted(missing)[:20]}")
    return {"loaded": len(seen), "required": len(required), "missing": []}
