"""Training-only time/noise sampling across repeated action branches."""
import torch


ACTION_REPEAT_SAMPLING_MODES = ("iid", "stratified", "antithetic", "combined")


def validate_action_repeat_sampling(mode, repeats, flow_sampling=None):
    if mode not in ACTION_REPEAT_SAMPLING_MODES:
        raise ValueError(f"Unknown action_repeat_sampling={mode!r}; choose {ACTION_REPEAT_SAMPLING_MODES}")
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError("action_noise_repeats must be a positive integer")
    # K=1 retains the existing single-branch path.
    if repeats == 1 or flow_sampling == "no_flowmatching":
        return
    if mode in ("antithetic", "combined") and repeats % 2:
        raise ValueError(f"action_repeat_sampling={mode} requires even action_noise_repeats (or K=1)")
    if mode in ("stratified", "combined") and flow_sampling not in (None, "beta"):
        raise ValueError(f"action_repeat_sampling={mode} requires action_flow_sampling=beta; use iid for other time distributions")


def _stratified_times_and_order(chunks, repeats, sampler):
    if (sampler.action_flow_sampling != "beta" or
            sampler.flow_alpha != 1.5 or sampler.flow_beta != 1):
        raise ValueError("Stratified action repeats require the existing Beta(1.5, 1) sampler")
    # Preserve the legacy main RNG stream, including its dropout/WM draws.
    # Scope the extra RNG to this sampler, rather than sharing module-global state.
    generator = getattr(sampler, "_action_repeat_generator", None)
    if generator is None:
        generator = torch.Generator(device="cpu")
        generator.manual_seed((torch.initial_seed() + 941083) % (1 << 64))
        sampler._action_repeat_generator = generator
    uniform = (torch.arange(repeats)[None, :] +
               torch.rand((chunks, repeats), generator=generator)) / repeats
    times = sampler.flow_sig_min + sampler.flow_t_max * uniform.pow(1 / 1.5)
    order = torch.rand((chunks, repeats), generator=generator).argsort(dim=1)
    return times.gather(1, order), order


def apply_action_repeat_sampling(layout, branch, starts, rows, times, sampled, noise, sampler, mode):
    """Transform already-drawn legacy samples without advancing the main RNG.

    A stratifies each chunk's K times in Beta CDF space. B pairs +epsilon and
    -epsilon across repeats. Combined pairs adjacent CDF bins before their
    joint shuffle. Clean condition rows retain the legacy time/noise values.
    """
    validate_action_repeat_sampling(mode, layout.repeats, sampler.action_flow_sampling)
    if mode == "iid" or layout.repeats == 1:
        return sampled, noise
    repeats = layout.repeats
    use = (branch >= 0) & (sampler.process_timestep(times)[rows] > 0)
    order = None
    if mode in ("stratified", "combined"):
        draws, order = _stratified_times_and_order(int(starts[-1]) + 1, repeats, sampler)
        sampled[use] = draws.to(times.device)[starts[rows[use]], branch[use]]
    if mode in ("antithetic", "combined"):
        # Locate the same original action row in each repeated branch.
        lookup = rows.new_full((repeats, times.numel()), -1)
        valid = branch >= 0
        lookup[branch[valid], rows[valid]] = valid.nonzero().flatten()
        ordinal = (branch[use] if order is None else
                   order.to(times.device)[starts[rows[use]], branch[use]])
        source_branch = 2 * torch.div(ordinal, 2, rounding_mode="floor")
        source = lookup[source_branch, rows[use]]
        if (source < 0).any():
            raise ValueError("Incomplete repeated action chunk")
        sign = torch.where(ordinal % 2 == 0, 1., -1.).to(noise.dtype)
        paired = noise.clone()
        paired[use] = noise[source] * sign[:, None]
        noise = paired
    return sampled, noise
