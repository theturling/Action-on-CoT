"""Outcome-only scoring and group baselines for future verified simulator rollouts."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Outcome:
    success: bool
    fell: bool = False
    forbidden_contact: bool = False
    ignored_stop: bool = False
    dropped: bool = False
    elapsed_fraction: float = 0.0
    missed_fraction: float = 0.0


def reward(x: Outcome):
    """Hand-set initial coefficients. Neither labels nor scores enter the prompt."""
    if not (0 <= x.elapsed_fraction <= 1 and 0 <= x.missed_fraction <= 1):
        raise ValueError("fractions outside [0,1]")
    if x.ignored_stop or x.fell or x.forbidden_contact:
        return -2.0
    return (
        float(x.success)
        - 0.5 * x.dropped
        - 0.1 * x.elapsed_fraction
        - 0.2 * x.missed_fraction
    )


def rloo(logp, reference, consumed, outcomes, kl_weight=0.02):
    """One group of independent on-policy trials from the same reset.

    logp: [trials, events], sum of token log probabilities per atomic event.
    consumed includes preview reads and excludes superseded, unobserved proposals.
    Policy and reference must score the same sampled prefixes. One gradient update.
    """
    if logp.ndim != 2 or logp.shape != reference.shape or logp.shape != consumed.shape:
        raise ValueError("event alignment")
    n = len(outcomes)
    if n != len(logp) or n < 2:
        raise ValueError("need a group of at least two")
    if consumed.dtype != torch.bool or not consumed.any(1).all():
        raise ValueError("uncredited rollout")
    scores = logp.new_tensor([reward(x) for x in outcomes])
    # Sampled log-ratio shapes the return, including its own score-function gradient.
    masked = logp.masked_fill(~consumed, 0)
    kl = ((logp.detach() - reference.detach()).masked_fill(~consumed, 0)).sum(1)
    returns = scores - kl_weight * kl
    advantage = returns - (returns.sum() - returns) / (n - 1)
    return -(advantage * masked.sum(1)).mean(), scores
