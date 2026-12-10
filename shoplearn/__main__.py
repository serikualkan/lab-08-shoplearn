"""Command-line application for Lab 08."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

import lab08_core as core
from .learners import bellman_backup, epsilon_greedy, q_update

GAMMA = 0.95
FORMAT = "shoplearn-checkpoint"
VERSION = 1


class UserError(Exception):
    """An expected, user-facing input or checkpoint error."""


def _positive_int(value: str) -> int:
    try:
        result = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if result < 0:
        raise argparse.ArgumentTypeError("must be at least 0")
    return result


def _days(value: str) -> int:
    result = _positive_int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return result


def _alpha(value: str) -> float:
    try:
        result = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a number") from exc
    if not math.isfinite(result) or not 0.0 < result <= 1.0:
        raise argparse.ArgumentTypeError("must be in (0, 1]")
    return result


def _half_life(value: str) -> float:
    try:
        result = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive number or inf") from exc
    if math.isnan(result) or result <= 0:
        raise argparse.ArgumentTypeError("must be greater than 0")
    return result


def _epsilon(value: str) -> float:
    try:
        result = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a number") from exc
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise argparse.ArgumentTypeError("must be in [0, 1]")
    return result


def _params(fee: int) -> core.ShopParams:
    return core.ShopParams(order_fixed_cost=fee)


def _json_half_life(value: float) -> float | str:
    return "inf" if math.isinf(value) else value


def _from_json_half_life(value: Any) -> float:
    if value == "inf":
        return math.inf
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise UserError("checkpoint has an invalid half-life")
    result = float(value)
    if math.isnan(result) or result <= 0:
        raise UserError("checkpoint has an invalid half-life")
    return result


def _atomic_json(path: str, payload: dict[str, Any]) -> None:
    destination = Path(path)
    parent = destination.parent if str(destination.parent) else Path(".")
    if not parent.exists() or not parent.is_dir():
        raise UserError(f"output directory does not exist: {parent}")
    temp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=parent,
                                         prefix=f".{destination.name}.", suffix=".tmp",
                                         delete=False) as handle:
            temp_name = handle.name
            json.dump(payload, handle, allow_nan=False, separators=(",", ":"))
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, destination)
    except (OSError, TypeError, ValueError) as exc:
        if temp_name:
            try:
                os.unlink(temp_name)
            except OSError:
                pass
        raise UserError(f"could not write checkpoint: {exc}") from exc


def _q_to_json(q: np.ndarray, mask: np.ndarray) -> list[list[float | None]]:
    return [[float(q[s, a]) if mask[s, a] else None for a in range(q.shape[1])]
            for s in range(q.shape[0])]


def _load_checkpoint(path: str) -> dict[str, Any]:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except FileNotFoundError as exc:
        raise UserError(f"checkpoint not found: {path}") from exc
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise UserError(f"checkpoint is damaged or unreadable: {path}") from exc
    if not isinstance(data, dict):
        raise UserError("checkpoint must contain a JSON object")
    if data.get("format") != FORMAT or data.get("version") != VERSION:
        raise UserError("unsupported checkpoint format or version")
    required = {"fee", "seed", "days_trained", "alpha", "half_life", "epsilon",
                "q", "visits", "env_state", "agent_rng_state"}
    if not required.issubset(data):
        raise UserError("checkpoint is missing required data")
    try:
        for key in ("fee", "seed", "days_trained"):
            if isinstance(data[key], bool) or not isinstance(data[key], int) or data[key] < 0:
                raise ValueError(f"invalid {key}")
        if data["days_trained"] < 1:
            raise ValueError("invalid days_trained")
        if not 0.0 < float(data["alpha"]) <= 1.0:
            raise ValueError("invalid alpha")
        if not 0.0 <= float(data["epsilon"]) <= 1.0:
            raise ValueError("invalid epsilon")
        data["half_life_value"] = _from_json_half_life(data["half_life"])
        params = _params(data["fee"])
        mask = core.legal_mask(params)
        q_raw = np.asarray(data["q"], dtype=object)
        visits = np.asarray(data["visits"], dtype=float)
        if q_raw.shape != mask.shape or visits.shape != mask.shape:
            raise ValueError("wrong Q/visit table shape")
        q = np.zeros(mask.shape, dtype=float)
        q[~mask] = -np.inf
        for s, a in zip(*np.where(mask)):
            value = q_raw[s, a]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError("invalid legal Q value")
            q[s, a] = float(value)
        if not np.isneginf(visits[~mask]).all() and not np.all(visits[~mask] == 0):
            raise ValueError("invalid illegal-action visit counts")
        if not np.isfinite(visits[mask]).all() or (visits[mask] < 0).any():
            raise ValueError("invalid visit counts")
        env = core.InventoryEnv(params)
        env.set_state(data["env_state"])
        agent_rng = np.random.default_rng(0)
        agent_rng.bit_generator.state = data["agent_rng_state"]
    except UserError:
        raise
    except (KeyError, TypeError, ValueError, OverflowError, IndexError) as exc:
        raise UserError(f"checkpoint contains invalid data: {exc}") from exc
    data["q_array"] = q
    data["visits_array"] = visits
    data["env_object"] = env
    data["agent_rng_object"] = agent_rng
    return data


def _train(args: argparse.Namespace) -> None:
    if args.resume:
        saved = _load_checkpoint(args.resume)
        for name, supplied in (("alpha", args.alpha), ("half-life", args.half_life),
                               ("epsilon", args.epsilon)):
            key = "half_life_value" if name == "half-life" else name
            if supplied is not None and supplied != saved[key]:
                raise UserError(f"--{name} does not match checkpoint")
        if args.fee != saved["fee"]:
            raise UserError("--fee does not match checkpoint")
        if args.seed != saved["seed"]:
            raise UserError("--seed does not match checkpoint")
        alpha = float(saved["alpha"])
        half_life = float(saved["half_life_value"])
        epsilon = float(saved["epsilon"])
        q = saved["q_array"]
        visits = saved["visits_array"]
        env = saved["env_object"]
        agent_rng = saved["agent_rng_object"]
        total_days = saved["days_trained"]
    else:
        alpha = 0.5 if args.alpha is None else args.alpha
        half_life = 50.0 if args.half_life is None else args.half_life
        epsilon = 0.2 if args.epsilon is None else args.epsilon
        params = _params(args.fee)
        mask = core.legal_mask(params)
        q = np.zeros(mask.shape, dtype=float)
        q[~mask] = -np.inf
        visits = np.zeros(mask.shape, dtype=float)
        env_seed, agent_seed = np.random.SeedSequence(args.seed).spawn(2)
        agent_rng = np.random.default_rng(agent_seed)
        env = core.InventoryEnv(params)
        env.reset(seed=env_seed)
        total_days = 0

    params = _params(args.fee)
    mask = core.legal_mask(params)
    for _ in range(args.days):
        state = env.get_state()["stock"]
        action = int(epsilon_greedy(q, state, epsilon, mask, agent_rng))
        next_state, reward, terminated, truncated, _ = env.step(action)
        step_alpha = alpha / (1.0 + visits[state, action] / half_life)
        visits[state, action] += 1.0
        q_update(q, state, action, reward, next_state, step_alpha, GAMMA, mask)
        if terminated or truncated:
            env.reset()
    payload = {
        "format": FORMAT, "version": VERSION, "fee": args.fee, "seed": args.seed,
        "days_trained": total_days + args.days, "alpha": alpha,
        "half_life": _json_half_life(half_life), "epsilon": epsilon,
        "q": _q_to_json(q, mask), "visits": visits.tolist(),
        "env_state": env.get_state(), "agent_rng_state": agent_rng.bit_generator.state,
    }
    _atomic_json(args.out, payload)


def _evaluate(path: str) -> None:
    saved = _load_checkpoint(path)
    params = _params(saved["fee"])
    q = saved["q_array"]
    mask = core.legal_mask(params)
    policy = core.greedy_policy(q, mask, "Q-learning")
    score = core.score_policy(params, policy, GAMMA)
    optimum = core.run_value_iteration(params, GAMMA, bellman_backup).score
    digest = hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()
    result = {
        "days_trained": saved["days_trained"], "fee": saved["fee"], "seed": saved["seed"],
        "score": score, "optimum": optimum, "regret": optimum - score,
        "policy": policy.probs.argmax(axis=1).astype(int).tolist(), "q_sha256": digest,
    }
    print(json.dumps(result, separators=(",", ":"), allow_nan=False))


def _compare(args: argparse.Namespace) -> None:
    params = _params(args.fee)
    comparison = core.compare_strategies(
        params, GAMMA, backup=bellman_backup, choose_action=epsilon_greedy,
        update=q_update, q_steps=args.days, seeds=tuple(range(args.n_seeds)),
    )
    print(json.dumps({"fee": args.fee, "days": args.days, "n_seeds": args.n_seeds,
                      "optimum": comparison.optimum, "routes": comparison.rows()},
                     separators=(",", ":"), allow_nan=False))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m shoplearn",
                                     description="Train and evaluate the inventory Q-learning agent.")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="train or resume a Q-learning agent")
    train.add_argument("--fee", type=_positive_int, required=True)
    train.add_argument("--days", type=_days, required=True)
    train.add_argument("--seed", type=_positive_int, required=True)
    train.add_argument("--out", required=True)
    train.add_argument("--resume")
    train.add_argument("--alpha", type=_alpha)
    train.add_argument("--half-life", type=_half_life)
    train.add_argument("--epsilon", type=_epsilon)
    train.set_defaults(func=_train)

    evaluate = commands.add_parser("evaluate", help="evaluate a saved checkpoint")
    evaluate.add_argument("file")
    evaluate.set_defaults(func=lambda a: _evaluate(a.file))

    compare = commands.add_parser("compare", help="compare the three Lab 07 strategies")
    compare.add_argument("--fee", type=_positive_int, required=True)
    compare.add_argument("--days", type=_days, required=True)
    compare.add_argument("--n-seeds", type=_days, required=True)
    compare.set_defaults(func=_compare)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
        if args.command == "compare" and args.n_seeds < 2:
            raise UserError("--n-seeds must be at least 2")
        args.func(args)
        return 0
    except UserError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
