"""Parallelize independent registered graph fits; each still uses all 500 trials."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed

from graphs import fit_graph
from run_graphs import altered, sequences
from runtime import CFG, OUT, TRAIN, json_write, table


def one(job):
    kind, pair, value, seed = job
    seq = sequences(TRAIN, pair)
    bins, lag = 20, 10
    kwargs = {}
    if kind == "tau":
        key = f"Q1_{pair}_tau{value:.2f}"
        lag = round(value * 100)
    elif kind in ("shuffle", "shift"):
        key = f"Q1_{pair}_{kind}{value:02}"
        seq = altered(seq, kind, seed)
    elif kind == "shift_control":
        key = f"Q1_{pair}_shift_matched_control"
        seq = altered(seq, kind, seed)
    elif kind == "seed":
        key = f"Q1_{pair}_seed{seed}"
    elif kind == "raw":
        key = f"Q1_{pair}_no_filter"
        seq = sequences(TRAIN, pair, raw=True)
    else:
        if kind == "fraction":
            kwargs["fraction"] = value
            key = f"Q3_{pair}_amount{value}_{seed}"
        elif kind in ("close", "matched_close"):
            kwargs["close"] = value
            key = f"Q3_{pair}_{kind}{value}"
        else:
            kwargs["bins"] = bins = value
            key = f"Q3_{pair}_grid{value}"
        seq = altered(seq, kind, seed, **kwargs)
    _, result = fit_graph(key, seq, n_states=bins**3, lag=lag, seed=seed)
    return {**result, "condition": kind, "pair_type": pair, "value": value, "split": "training"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=["nulls", "null_controls", "fragmentation", "remaining_baseline"],
        required=True,
    )
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--only-pair", choices=["FM", "MM"])
    parser.add_argument("--only-kind", choices=["shuffle", "shift"])
    parser.add_argument("--min-replicate", type=int, default=0)
    args = parser.parse_args()
    jobs = []
    for pair in ("FM", "MM"):
        if args.stage == "null_controls":
            jobs += [("shift_control", pair, 0, 20261114)]
        elif args.stage == "nulls":
            jobs += [
                (kind, pair, rep, 20261214 + rep)
                for kind in ("shuffle", "shift")
                for rep in range(19)
            ]
        elif args.stage == "fragmentation":
            jobs += [
                ("fraction", pair, f, seed)
                for f in CFG["fragmentation"]["sample_fractions"]
                for seed in CFG["fragmentation"]["sampling_seeds"]
            ]
            jobs += [
                (kind, pair, close, 20261114)
                for close in (20, 40)
                for kind in ("close", "matched_close")
            ]
            jobs += [("grid", pair, bins, 20261114) for bins in (5, 10, 20)]
        else:
            jobs += [("tau", pair, tau, 20261114) for tau in CFG["paper"]["lag_sweep_s"]]
            jobs += [("seed", pair, 0.1, seed) for seed in (20261115, 20261116)]
            jobs += [("raw", pair, 0.1, 20261114)]
    jobs = [
        job
        for job in jobs
        if (args.only_pair is None or job[1] == args.only_pair)
        and (args.only_kind is None or job[0] == args.only_kind)
        and (args.stage != "nulls" or job[2] >= args.min_replicate)
    ]
    suffix = "".join("_" + value for value in (args.only_pair, args.only_kind) if value)
    if args.min_replicate:
        suffix += f"_from{args.min_replicate}"
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(one, job): job for job in jobs}
        for future in as_completed(futures):
            rows.append(future.result())
            table("parallel_graphs_" + args.stage + suffix, rows)
            print("Completed", len(rows), "/", len(jobs), args.stage, flush=True)
    json_write(OUT / "results" / f"graphs_{args.stage}{suffix}_complete.json", {"complete": True})
