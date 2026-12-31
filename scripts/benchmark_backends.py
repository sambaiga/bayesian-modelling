"""Measure four samplers and one variational fit of one hierarchical negative binomial model.

The model is :func:`bayes.counts.pooled_count_model` with partial pooling. It is fitted by the PyMC sampler, by
nutpie, by PyMC with the NumPyro sampler, and by the same model written in plain NumPyro. A fifth backend, ``advi``,
fits the mean-field variational approximation; it has no R-hat or effective sample size, which are left empty. For each
backend the script records the wall time, the smallest effective sample size per second, the divergences, the largest
R-hat, the continuous ranked probability score of the counts of the last periods (computed with twiga from draws of the
posterior predictive), the mean width of the central 90 per cent predictive interval and the share of held-out counts
inside it. The width and the coverage show whether the approximation understates the uncertainty.

Run it on the server, one backend after another, never in parallel::

    uv run --all-extras python scripts/benchmark_backends.py --counts sales.csv --series 100 --holdout 8
    uv run --all-extras python scripts/benchmark_backends.py --simulate --series 100 --periods 120   # check the script

``sales.csv`` has the columns ``series``, ``period`` and ``count``; the first ``--series`` series by total count of the
training periods are kept. Every backend uses the same seed, draws and tuning steps, so that the table compares the
engines and not the settings.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
from twiga.core.metrics.parametric import continuous_ranked_probability_score

from bayes import counts as counting, workflow

BACKENDS = ("pymc", "nutpie", "pymc+numpyro", "numpyro", "advi")


def load_counts(path: Path, series: int, holdout: int) -> tuple[np.ndarray, np.ndarray]:
    """Counts of the busiest series, split into the training periods and the held-out periods.

    Args:
        path: Table with the columns ``series``, ``period`` and ``count``.
        series: Number of series to keep.
        holdout: Number of last periods held out.

    Returns:
        The training counts and the held-out counts, both with one column for each series.
    """
    table = pd.read_csv(path).pivot(index="period", columns="series", values="count").sort_index().fillna(0)
    training = table.iloc[:-holdout]
    keep = training.sum().nlargest(series).index
    return training[keep].to_numpy(int), table.iloc[-holdout:][keep].to_numpy(int)


def numpyro_posterior(
    training: np.ndarray, seed: int, draws: int, tune: int, chains: int, target_accept: float
) -> dict:
    """Posterior samples of the same model written in plain NumPyro.

    Args:
        training: Training counts, one column for each series.
        seed: Seed of the sampler.
        draws: Draws per chain.
        tune: Warm-up steps per chain.
        chains: Number of chains.
        target_accept: Target acceptance rate.

    Returns:
        The samples of ``mu``, ``tau``, ``offset`` and ``dispersion`` with a leading chain axis, and the number of
        divergences.
    """
    import jax
    import numpyro
    import numpyro.distributions as dist
    from numpyro.infer import MCMC, NUTS

    numpyro.set_host_device_count(chains)
    centre = float(np.log(max(training.sum() / training.size, 1e-3)))

    def model(counts):
        """The model of :func:`bayes.counts.pooled_count_model` with partial pooling, in NumPyro.

        Args:
            counts: Training counts, one column for each series.
        """
        mu = numpyro.sample("mu", dist.Normal(centre, 1.5))
        dispersion = numpyro.sample("dispersion", dist.Gamma(2.0, 0.5))
        tau = numpyro.sample("tau", dist.HalfNormal(1.0))
        with numpyro.plate("series", counts.shape[1]):
            offset = numpyro.sample("offset", dist.Normal(0.0, 1.0))
        rate = jax.numpy.exp(mu + tau * offset)
        numpyro.sample("counts", dist.NegativeBinomial2(rate[None, :], dispersion), obs=counts)

    mcmc = MCMC(
        NUTS(model, target_accept_prob=target_accept),
        num_warmup=tune,
        num_samples=draws,
        num_chains=chains,
        chain_method="parallel",
        progress_bar=False,
    )
    mcmc.run(jax.random.PRNGKey(seed), training, extra_fields=("diverging",))
    samples = mcmc.get_samples(group_by_chain=True)
    return {
        **{name: np.asarray(value) for name, value in samples.items()},
        "divergences": int(np.asarray(mcmc.get_extra_fields(group_by_chain=True)["diverging"]).sum()),
    }


def predictive_from_arrays(samples: dict, periods: int, generator: np.random.Generator) -> np.ndarray:
    """Predictive draws of counts from the samples of a plain NumPyro fit.

    Args:
        samples: Output of :func:`numpyro_posterior`.
        periods: Number of future periods.
        generator: Source of the random draws.

    Returns:
        Array with the shape ``(draws, series, periods)``.
    """
    mu = samples["mu"].reshape(-1)
    tau = samples["tau"].reshape(-1)
    offset = samples["offset"].reshape(mu.size, -1)
    dispersion = samples["dispersion"].reshape(-1)
    mean = np.exp(mu[:, None] + tau[:, None] * offset)[:, :, None] * np.ones((1, 1, periods))
    shape = dispersion[:, None, None]
    return generator.poisson(generator.gamma(shape, mean / shape))


def diagnostics(samples: dict) -> dict[str, float]:
    """Effective sample size, R-hat and divergences of a plain NumPyro fit, through ArviZ.

    Args:
        samples: Output of :func:`numpyro_posterior`.

    Returns:
        The same keys as :func:`bayes.workflow.convergence` except the energy fraction.
    """
    import arviz as az

    idata = az.from_dict({"posterior": {name: samples[name] for name in ("mu", "tau", "offset", "dispersion")}})
    table = az.summary(idata, kind="diagnostics")
    return {
        "divergences": samples["divergences"],
        "r_hat": float(table["r_hat"].max()),
        "ess_bulk": float(table["ess_bulk"].min()),
        "ess_tail": float(table["ess_tail"].min()),
    }


def run_backend(backend: str, training: np.ndarray, holdout: np.ndarray, settings: dict) -> dict[str, float | str]:
    """Fit the model with one backend and score its forecast of the held-out periods.

    Args:
        backend: One of :data:`BACKENDS`.
        training: Training counts.
        holdout: Held-out counts.
        settings: ``seed``, ``draws``, ``tune``, ``chains`` and ``target_accept``.

    Returns:
        One row of the result table.
    """
    generator = np.random.default_rng(settings["seed"])
    start = time.perf_counter()
    if backend == "numpyro":
        samples = numpyro_posterior(training, **settings)
        elapsed = time.perf_counter() - start
        report = diagnostics(samples)
        draws = predictive_from_arrays(samples, holdout.shape[0], generator)
    elif backend == "advi":
        idata = workflow.fit_variational(
            counting.pooled_count_model(training), settings["seed"], draws=settings["draws"] * settings["chains"]
        )
        elapsed = time.perf_counter() - start
        report = {"ess_bulk": float("nan"), "divergences": 0, "r_hat": float("nan")}
        draws = counting.predictive_draws(idata, holdout.shape[0], generator)
    else:
        sampler = "numpyro" if backend == "pymc+numpyro" else backend
        idata = workflow.fit(counting.pooled_count_model(training), sampler=sampler, **settings)
        elapsed = time.perf_counter() - start
        report = workflow.convergence(idata)
        draws = counting.predictive_draws(idata, holdout.shape[0], generator)
    score = float(continuous_ranked_probability_score(holdout.T, draws, axis=None))
    lower, upper = np.quantile(draws, [0.05, 0.95], axis=0)
    observed = holdout.T
    return {
        "backend": backend,
        "seconds": round(elapsed, 1),
        "ess_per_second": round(report["ess_bulk"] / elapsed, 3),
        "ess_bulk_min": round(report["ess_bulk"], 1),
        "divergences": report["divergences"],
        "r_hat_max": round(report["r_hat"], 4),
        "crps": round(score, 4),
        "interval_width": round(float((upper - lower).mean()), 4),
        "coverage_90": round(float(((observed >= lower) & (observed <= upper)).mean()), 4),
    }


def main() -> None:
    """Read the arguments, run the backends one after another and write the table."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--counts", type=Path, help="CSV with the columns series, period and count")
    parser.add_argument("--simulate", action="store_true", help="use generated counts of known truth")
    parser.add_argument("--series", type=int, default=100)
    parser.add_argument("--periods", type=int, default=120, help="periods of generated counts")
    parser.add_argument("--holdout", type=int, default=8)
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--tune", type=int, default=1000)
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--target-accept", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--backends", nargs="+", default=list(BACKENDS), choices=BACKENDS)
    parser.add_argument("--out", type=Path, default=Path("backend-measurement.csv"))
    arguments = parser.parse_args()
    if arguments.simulate == (arguments.counts is not None):
        parser.error("give either --counts or --simulate")
    if arguments.simulate:
        data, _ = counting.simulate_counts(arguments.series, arguments.periods, np.random.default_rng(arguments.seed))
        training, holdout = data[: -arguments.holdout], data[-arguments.holdout :]
    else:
        training, holdout = load_counts(arguments.counts, arguments.series, arguments.holdout)
    settings = {
        "seed": arguments.seed,
        "draws": arguments.draws,
        "tune": arguments.tune,
        "chains": arguments.chains,
        "target_accept": arguments.target_accept,
    }
    rows = []
    for backend in arguments.backends:
        rows.append(run_backend(backend, training, holdout, settings))
        pd.DataFrame(rows).to_csv(arguments.out, index=False)
        print(rows[-1])


if __name__ == "__main__":
    main()
