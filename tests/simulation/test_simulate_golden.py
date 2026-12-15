"""Golden characterization of ``run_simulation`` output.

Hashes the pedigree for a fixed seed across the mating-model and
assortative-mating branches. This is a *characterization* test: it pins what
the current code produces so that behavior-preserving refactors
(e.g. extracting ``SimulationParams`` / ``AssortmentPlan``) are provably
non-mutating. A change to any digest means simulation output moved — verify
that is intended, then regenerate the constant below.

Coverage by config:
  * ``wf``                 — Wright-Fisher path (``_mating_wf``).
  * ``standard_no_am``     — standard mating, no assortment.
  * ``standard_single_am`` — single-trait Gaussian-copula assortment, then
                             the 1-D Metropolis refinement (ADR 0032).
  * ``standard_both_am``   — both-trait 4-variate Gaussian copula + dedup + Metropolis
                             + per-gen ``R_mf`` (the most complex standard-only path).
                             Its first iteration has a duplicate couple for
                             dedup to split (issue #105).
  * ``standard_pergen``    — per-generation assort1 and E1 dicts, locking the
                             per-generation indexing (``assort*_per_gen[i]`` and
                             the ``parent_ce_gen = max(0, i-1)`` rho_w lookup).
  * ``standard_single_am_tied`` — single-trait assortment at N = 1000 and
                             ``mating_lambda`` 2.5, where dedup queries have
                             several nearest rows (8 of its 10 do). The
                             partner is the lowest tied row (issue #103);
                             the k-d tree's own tie order gave macOS and
                             Linux different pedigrees here. None of the
                             N = 200 configs has a tied query.

What is pinned (ADR 0035): every integer column and every float32 column, byte
for byte. One digest per config holds on x86-64 and ARM64, Linux and macOS:
the draws come from seeded generators, the pairing sorts are stable, the
pairing kernels compile without ``fastmath``, and dedup breaks its own ties.
That makes the test a refactoring guard on any of them; it is not a promise
for other sizes or configs. The float64
``liability{t}`` columns are left out of the digest because their last bits
follow the BLAS kernel the CPU selects. Each is checked against the sum of its
stored float32 components, and its sum and sum of squares are pinned to 1e-9.
"""

import hashlib

import numpy as np
import pytest

from simace.simulation.simulate import run_simulation

_BASE = dict(
    seed=12345,
    N=200,
    G_ped=2,
    G_sim=3,
    mating_lambda=0.8,
    p_mztwin=0.05,
    A1=0.5,
    C1=0.2,
    E1=0.3,
    A2=0.4,
    C2=0.1,
    E2=0.5,
    rA=0.3,
    rC=0.2,
    rE=0.0,
)

_CONFIGS = {
    "wf": {**_BASE, "mating_model": "wright_fisher"},
    "standard_no_am": {**_BASE, "mating_model": "standard", "assort1": 0.0, "assort2": 0.0},
    "standard_single_am": {**_BASE, "mating_model": "standard", "assort1": 0.4, "assort2": 0.0},
    "standard_both_am": {**_BASE, "mating_model": "standard", "assort1": 0.4, "assort2": 0.3},
    "standard_pergen": {
        **_BASE,
        "mating_model": "standard",
        "assort1": {0: 0.0, 2: 0.6},
        "assort2": 0.0,
        "E1": {0: 0.3, 1: 0.6, 2: 0.9},
    },
    "standard_single_am_tied": {
        **_BASE,
        "N": 1000,
        "mating_lambda": 2.5,
        "mating_model": "standard",
        "assort1": 0.4,
        "assort2": 0.0,
    },
}

# Captured from the current code (see module docstring on regeneration).
_GOLDEN = {
    "wf": "2536ceee935d69f0e5349c0482653db6cd0c9469a15e34716b64bdb3e15b0ab1",
    "standard_no_am": "4e7ac548c3bd276beb6867d55a2095874e9ddf0d41865a139c7ee804a00bcf74",
    "standard_single_am": "495ced9b16db4bae2138ca5e1f3e28df7b4e77dd79eb7756c41f185567171489",
    "standard_both_am": "2d13349cf32ebe370da17970090624e3b039738b40e6a5eb100f0052f2a60d9c",
    "standard_pergen": "d7fd26e663445916d1815f9973b1fd4116903f7e588aae7f4a3bedf23d56e7a7",
    "standard_single_am_tied": "61cfd89a8215b113dc631470717d13521f297844216e8d24bc0b3e68040be063",
}

#: The columns whose last bits vary by platform, so are checked by value, not digest.
_FLOAT64_COLUMNS = {"liability1", "liability2"}
#: Bound on ``|liability - (A + C + E)|``: the components are stored float32, so
#: their float64 sum is the liability to a few float32 ulps.
_LIABILITY_ATOL = 1e-6
#: ``(sum, sum of squares)`` of ``liability1`` and of ``liability2`` per config,
#: pinned to ``_MOMENT_ATOL``. A BLAS kernel moves a moment by about 1e-13; summing
#: the components in float32 would move it by about 1e-6, which the bound above
#: alone lets through.
_LIABILITY_MOMENTS = {
    "wf": ((11.706006066578304, 364.8899223652699), (-62.96530503852552, 421.5227074757353)),
    "standard_no_am": ((-2.079512012262608, 381.15308042045274), (3.5688576636753524, 401.8477648687562)),
    "standard_single_am": ((-18.90982990720569, 426.03786755197984), (12.635799559807772, 364.9416854144426)),
    "standard_both_am": ((-18.529236863645504, 395.9324758364938), (-16.352587480135625, 386.1242717186324)),
    "standard_pergen": ((-32.32372151830066, 557.148933852334), (-32.13432988353675, 378.08354920258364)),
    "standard_single_am_tied": ((-17.42474395486336, 2199.15445896992), (60.78007501162868, 1903.2149829981527)),
}
_MOMENT_ATOL = 1e-9


def _digest(df) -> str:
    """SHA-256 over the name and raw little-endian bytes of each integer and float32 column."""
    h = hashlib.sha256()
    for col in df.columns:
        values = np.ascontiguousarray(df[col].to_numpy())
        if values.dtype == np.float64:
            continue
        h.update(col.encode())
        h.update(values.tobytes())
    return h.hexdigest()


def _assert_golden(df, config_name: str) -> None:
    float64 = {col for col in df.columns if df[col].to_numpy().dtype == np.float64}
    assert float64 == _FLOAT64_COLUMNS, "a float64 column escapes the digest; pin it here by value"
    assert _digest(df) == _GOLDEN[config_name], (
        f"{config_name}: simulation output changed. If intended, regenerate the "
        f"_GOLDEN digest; otherwise the refactor altered behavior."
    )
    for trait in (1, 2):
        liability = df[f"liability{trait}"].to_numpy()
        components = sum(df[f"{c}{trait}"].to_numpy().astype(np.float64) for c in "ACE")
        np.testing.assert_allclose(liability, components, rtol=0, atol=_LIABILITY_ATOL)
        moments = (float(liability.sum()), float(np.square(liability).sum()))
        np.testing.assert_allclose(moments, _LIABILITY_MOMENTS[config_name][trait - 1], rtol=0, atol=_MOMENT_ATOL)


_ZERO_C_TRANSMISSION = {f"Ctm_{side}{t}": 0.0 for side in ("maternal", "paternal") for t in (1, 2)}


@pytest.mark.parametrize("config_name", ["wf", "standard_no_am", "standard_single_am"])
def test_zero_c_transmission_reproduces_the_golden_output(config_name):
    df = run_simulation(**_CONFIGS[config_name], **_ZERO_C_TRANSMISSION).pedigree
    _assert_golden(df, config_name)


@pytest.mark.parametrize("config_name", list(_CONFIGS))
def test_run_simulation_golden(config_name):
    df = run_simulation(**_CONFIGS[config_name]).pedigree
    _assert_golden(df, config_name)
