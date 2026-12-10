"""Pure-CPU unit and reproduction tests for posttrain_arithmetic."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

from posttrain_arithmetic.recipes import build_opd_command, build_rlvr_command, build_sft_command
from posttrain_arithmetic.strata import (
    cluster_bootstrap_ols,
    decompose_strata,
    estimate_pass_at_k,
    paired_bootstrap_ci,
    stratum_step_shift,
    unbiased_p_one_minus_p,
)

ROOT = Path(__file__).resolve().parents[1]


def test_stratum_accounting_identities():
    rng = np.random.default_rng(7)
    n = 200
    r1 = rng.integers(0, 2, size=n)
    t1 = rng.integers(0, 2, size=n)
    a1 = rng.integers(0, 2, size=n)

    r2 = np.clip(r1 + rng.integers(0, 2, size=n), 0, 1)
    a2 = rng.integers(0, 2, size=n)

    d1 = decompose_strata(r1, t1, a1)
    d2 = decompose_strata(r2, t1, a2)

    assert math.isclose(sum(d1.weights.values()), 1.0, abs_tol=1e-12)
    assert math.isclose(sum(d1.shares_pp.values()), d1.gain_pp, abs_tol=1e-10)
    assert math.isclose(sum(d2.shares_pp.values()), d2.gain_pp, abs_tol=1e-10)

    shift = stratum_step_shift(d1, d2)
    reconstructed = shift["weights_shift_pp"] + shift["rates_shift_pp"] + shift["interaction_pp"]
    assert math.isclose(reconstructed, shift["total_shift_pp"], abs_tol=1e-10)


def test_bootstrap_ols_and_passk():
    est, (lo, hi) = paired_bootstrap_ci([0, 0, 1, 0, 0, 1], [1, 1, 1, 1, 0, 1], n_draws=500, seed=0)
    assert est > 0 and lo <= est <= hi

    rng = np.random.default_rng(42)
    clusters = np.repeat(["L1<-L2", "L2<-L1", "L1<-L3", "L3<-L1"], 8)
    late = np.tile([0, 0, 1, 1], 8)
    margin = rng.normal(0, 5, size=32)
    gain = 5.0 - 4.0 * late + 0.5 * margin + rng.normal(0, 0.05, size=32)
    res = cluster_bootstrap_ols(gain, late, margin, clusters, n_draws=200, seed=1)
    assert abs(res["late_minus_early_pp"]["coef"] - (-4.0)) < 0.2
    assert abs(res["gain_per_margin_point"]["coef"] - 0.5) < 0.05

    assert math.isclose(estimate_pass_at_k(16, 0, 16), 0.0)
    assert math.isclose(estimate_pass_at_k(16, 1, 16), 1.0)
    assert math.isclose(estimate_pass_at_k(16, 4, 1), 0.25)
    assert math.isclose(unbiased_p_one_minus_p(16, 8), 64.0 / 240.0)


def test_structural_controls_and_arithmetic():
    torch = pytest.importorskip("torch")
    from posttrain_arithmetic.arithmetic import (
        compose_updates,
        negate_delta,
        own_direction_extension,
        project_lowrank_energy,
        sign_shuffle_delta,
        two_run_soup,
        weight_average,
    )

    torch.manual_seed(0)
    base = {"w": torch.randn(32, 32), "b": torch.randn(32)}
    own = {"w": torch.randn(32, 32) * 0.1, "b": torch.randn(32) * 0.1}
    src = {"w": torch.randn(32, 32) * 0.1, "b": torch.randn(32) * 0.1}
    recip = {k: base[k] + own[k] for k in base}

    avg = weight_average(base, recip, src)
    comp = compose_updates(base, own, src, a=0.5, b=0.5)
    for k in base:
        assert torch.allclose(avg[k], comp[k], atol=1e-6)

    soup = two_run_soup(recip, {k: base[k] + src[k] for k in base})
    for k in base:
        assert torch.allclose(soup[k], avg[k], atol=1e-6)

    proj, meta = project_lowrank_energy(src["w"], energy_threshold=0.90)
    assert meta["applicable"] and meta["retained_energy_fraction"] >= 0.90
    proj_1d, meta_1d = project_lowrank_energy(src["b"], energy_threshold=0.90)
    assert not meta_1d["applicable"] and torch.equal(proj_1d, src["b"])

    shuf = sign_shuffle_delta(src["w"], tensor_name="w", seed=123)
    assert torch.allclose(shuf.abs(), src["w"].abs())
    assert not torch.allclose(shuf, src["w"])
    assert torch.equal(negate_delta(src["w"]), -src["w"])

    ext = own_direction_extension(recip, own, src, alpha=0.5)
    step_norm = math.sqrt(sum(float((ext[k] - recip[k]).square().sum()) for k in base))
    src_norm = math.sqrt(sum(float(src[k].square().sum()) for k in base))
    assert math.isclose(step_norm, 0.5 * src_norm, rel_tol=1e-5)


def test_ties_merging():
    torch = pytest.importorskip("torch")
    from posttrain_arithmetic.ties import ties_merge_deltas, ties_merge_tensor

    u = torch.tensor([0.0, 0.1, -0.5, 2.0, -3.0, 0.01], dtype=torch.float32)
    merged = ties_merge_tensor([u, u], density=0.5)
    expected = torch.tensor([0.0, 0.0, -0.5, 2.0, -3.0, 0.0], dtype=torch.float32)
    assert torch.allclose(merged, expected)

    u1 = torch.tensor([4.0, -1.0, 0.0, 0.0], dtype=torch.float32)
    u2 = torch.tensor([-2.0, 3.0, 0.0, 0.0], dtype=torch.float32)
    m = ties_merge_tensor([u1, u2], density=0.5)
    assert torch.allclose(m, torch.tensor([4.0, 3.0, 0.0, 0.0]))

    anchor = {"w": torch.ones(4)}
    out = ties_merge_deltas(anchor, [{"w": u1}, {"w": u2}], density=0.5)
    assert torch.allclose(out["w"], torch.tensor([5.0, 4.0, 1.0, 1.0]))


def test_geometry_and_basis_projection():
    torch = pytest.importorskip("torch")
    from posttrain_arithmetic.geometry import (
        basis_coordinates,
        delta_cosine,
        effective_support,
        per_layer_cosines,
        update_summary,
    )

    torch.manual_seed(1)
    own = {"model.embed_tokens.weight": torch.randn(16, 8), "model.layers.0.proj": torch.randn(8, 8)}
    src = {"model.embed_tokens.weight": torch.randn(16, 8), "model.layers.0.proj": torch.randn(8, 8)}
    sft_diff = {"model.embed_tokens.weight": torch.randn(16, 8), "model.layers.0.proj": torch.randn(8, 8)}

    assert math.isclose(effective_support({"w": torch.ones(100)}), 1.0, abs_tol=1e-12)
    oh = torch.zeros(100)
    oh[0] = 5.0
    assert math.isclose(effective_support({"w": oh}), 0.01, abs_tol=1e-12)

    summ = update_summary(own)
    assert 0.0 < summ["embedding_share"] < 1.0
    assert math.isclose(delta_cosine(own, own), 1.0, abs_tol=1e-12)
    assert 0 in per_layer_cosines(own, src)

    y = {k: 0.7 * own[k] + 0.3 * src[k] + 0.1 * sft_diff[k] for k in own}
    coords = basis_coordinates(y, own, src, sft_diff)
    assert math.isclose(coords["a_own"], 0.7, abs_tol=1e-5)
    assert math.isclose(coords["b_source"], 0.3, abs_tol=1e-5)
    assert math.isclose(coords["c_sft_diff"], 0.1, abs_tol=1e-5)
    assert coords["residual_energy"] < 1e-10
    assert "D_transferred" in coords and "D_sum" in coords and "D_teacher" in coords


def test_opd_patches():
    torch = pytest.importorskip("torch")
    from posttrain_arithmetic.opd_patches import patch_verl_opd_module, transform_opd_advantages

    adv = torch.tensor([[-2.0, 1.5, -0.5, 3.0, -1.0, 0.2, 0.8, -0.1]], dtype=torch.float32)
    mask = torch.ones_like(adv)

    full, m_full = transform_opd_advantages(adv, mask, mode="full")
    assert torch.equal(full, adv) and m_full["kept_fraction"] == 1.0

    pos, m_pos = transform_opd_advantages(adv, mask, mode="positive")
    assert torch.all(pos >= 0) and int((pos > 0).sum()) == 4
    assert math.isclose(m_pos["kept_fraction"], 0.5)

    rand, m_rand = transform_opd_advantages(adv, mask, mode="matched_random")
    assert int((rand != 0).sum()) == 4
    assert math.isclose(m_rand["kept_fraction"], 0.5)

    class MockConfig:
        loss_scale_factor = 1.0
        global_batch_info = {"batch_num_tokens": 999}

    class MockLosses:
        @staticmethod
        def distillation_ppo_loss(config, distillation_config, model_output=None, data=None, dp_group=None, student_logits=None, data_format="thd"):
            return config.global_batch_info["batch_num_tokens"]

        @staticmethod
        def get_policy_loss_fn(name):
            def _fn(old_log_prob, log_prob, advantages, response_mask, **kwargs):
                return advantages.sum(), {}

            return _fn

    patch_verl_opd_module(MockLosses, signal_mode="positive")
    cfg = MockConfig()
    got = MockLosses.distillation_ppo_loss(
        cfg, None, data={"dp_size": 8, "batch_num_tokens": 1234, "global_batch_size": 56}
    )
    assert got == 1234
    loss_val, metrics = MockLosses.get_policy_loss_fn("vanilla")(None, None, adv, mask)
    assert math.isclose(float(loss_val), float(pos.sum()), rel_tol=1e-6)
    assert "actor/opd_signal_positive_fraction" in metrics


def test_verl_recipe_builders():
    sft = build_sft_command(base_model="Qwen/Qwen3-0.6B", train_parquet="sft.parquet", output_dir="out/sft", seed=1)
    assert "verl.trainer.fsdp_sft_trainer" in sft and "optim.lr=1e-6" in sft

    rlvr = build_rlvr_command(init_model="out/sft", train_parquet="rl.parquet", output_dir="out/rl", seed=1, domain="code")
    assert "algorithm.adv_estimator=grpo" in rlvr and "custom_reward_function.name=verl_code_reward" in rlvr

    opd = build_opd_command(student_model="out/rl", teacher_model="out/t", train_parquet="rl.parquet", output_dir="out/opd", seed=1, protocol="protocol_2", signal_mode="positive")
    assert "distillation.enabled=true" in opd and "data.train_batch_size=28" in opd


def test_reproduce_tables_and_figures_end_to_end(tmp_path: Path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import reproduce_figures
    import reproduce_tables

    tables = reproduce_tables.generate_all(ROOT / "data" / "paper_results.json", ROOT / "data" / "generality_checks.json", tmp_path / "tables")
    assert len(tables) == 9
    assert (tmp_path / "tables" / "tab_gen_margin.tex").is_file()
    t1 = (tmp_path / "tables" / "tab_main_stage.tex").read_text()
    t2 = (tmp_path / "tables" / "tab_composition.tex").read_text()
    assert r"\textbf{21.8}" in t1 and r"\textbf{21.1}" in t1
    assert r"\textbf{61.3}" in t2 and r"\textbf{57.1}" in t2

    figs = reproduce_figures.generate_all(ROOT / "data" / "paper_results.json", tmp_path / "figures")
    assert len(figs) == 7
    assert all(p.is_file() and p.stat().st_size > 1000 for p in figs)
