#!/usr/bin/env python3
# ruff: noqa: E402  (переменные потоков задаются до импорта numpy/scipy)
# Пересчёт минимума отметок T-2.3 (must 7). Seed 20261024.
# Пишет calc_out.txt рядом с собой и дублирует текст в stdout.
# Потоков не больше 4. Сеть, стенд, прод и GPU не используются.

import os

for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_k] = "4"

import sys
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import binom, chi2, norm, t as student_t

scipy_version = scipy.__version__

SEED = 20261024
N_REP_MAIN = 20000
N_REP_SEARCH = 10000
N_REP_CEILING = 50000
N_REP_CONFIRM = 40000
ALPHA = 0.05

OUT_PATH = Path(__file__).resolve().parent / "calc_out.txt"

# Расхождения — как у MLR (ревью Q6): Δ = p10 − p01.
SCEN_ALT = (
    ("d20", 0.25, 0.05),
    ("d15", 0.25, 0.10),
)
# Нуль с той же массой дискордантных пар, что у альтернативы.
SCEN_NULL = (
    ("null20", 0.15, 0.15),
    ("null15", 0.175, 0.175),
)

NS_MAIN = (50, 80, 100, 150)
NS_SEARCH = (
    50, 80, 100, 120, 150, 200, 250, 300, 400, 500,
    750, 1000, 1500, 2000, 3000, 5000, 8000,
)
KS = (5, 6)
KS_CEILING = tuple(range(5, 41))
ICCS_MAIN = (0.0, 0.05, 0.10)
ICCS_SEARCH = (0.05, 0.10)
ALLOCS = ("uniform", "worst35")


def cluster_sizes(n, k, mode):
    """Целые размеры кластеров, сумма = n.

    uniform — поровну, остаток первым кластерам.
    worst35 — одна запись floor(0,35·n) (максимум при доле ≤ 35 %), остальные поровну.
    """
    n = int(n)
    k = int(k)
    if mode == "uniform":
        base, rem = divmod(n, k)
        sizes = [base + 1] * rem + [base] * (k - rem)
    elif mode == "worst35":
        big = int(np.floor(0.35 * n + 1e-12))
        rest = n - big
        base, rem = divmod(rest, k - 1)
        others = [base + 1] * rem + [base] * (k - 1 - rem)
        sizes = [big] + others
    else:
        raise ValueError(mode)
    if sum(sizes) != n or min(sizes) < 1:
        raise RuntimeError(f"плохие размеры {sizes} n={n} K={k} {mode}")
    if max(sizes) / float(n) > 0.35 + 1e-9:
        raise RuntimeError(f"доля > 35 %: {sizes}")
    return np.asarray(sizes, dtype=np.int64)


def mbar_w(sizes):
    m = np.asarray(sizes, dtype=np.float64)
    return float(np.sum(m * m) / np.sum(m))


def deff(mbar, icc):
    return 1.0 + (mbar - 1.0) * float(icc)


def half_width(p, n_eff, crit):
    return float(crit * np.sqrt(p * (1.0 - p) / n_eff))


def asymp_power(n, p10, p01, continuity=False):
    """Асимптотическая мощность обычного Мак-Немара, двусторонний α = 0,05.

    S = n10 − n01, E[S] = n·Δ, sd(S) = sqrt(n·(π_d − Δ²)), π_d = p10 + p01.
    Отвержение, когда |S| > z·sqrt(n·π_d) (знаменатель b+c заменён ожиданием n·π_d).
    Поправка Эдвардса сдвигает порог на одну пару: |S| − 1, то есть s = 1/n
    в шкале доли. z_β = ((Δ − s)·sqrt(n) − z·sqrt(π_d)) / sqrt(π_d − Δ²).
    Мощность = Φ(z_β) + Φ( (−z·sqrt(π_d) − (Δ − s)·sqrt(n)) / sqrt(π_d − Δ²) ).
    """
    z = float(norm.ppf(1.0 - ALPHA / 2.0))
    pi = float(p10 + p01)
    delta = float(p10 - p01)
    var = pi - delta * delta
    shift = (1.0 / n) if continuity else 0.0
    den = np.sqrt(var)
    signal = (delta - shift) * np.sqrt(n)
    z_beta = (signal - z * np.sqrt(pi)) / den
    z_lo = (-z * np.sqrt(pi) - signal) / den
    return float(norm.cdf(z_beta) + norm.cdf(z_lo))


def draw_bc(rng, sizes, p10, p01, icc, n_rep):
    """Числа пар типа 10 и 01 по кластерам.

    ICC > 0: (p10, p01, p_прочие) ~ Dirichlet(μ·(1/ICC − 1)).
    Тогда ICC индикатора каждой категории равен 1/(α₀+1) = заданному ICC.
    Пары внутри кластера условно независимы (мультиномиальные).
    ICC = 0: вероятности постоянны — обычная схема Мак-Немара.
    """
    sizes = np.asarray(sizes, dtype=np.int64)
    k = int(sizes.shape[0])
    b = np.empty((n_rep, k), dtype=np.int32)
    c = np.empty((n_rep, k), dtype=np.int32)
    if float(icc) == 0.0:
        probs = np.array([p10, p01, 1.0 - p10 - p01], dtype=np.float64)
        for j in range(k):
            counts = rng.multinomial(int(sizes[j]), probs, size=n_rep)
            b[:, j] = counts[:, 0]
            c[:, j] = counts[:, 1]
        return b, c
    a0 = 1.0 / float(icc) - 1.0
    alpha = np.array(
        [p10 * a0, p01 * a0, (1.0 - p10 - p01) * a0],
        dtype=np.float64,
    )
    p = rng.dirichlet(alpha, size=(n_rep, k))
    for j in range(k):
        counts = rng.multinomial(int(sizes[j]), p[:, j, :])
        b[:, j] = counts[:, 0]
        c[:, j] = counts[:, 1]
    return b, c


def _gt_se(estimate, se2, crit):
    stat = np.zeros(estimate.shape[0], dtype=np.float64)
    ok = se2 > 0.0
    se = np.zeros(estimate.shape[0], dtype=np.float64)
    np.sqrt(se2, out=se, where=ok)
    np.divide(np.abs(estimate), se, out=stat, where=ok)
    stat = np.where((~ok) & (estimate != 0.0), np.inf, stat)
    return stat > crit


def _mcnemar_flags(b, c, with_exact=False):
    bt = b.sum(axis=1).astype(np.float64)
    ct = c.sum(axis=1).astype(np.float64)
    diff = np.abs(bt - ct)
    disc = bt + ct
    chi_crit = float(chi2.ppf(1.0 - ALPHA, 1))
    stat = np.zeros_like(diff)
    np.divide(diff * diff, disc, out=stat, where=disc > 0.0)
    diff_cc = np.maximum(diff - 1.0, 0.0)
    stat_cc = np.zeros_like(diff)
    np.divide(diff_cc * diff_cc, disc, out=stat_cc, where=disc > 0.0)
    rej_ex = None
    if with_exact:
        nd = (bt + ct).astype(np.int64)
        kmin = np.minimum(bt, ct).astype(np.int64)
        pval = binom.cdf(kmin, nd, 0.5) * 2.0
        pval = np.where(nd == 0, 1.0, np.minimum(pval, 1.0))
        rej_ex = pval < ALPHA
    return stat > chi_crit, stat_cc > chi_crit, rej_ex


def rejection_rates(b, c, sizes):
    """Доли отвержений на одной и той же матрице пар. K ≥ 2.

    wald_cr1_t — парный t по пулу. Δ̂ = Σ d_k / n, d_k = n10_k − n01_k,
    se² = K/(K−1) · Σ [(m_k/n)·(Δ̂_k − Δ̂)]², порог t(K−1, 0,975).
    wald_cr1_z — то же se, порог z. wald_cr0_t — se без множителя K/(K−1).
    t_unw — невзвешенный одновыборочный t по Δ̂_k (каждая запись — один голос).
    durkalski — χ² = (Σ d_k)² / Σ d_k², порог χ²_1 (Durkalski et al. 2003).
    mcnemar — обычный χ² без поправки на непрерывность.
    mcnemar_cc — (|b−c|−1)² / (b+c).
    exact — удвоенный нижний хвост Binomial(n10 | n10+n01, 1/2).
    both — одновременно wald_cr1_t и durkalski.
    """
    m = np.asarray(sizes, dtype=np.float64)
    n = float(m.sum())
    k = int(m.shape[0])
    if k < 2:
        raise RuntimeError("кластерные тесты требуют K ≥ 2")
    t_crit = float(student_t.ppf(1.0 - ALPHA / 2.0, k - 1))
    z_crit = float(norm.ppf(1.0 - ALPHA / 2.0))
    chi_crit = float(chi2.ppf(1.0 - ALPHA, 1))
    d = b.astype(np.float64) - c.astype(np.float64)
    rej_m, rej_cc, rej_ex = _mcnemar_flags(b, c)

    total = d.sum(axis=1)
    v = np.sum(d * d, axis=1)
    stat_d = np.zeros_like(total)
    np.divide(total * total, v, out=stat_d, where=v > 0.0)
    rej_d = stat_d > chi_crit

    delta = total / n
    delta_k = d / m
    e = (m / n) * (delta_k - delta[:, None])
    ss = np.sum(e * e, axis=1)
    rej_w1 = _gt_se(delta, (k / (k - 1.0)) * ss, t_crit)
    rej_wz = _gt_se(delta, (k / (k - 1.0)) * ss, z_crit)
    rej_w0 = _gt_se(delta, ss, t_crit)

    mean_u = delta_k.mean(axis=1)
    sd_u = delta_k.std(axis=1, ddof=1)
    rej_u = _gt_se(mean_u, (sd_u * sd_u) / k, t_crit)

    return {
        "mcnemar": float(np.mean(rej_m)),
        "mcnemar_cc": float(np.mean(rej_cc)),
        "durkalski": float(np.mean(rej_d)),
        "wald_cr1_t": float(np.mean(rej_w1)),
        "wald_cr1_z": float(np.mean(rej_wz)),
        "wald_cr0_t": float(np.mean(rej_w0)),
        "t_unw": float(np.mean(rej_u)),
        "both": float(np.mean(rej_w1 & rej_d)),
    }


def rates(rng, sizes, p10, p01, icc, n_rep):
    b, c = draw_bc(rng, sizes, p10, p01, icc, n_rep)
    return rejection_rates(b, c, sizes)


def iid_rates(rng, n, p10, p01, n_rep):
    """Обычный Мак-Немар при независимых парах. Кластерного t здесь нет."""
    probs = np.array([p10, p01, 1.0 - p10 - p01], dtype=np.float64)
    counts = rng.multinomial(int(n), probs, size=n_rep)
    b = counts[:, 0:1]
    c = counts[:, 1:2]
    rej_m, rej_cc, rej_ex = _mcnemar_flags(b, c, with_exact=True)
    return {
        "mcnemar": float(np.mean(rej_m)),
        "mcnemar_cc": float(np.mean(rej_cc)),
        "exact": float(np.mean(rej_ex)),
    }


def ceiling_rates(rng, weights, p10, p01, icc, n_rep):
    """Потолок мощности при n→∞: шума внутри записи нет, Δ̂_k = p10_k − p01_k."""
    weights = np.asarray(weights, dtype=np.float64)
    weights = weights / weights.sum()
    k = int(weights.shape[0])
    t_crit = float(student_t.ppf(1.0 - ALPHA / 2.0, k - 1))
    chi_crit = float(chi2.ppf(1.0 - ALPHA, 1))
    if float(icc) == 0.0:
        return {"wald_cr1_t": 1.0, "durkalski": 1.0, "t_unw": 1.0, "both": 1.0}
    a0 = 1.0 / float(icc) - 1.0
    alpha = np.array(
        [p10 * a0, p01 * a0, (1.0 - p10 - p01) * a0],
        dtype=np.float64,
    )
    p = rng.dirichlet(alpha, size=(n_rep, k))
    delta_k = p[:, :, 0] - p[:, :, 1]
    delta = delta_k @ weights
    e = weights * (delta_k - delta[:, None])
    ss = np.sum(e * e, axis=1)
    rej_w = _gt_se(delta, (k / (k - 1.0)) * ss, t_crit)
    mean_u = delta_k.mean(axis=1)
    sd_u = delta_k.std(axis=1, ddof=1)
    rej_u = _gt_se(mean_u, (sd_u * sd_u) / k, t_crit)
    d = weights * delta_k
    total = d.sum(axis=1)
    v = np.sum(d * d, axis=1)
    stat = np.zeros_like(total)
    np.divide(total * total, v, out=stat, where=v > 0.0)
    rej_d = stat > chi_crit
    return {
        "wald_cr1_t": float(np.mean(rej_w)),
        "durkalski": float(np.mean(rej_d)),
        "t_unw": float(np.mean(rej_u)),
        "both": float(np.mean(rej_w & rej_d)),
    }


def limit_weights(k, mode):
    k = int(k)
    if mode == "uniform":
        return np.full(k, 1.0 / k)
    if mode == "worst35":
        w = np.full(k, 0.65 / (k - 1))
        w[0] = 0.35
        return w
    raise ValueError(mode)


def d2_k4_required_delta(log):
    """Какое точечное Δ̂ на D2 нужно при K=4, чтобы нижняя граница была выше L.

    RNG не используется. Счётчики tp, fp, n_gold — константы.
    Источник: харнесс LORO 0dc2545, PR #284, report_full.json,
    spatial_z, tolerance. Файл отчёта эта функция не читает.
    Macro — записи 1, 4, 5, 6. Записи 1–6 только для справочного pooled и LOO.
    F1 = 2tp / (2tp + fp + (n_gold − tp)); при 0 предсказаний F1 = 0.
    ΔF1 = F1(модели) − F1(рецепт 463c). Δ_D2 — невзвешенное среднее, K=4.
    Δ̂_нужно(L) = L + t(3)·s/√K, s = SD(ΔF1, ddof=1).
    Сводное s = sqrt(среднее s²) по парам unet_rcnn_v2 и unet_head.
    ens_gen2 не входит: не кандидат и не LORO.
    ref_s=0.18 снят: это не SD позаписных ΔF1.
    CR1 с весами и n_eff сняты.
    Модель ICC этого файла сюда не подставляется: она про бинарные пары D1.
    """

    def f1_of(tp, fp, n_gold):
        if tp + fp == 0:
            return 0.0
        den = 2 * tp + fp + (n_gold - tp)
        return (2.0 * tp) / den

    def pooled_f1(table, recs):
        tp = fp = n_gold = 0
        for rec in recs:
            tp += table[rec][0]
            fp += table[rec][1]
            n_gold += table[rec][2]
        return f1_of(tp, fp, n_gold)

    # (tp, fp, n_gold) по записям 1–6.
    # харнесс LORO 0dc2545, PR #284, report_full.json, spatial_z, tolerance.
    # 463c — unet_rcnn(463c-recipe)@LORO
    # v2 — unet_rcnn_v2@LORO; unet_head — unet_head(v2-LORO)@LORO
    base = {
        1: (7, 9, 24),
        2: (0, 2, 0),
        3: (0, 8, 0),
        4: (2, 6, 7),
        5: (10, 3, 70),
        6: (4, 12, 5),
    }
    pairs = (
        (
            "unet_rcnn_v2",
            {
                1: (3, 2, 24),
                2: (0, 1, 0),
                3: (0, 3, 0),
                4: (4, 2, 7),
                5: (1, 0, 70),
                6: (4, 9, 5),
            },
        ),
        (
            "unet_head",
            {
                1: (1, 0, 24),
                2: (0, 1, 0),
                3: (0, 7, 0),
                4: (2, 6, 7),
                5: (7, 0, 70),
                6: (4, 12, 5),
            },
        ),
    )
    recs_k = (1, 4, 5, 6)
    recs_all = (1, 2, 3, 4, 5, 6)
    k = 4
    t_crit = float(student_t.ppf(1.0 - ALPHA / 2.0, k - 1))
    anchors = {"unet_rcnn_v2": 0.252, "unet_head": 0.128}

    def need(scale, limit):
        return float(limit + t_crit * scale)

    f1_base_k = np.array(
        [f1_of(*base[rec]) for rec in recs_k], dtype=np.float64
    )
    log("")
    log(
        "D2 K=4, записи 1/4/5/6, режим допуска ±2 м / ±600 с. "
        "Δ_D2 — невзвешенное среднее позаписных ΔF1. "
        "Δ̂_нужно(L) = L + t(3)·s/√K, s = SD(ΔF1, ddof=1)."
    )
    log(
        "Pooled ΔF1 по записям 1–6 и LOO pooled — только справочно. "
        "В реальном gate берётся s самого кандидата; s по 4 записям неточна."
    )
    log(
        "Источник счётчиков: харнесс LORO 0dc2545, PR #284, "
        "report_full.json, spatial_z, tolerance. "
        "F1 из целых счётчиков, без округления до 0,01; "
        "при 0 предсказаний F1 = 0."
    )
    log(
        "Пары: unet_rcnn_v2 и unet_head. "
        "ens_gen2 исключена: не кандидат и не LORO. "
        "CR1 с весами не используется."
    )
    log(
        "Связи с моделью ICC нет: ICC в calc.py — про бинарные пары D1, "
        "не про F1 на D2."
    )
    log(f"K={k} df={k - 1} t={t_crit:.6f}")

    stored_s = []
    for name, table in pairs:
        f1_m = np.array(
            [f1_of(*table[rec]) for rec in recs_k], dtype=np.float64
        )
        delta = f1_m - f1_base_k
        s = float(np.std(delta, ddof=1))
        macro = float(np.mean(delta))
        lo_t3 = macro - t_crit * s / np.sqrt(k)
        pooled_delta = pooled_f1(table, recs_all) - pooled_f1(base, recs_all)
        loo = []
        for left_out in recs_all:
            kept = [rec for rec in recs_all if rec != left_out]
            loo.append(pooled_f1(table, kept) - pooled_f1(base, kept))
        if abs(s - anchors[name]) > 0.001:
            raise SystemExit(f"SELF_CHECK d2_k4: s {name} вне ориентира MLR")
        if name == "unet_rcnn_v2" and not (macro > 0.0 and pooled_delta < 0.0):
            raise SystemExit(
                "SELF_CHECK d2_k4: у v2 ждали разный знак macro и pooled"
            )
        stored_s.append(s)
        loo_txt = " ".join(f"{v:+.4f}" for v in loo)
        log(
            "Справочно d2_k4 "
            f"pair={name} macro_delta={macro:+.4f} lo_t3={lo_t3:+.4f} "
            f"pooled_delta={pooled_delta:+.4f} LOO={loo_txt}"
        )
        log(
            "RESULT d2_k4 "
            f"pair={name} s={s:.4f} macro_delta={macro:+.4f} "
            f"lo_t3={lo_t3:+.4f} pooled_delta={pooled_delta:+.4f}"
        )

    s_arr = np.array(stored_s, dtype=np.float64)
    s_pool = float(np.sqrt(np.mean(s_arr * s_arr)))
    if abs(s_pool - 0.200) > 0.001:
        raise SystemExit("SELF_CHECK d2_k4: сводное s вне 0.200±0.001")
    half_pool = s_pool / np.sqrt(k)
    log(
        "RESULT d2_k4 pooled "
        f"s={s_pool:.4f} "
        f"need_L0={need(half_pool, 0.0):.4f} "
        f"need_Lm010={need(half_pool, -0.10):.4f}"
    )
    log("SELF_CHECK d2_k4: OK (допуск, пары v2 и unet_head)")


class Log:
    def __init__(self, path):
        self.fh = path.open("w", encoding="utf-8")

    def __call__(self, line=""):
        print(line, flush=True)
        self.fh.write(line + "\n")
        self.fh.flush()

    def close(self):
        self.fh.close()


def main():
    t0 = time.perf_counter()
    log = Log(OUT_PATH)
    z = float(norm.ppf(1.0 - ALPHA / 2.0))
    chi_crit = float(chi2.ppf(1.0 - ALPHA, 1))
    streams = np.random.SeedSequence(SEED).spawn(6)
    rng_check = np.random.default_rng(streams[0])
    rng_iid = np.random.default_rng(streams[1])
    rng_main = np.random.default_rng(streams[2])
    rng_ceiling = np.random.default_rng(streams[3])
    rng_search = np.random.default_rng(streams[4])
    rng_confirm = np.random.default_rng(streams[5])

    log("Пересчёт T-2.3 must 7. Десятичная точка.")
    log(
        f"seed={SEED}  numpy={np.__version__}  scipy={scipy_version}  "
        f"python={sys.version.split()[0]}"
    )
    log(f"интерпретатор={Path(sys.executable).name}")
    log(
        f"N_REP_MAIN={N_REP_MAIN}  N_REP_SEARCH={N_REP_SEARCH}  "
        f"N_REP_CEILING={N_REP_CEILING}  N_REP_CONFIRM={N_REP_CONFIRM}"
    )
    log("OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4")
    log(f"z_0.975={z:.6f}  chi2_1_0.95={chi_crit:.6f}")
    for k in KS:
        tc = float(student_t.ppf(1.0 - ALPHA / 2.0, k - 1))
        log(f"K={k}  df={k - 1}  t={tc:.6f}  t/z={tc / z:.6f}")
    log("")
    log("ФОРМУЛЫ")
    log("CI доли: m̄_w = Σ m_k² / n; DEFF = 1 + (m̄_w − 1)·ICC; n_eff = n / DEFF;")
    log("  se = sqrt(p(1−p)/n_eff); hw_z = z·se; hw_t = t(K−1)·se; множитель малого K = t/z.")
    log("Модель мощности: по кластеру (p10, p01, p_прочие) ~ Dirichlet(μ·(1/ICC−1));")
    log("  ICC индикатора категории = 1/(α₀+1). Пары внутри кластера независимы.")
    log("  Δ = p10 − p01. d20: 0,25/0,05. d15: 0,25/0,10.")
    log("  null20: 0,15/0,15. null15: 0,175/0,175 (та же доля дискордантных, Δ = 0).")
    log("Тест wald_cr1_t — парный t по пулу, поправка малого числа кластеров:")
    log("  Δ̂ = Σ d_k / n, d_k = n10_k − n01_k, Δ̂_k = d_k / m_k,")
    log("  se² = K/(K−1) · Σ [(m_k/n)·(Δ̂_k−Δ̂)]², отвергать при |Δ̂|/se > t(K−1).")
    log("Тест Дуркальски (Stat Med 2003): χ² = (Σ d_k)² / Σ d_k², порог χ²_1.")
    log("  При Σ d_k² = 0 не отвергать. Порог t² на эту статистику не ставится:")
    log("  при общем эффекте χ² сходится к K, а не растёт с n.")
    log("Обычный Мак-Немар: χ² = (n10−n01)² / (n10+n01), без поправки на непрерывность.")
    log("Асимптотика: z_β = ((Δ−s)·sqrt(n) − z·sqrt(π_d)) / sqrt(π_d−Δ²),")
    log("  s = 0 либо s = 1/n (Эдвардс); мощность = Φ(z_β) + нижний хвост.")
    log("Потолок n→∞: Δ̂_k → p10_k − p01_k, веса кластеров фиксированы.")
    log("Потоки SeedSequence(20261024): check, iid, main, ceiling, search, confirm.")
    log("Порядок main: alloc, n, K, icc, сценарий (d20, d15, null20, null15).")
    log("")

    m3 = np.array([17.0, 17.0, 16.0])
    mb3 = float(np.sum(m3 * m3) / 50.0)
    ne05 = 50.0 / deff(mb3, 0.05)
    ne10 = 50.0 / deff(mb3, 0.10)
    hw05 = half_width(0.5, ne05, z)
    hw10 = half_width(0.5, ne10, z)
    log(
        f"SELF_CHECK ревью, 3 записи 17/17/16: mbar={mb3:.4f} "
        f"n_eff05={ne05:.3f} hw={hw05:.4f} n_eff10={ne10:.3f} hw={hw10:.4f}"
    )
    if not (27.8 <= ne05 <= 28.3 and 0.180 <= hw05 <= 0.190):
        raise SystemExit("SELF_CHECK ICC 0,05 не сошёлся с ревью")
    if not (19.2 <= ne10 <= 19.8 and 0.215 <= hw10 <= 0.230):
        raise SystemExit("SELF_CHECK ICC 0,10 не сошёлся с ревью")
    log("SELF_CHECK CI 3 кластера: OK (ревью: n_eff 28 и 19,5; полуширина 0,185 и 0,222)")
    for n_ref, hw_ref in ((20, 0.219), (50, 0.139), (80, 0.110), (100, 0.098)):
        hw = half_width(0.5, float(n_ref), z)
        log(f"SELF_CHECK iid hw p=0.5 n={n_ref}: {hw:.4f}  ревью≈{hw_ref:.3f}")

    a0 = 1.0 / 0.10 - 1.0
    alpha = np.array([0.25 * a0, 0.05 * a0, 0.70 * a0])
    p_chk = rng_check.dirichlet(alpha, size=200000)
    icc_hat = float(p_chk[:, 0].var() / (0.25 * 0.75))
    mean10 = float(p_chk[:, 0].mean())
    log(f"SELF_CHECK Dirichlet ICC цель 0.10: оценка={icc_hat:.4f}  E[p10]={mean10:.4f}")
    if abs(icc_hat - 0.10) > 0.005 or abs(mean10 - 0.25) > 0.003:
        raise SystemExit("SELF_CHECK Dirichlet ICC не сошёлся")
    log(
        "ПРИМЕР Дуркальски: d_k = 10 на каждом из K=5 → χ² = 5 > 3,841 (отвергает), "
        "sqrt(5) = 2,236 < t(4) = 2,776. Поэтому малый K поправляют в парном t, "
        "а не заменой порога χ²_1 у Дуркальски на t²."
    )
    log("")

    log("РАЗМЕРЫ КЛАСТЕРОВ (сетка must 7)")
    log("n K расклад размеры max_доля mbar_w")
    size_cache = {}
    for n in sorted(set(NS_MAIN) | set(NS_SEARCH)):
        for k in KS:
            for mode in ALLOCS:
                sz = cluster_sizes(n, k, mode)
                size_cache[(n, k, mode)] = sz
                if n in NS_MAIN:
                    log(
                        f"{n} {k} {mode} {sz.tolist()} "
                        f"{sz.max() / float(n):.4f} {mbar_w(sz):.4f}"
                    )
    log("")

    log("ТАБЛИЦА CI")
    log("hw_z = z·se, hw_t = t(K−1)·se. При ICC=0 hw_z не зависит от расклада.")
    ci_rows = []
    for n in NS_MAIN:
        for k in KS:
            tc = float(student_t.ppf(1.0 - ALPHA / 2.0, k - 1))
            tz = tc / z
            for mode in ALLOCS:
                sz = size_cache[(n, k, mode)]
                mb = mbar_w(sz)
                rec = {"n": n, "K": k, "mode": mode, "mbar": mb, "tz": tz}
                for icc, tag_icc in ((0.0, "0"), (0.05, "05"), (0.10, "10")):
                    dff = deff(mb, icc)
                    ne = n / dff
                    rec[f"deff_{tag_icc}"] = dff
                    rec[f"neff_{tag_icc}"] = ne
                    for p, tag in ((0.5, "p05"), (0.2, "p02")):
                        rec[f"hwz_{tag}_{tag_icc}"] = half_width(p, ne, z)
                        rec[f"hwt_{tag}_{tag_icc}"] = half_width(p, ne, tc)
                ci_rows.append(rec)
                log(
                    "RESULT ci "
                    f"n={n} K={k} alloc={mode} mbar={mb:.6f} t_over_z={tz:.6f} "
                    f"deff0={rec['deff_0']:.6f} neff0={rec['neff_0']:.6f} "
                    f"deff05={rec['deff_05']:.6f} neff05={rec['neff_05']:.6f} "
                    f"deff10={rec['deff_10']:.6f} neff10={rec['neff_10']:.6f} "
                    f"hwz50={rec['hwz_p05_0']:.6f} hwz20={rec['hwz_p02_0']:.6f} "
                    f"hwt50_0={rec['hwt_p05_0']:.6f} "
                    f"hwt50_05={rec['hwt_p05_05']:.6f} "
                    f"hwt50_10={rec['hwt_p05_10']:.6f} "
                    f"hwt20_0={rec['hwt_p02_0']:.6f} "
                    f"hwt20_05={rec['hwt_p02_05']:.6f} "
                    f"hwt20_10={rec['hwt_p02_10']:.6f} "
                    f"hwz50_05={rec['hwz_p05_05']:.6f} "
                    f"hwz50_10={rec['hwz_p05_10']:.6f} "
                    f"hwz20_05={rec['hwz_p02_05']:.6f} "
                    f"hwz20_10={rec['hwz_p02_10']:.6f}"
                )
    ex = next(r for r in ci_rows if r["n"] == 50 and r["K"] == 5 and r["mode"] == "worst35")
    log("РАБОЧИЙ ПРИМЕР: n=50, K=5, worst35, ICC=0.10, p=0.5")
    log(f"  размеры {size_cache[(50, 5, 'worst35')].tolist()} max_доля={17 / 50:.4f}")
    log(f"  mbar_w={ex['mbar']:.6f}")
    log(f"  DEFF=1+({ex['mbar']:.6f}-1)*0.10={ex['deff_10']:.6f}")
    log(f"  n_eff={ex['neff_10']:.6f}")
    log(f"  hw_z={half_width(0.5, ex['neff_10'], z):.6f}")
    log(f"  t/z={ex['tz']:.6f}")
    log(f"  hw_t={ex['hwt_p05_10']:.6f}")
    log("")

    log("IID МАК-НЕМАР, события независимы, двусторонний α=0,05, повторов=" + str(N_REP_MAIN))
    log("Цитата ревью (не этот прогон): MLR Δ0,20 → 50: 0,70; 80: 0,91; 100: 0,96.")
    log("Цитата ревью: Δ0,15 MLR → 50: 0,47; 100: 0,84; 150: 0,96. Прежний DS → 0,36 / 0,67 / 0,86.")
    log("Прежний DS консервативнее MLR: асимптотика с поправкой Эдвардса (s=1/n) даёт меньшую мощность, чем χ² без поправки.")
    for name, p10, p01 in SCEN_ALT:
        for n in (50, 80, 100, 150):
            got = iid_rates(rng_iid, n, p10, p01, N_REP_MAIN)
            ap = asymp_power(n, p10, p01, continuity=False)
            apc = asymp_power(n, p10, p01, continuity=True)
            log(
                "RESULT iid "
                f"n={n} scen={name} p10={p10} p01={p01} "
                f"asymp={ap:.4f} asymp_cc={apc:.4f} "
                f"sim_chi2={got['mcnemar']:.4f} sim_cc={got['mcnemar_cc']:.4f} "
                f"sim_exact={got['exact']:.4f}"
            )
    # Контроль ошибки I рода обычного Мак-Немара при Δ=0 и независимости.
    for name, p10, p01 in SCEN_NULL:
        for n in (50, 100):
            got = iid_rates(rng_iid, n, p10, p01, N_REP_MAIN)
            log(
                "RESULT iid_type1 "
                f"n={n} scen={name} sim_chi2={got['mcnemar']:.4f} "
                f"sim_cc={got['mcnemar_cc']:.4f} sim_exact={got['exact']:.4f}"
            )
            if not (0.035 <= got["mcnemar"] <= 0.065):
                raise SystemExit(f"SELF_CHECK iid type I вне [0,035; 0,065]: {got['mcnemar']}")
    log("SELF_CHECK iid type I обычного Мак-Немара при ICC=0: OK")
    log("")

    log("МОЩНОСТЬ И ОШИБКА I РОДА, кластерная модель, повторов=" + str(N_REP_MAIN))
    log("Ключи: mcnemar durkalski wald_cr1_t wald_cr1_z wald_cr0_t t_unw both")
    main_rows = []
    n_cells = len(ALLOCS) * len(NS_MAIN) * len(KS) * len(ICCS_MAIN) * (len(SCEN_ALT) + len(SCEN_NULL))
    done = 0
    for mode in ALLOCS:
        for n in NS_MAIN:
            for k in KS:
                sz = size_cache[(n, k, mode)]
                for icc in ICCS_MAIN:
                    for name, p10, p01 in SCEN_ALT + SCEN_NULL:
                        got = rates(rng_main, sz, p10, p01, icc, N_REP_MAIN)
                        row = {
                            "mode": mode, "n": n, "K": k, "icc": icc,
                            "scen": name, "p10": p10, "p01": p01,
                        }
                        row.update(got)
                        main_rows.append(row)
                        kind = "type1" if name.startswith("null") else "power"
                        log(
                            f"RESULT {kind} alloc={mode} n={n} K={k} icc={icc} scen={name} "
                            + " ".join(f"{key}={got[key]:.4f}" for key in (
                                "mcnemar", "mcnemar_cc", "durkalski",
                                "wald_cr1_t", "wald_cr1_z", "wald_cr0_t", "t_unw", "both",
                            ))
                        )
                        done += 1
                        if done % 12 == 0:
                            print(f"main {done}/{n_cells}", file=sys.stderr, flush=True)
    # Наивный Мак-Немар при ICC=0 обязан держать уровень около 0,05.
    bad = [
        r for r in main_rows
        if r["scen"].startswith("null") and r["icc"] == 0.0
        and not (0.030 <= r["mcnemar"] <= 0.070)
    ]
    if bad:
        raise SystemExit(f"SELF_CHECK кластерный прогон при ICC=0, type I наивного теста: {bad[:3]}")
    log("SELF_CHECK наивный Мак-Немар при ICC=0 на кластерной сетке: уровень около 0,05")
    log("")

    log("ПОТОЛОК n→∞, повторов=" + str(N_REP_CEILING))
    log("При ICC=0 потолок wald и Дуркальски равен 1 (эффект общий, шум записи исчезает).")
    ceilings = []
    for mode in ALLOCS:
        for k in KS_CEILING:
            w = limit_weights(k, mode)
            for icc in ICCS_SEARCH:
                for name, p10, p01 in SCEN_ALT:
                    got = ceiling_rates(rng_ceiling, w, p10, p01, icc, N_REP_CEILING)
                    ceilings.append({
                        "mode": mode, "K": k, "icc": icc, "scen": name, **got,
                    })
                    if k in KS or (k <= 20 and name == "d20"):
                        log(
                            "RESULT ceiling "
                            f"alloc={mode} K={k} icc={icc} scen={name} "
                            f"wald_cr1_t={got['wald_cr1_t']:.4f} "
                            f"durkalski={got['durkalski']:.4f} "
                            f"t_unw={got['t_unw']:.4f} both={got['both']:.4f}"
                        )
    log("")

    log("ПОИСК n ДЛЯ МОЩНОСТИ ≥ 0,80 ПРИ Δ=0,20, повторов=" + str(N_REP_SEARCH))
    search_rows = []
    for mode in ALLOCS:
        for k in KS:
            for icc in ICCS_SEARCH:
                for n in NS_SEARCH:
                    sz = size_cache[(n, k, mode)]
                    got = rates(rng_search, sz, 0.25, 0.05, icc, N_REP_SEARCH)
                    row = {"mode": mode, "n": n, "K": k, "icc": icc, **got}
                    search_rows.append(row)
                    log(
                        "RESULT search "
                        f"alloc={mode} n={n} K={k} icc={icc} "
                        f"wald_cr1_t={got['wald_cr1_t']:.4f} "
                        f"durkalski={got['durkalski']:.4f} "
                        f"t_unw={got['t_unw']:.4f} "
                        f"mcnemar={got['mcnemar']:.4f} both={got['both']:.4f}"
                    )
                print(f"search done {mode} K={k} icc={icc}", file=sys.stderr, flush=True)
    log("")

    def ceiling_of(mode, k, icc, scen, test):
        for row in ceilings:
            if row["mode"] == mode and row["K"] == k and row["icc"] == icc and row["scen"] == scen:
                return row[test]
        return None

    log("ПОДТВЕРЖДЕНИЕ ГРАНИЦЫ 0,80, повторов=" + str(N_REP_CONFIRM))
    log("Для каждой пары (тест, расклад, K, ICC) берётся минимальный n сетки с поисковой мощностью ≥ 0,80.")
    log("Если на всей сетке мощность < 0,80, граница не объявляется: смотри потолок.")
    tests = ("wald_cr1_t", "durkalski", "t_unw", "both")
    for test in tests:
        for mode in ALLOCS:
            for k in KS:
                for icc in ICCS_SEARCH:
                    rows = [
                        r for r in search_rows
                        if r["mode"] == mode and r["K"] == k and r["icc"] == icc
                    ]
                    rows.sort(key=lambda r: r["n"])
                    cap = ceiling_of(mode, k, icc, "d20", test)
                    hit = next((r for r in rows if r[test] >= 0.80), None)
                    if hit is None:
                        log(
                            "RESULT min_n "
                            f"test={test} alloc={mode} K={k} icc={icc} "
                            f"n=none search_at_8000={rows[-1][test]:.4f} ceiling={cap:.4f}"
                        )
                        continue
                    # Подтвердить этот n и, если подтверждение просело, следующий по сетке.
                    chosen = None
                    confirmed_power = None
                    start = rows.index(hit)
                    for r in rows[start:]:
                        got = rates(rng_confirm, size_cache[(r["n"], k, mode)], 0.25, 0.05, icc, N_REP_CONFIRM)
                        log(
                            "RESULT confirm "
                            f"test={test} alloc={mode} n={r['n']} K={k} icc={icc} "
                            f"search={r[test]:.4f} confirm={got[test]:.4f} "
                            f"wald={got['wald_cr1_t']:.4f} durkalski={got['durkalski']:.4f} "
                            f"t_unw={got['t_unw']:.4f} both={got['both']:.4f}"
                        )
                        if got[test] >= 0.80:
                            chosen = r["n"]
                            confirmed_power = got[test]
                            break
                    if chosen is None:
                        log(
                            "RESULT min_n "
                            f"test={test} alloc={mode} K={k} icc={icc} "
                            f"n=none_after_confirm ceiling={cap:.4f}"
                        )
                    else:
                        log(
                            "RESULT min_n "
                            f"test={test} alloc={mode} K={k} icc={icc} "
                            f"n={chosen} confirm_power={confirmed_power:.4f} ceiling={cap:.4f}"
                        )
    # Минимальный K, при котором потолок Δ=0,20 ≥ 0,80 (равные веса и 35 %).
    log("МИНИМАЛЬНЫЙ K, ПОТОЛОК Δ=0,20 ≥ 0,80 (n→∞)")
    for test in ("wald_cr1_t", "durkalski", "both"):
        for mode in ALLOCS:
            for icc in ICCS_SEARCH:
                found = None
                for k in KS_CEILING:
                    cap = ceiling_of(mode, k, icc, "d20", test)
                    if cap is not None and cap >= 0.80:
                        found = (k, cap)
                        break
                if found is None:
                    last = ceiling_of(mode, KS_CEILING[-1], icc, "d20", test)
                    log(
                        "RESULT min_k "
                        f"test={test} alloc={mode} icc={icc} K=none "
                        f"ceiling_at_{KS_CEILING[-1]}={last:.4f}"
                    )
                else:
                    log(
                        "RESULT min_k "
                        f"test={test} alloc={mode} icc={icc} K={found[0]} ceiling={found[1]:.4f}"
                    )

    d2_k4_required_delta(log)

    elapsed = time.perf_counter() - t0
    log("")
    log(f"ГОТОВО_РАСЧЁТ секунд={elapsed:.1f}")
    log.close()


if __name__ == "__main__":
    main()
