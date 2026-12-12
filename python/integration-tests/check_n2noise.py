"""T14 N2 amplitude and noise: the N2 visibilities, their scatter between integrations and their
weights must follow a model of int4 quantization of correlated Gaussian voltages.

Input: complex Gaussian noise of `NOISE` LSB per component in total (receiver noise plus source)
with the F-engine channel shape (`fengine_num_taps` 4, Hamming), without repetition, and a
correlated noise source (kit.source_visibility, T0) with the same signal in both polarizations,
rounded to int4. Fringe stopping and RFI excision are off. N2 integrates `SUBINTEGRATIONS`
correlation frames per bin; `NUM_BINS` bins of the first `NUM_FREQUENCIES` frequencies are
written.

Variants: `weak` (S/SEFD 0.03 near zenith, correlation 0.03), `strong` (S/SEFD 1 at 45°,
correlation 0.5, bandwidth decorrelation up to 2% on CHORD), `loss` (`weak` with T8's random
loss at 1% and, in every bin, half of the second and all of the third correlation frame lost;
lost voltages are 0).

`cudaCorrelator` correlates the int4 voltages (`voltage`, CHIME `xposed_voltage`) directly, so
the model is that of the input rounding. With the Gaussian covariances W_ab(m) =
E[x_a(t) x_b(t + m)*] (receiver noise with the F-engine autocorrelation ρ[m], plus the source),
per frequency and product (a <= b):
- V_ab = 2 (C(r_re) + i C(r_im)), C = kit.quantized_correlation, r = W_ab(0) / (2 σ²);
  V_aa = 2 E[Q²].
- The variance of V̂ = Σ_t z_t / N, z = Q(x_a) Q(x_b)*, is c / N with
  c = Var(z_t) + Σ_{m≠0} Cov(z_t, z_{t+m}), per component (Re, Im) of a cross product. The
  first term is exact (kit.quantized_product_moments); for the lags, Cov(g(X_t), g(X_{t+m})) =
  ½ tr(H C H Cᵀ) to second order in the covariance C(m) between the components X of x_a, x_b
  at t and t + m (odd orders vanish), with H = E[∂²g] from Mehler's expansion with shifted
  coefficients (`second_derivatives`). For Gaussian voltages without rounding this is
  ½ Re Σ_m (W_aa(m) W_bb(m)* ± W_ab(m) W_ab(-m)), not V_aa V_bb / N: the F-engine colours the
  noise. For autocorrelations c = 2 Σ_m Cov(Q(x_t)², Q(x_{t+m})²) (Mehler's expansion of Q²).
- The weights: EvenOddPosDef (pathfinder, CHORD) sums q = n0 n1 / (n0 + n1) |c1/n1 - c0/n0|²
  over the k pairs of correlation frames with samples in both, and weight = N k / Q, so
  E[N / weight] = c_re + c_im. CHIMEv1 (CHIME) sums |c1 - c0|² of the unnormalized sums and
  subtracts |V̂|² Σ Δn², weight = N² / var, so E[N / weight] = (c_re + c_im) (1 - Σ Δn² / N²).

Checks, with N the valid samples of each bin from its counts:
- The counts: n_valid and n_pl equal the injected loss (`loss`), no RFI samples.
- Per frequency, polarization pair and baseline delay bin: the least-squares gain of
  V̂_ab / √(V̂_aa V̂_bb) against the model, per bin, averaged over the bins; per polarization
  V̂_aa. Errors from the scatter between bins.
- Per frequency and product class: the scatter Σ_k N_k (V̂_k - V̄)² / (n - 1) of the bins against
  c, and the mean of N / weight against its expectation.
- Per product: the time average V̄ against the model, with the error √(c / Σ N).
Reported: the correlation efficiency of int4 rounding (the gain against the unrounded
correlation), the gains against a linear rounding model and a narrow-band source, the scatter
against V_aa V_bb (white noise), and the weights against the scatter.

See docs/integration-tests/T14-n2-noise.md.
"""

import math

import h5py
import numpy as np

from check_dishes import n2_bin_start
from check_inputs import rounding_variance
from check_packetloss import DENSE_RATE, LOSS_SEED, Loss
from check_upchan import pass_rule
from kit import (
    C0,
    CheckFailed,
    channel_width,
    direction_vector,
    dish_positions,
    n2_inputs,
    fengine_autocorrelation,
    fengine_shape,
    find_stages,
    frame_files,
    int4_hermite,
    large_seq,
    mehler,
    quantized_correlation,
    quantized_product_moments,
    require,
    rounding_probabilities,
    sky_frequency,
    source_visibility,
    value,
    geometric_delay,
)

VARIANTS = ["weak", "strong", "loss"]
NOISE = 2.8  # LSB per component, receiver noise plus source
FENGINE_NUM_TAPS = 4
SNR = {"weak": 0.03, "strong": 1.0, "loss": 0.03}
DIRECTION = {"weak": [0.05, 0.08], "strong": [0.5, 0.5], "loss": [0.05, 0.08]}
SUBINTEGRATIONS = 8  # correlation frames per N2 bin
NUM_BINS = 54
NUM_FREQUENCIES = 8  # written: the first of every integration
NUM_DELAY_BINS = 4
NUM_LAGS = 3  # the F-engine autocorrelation has lags below fengine_num_taps
TERMS = 41  # Mehler's expansion
CLASSES = [
    "pol 0 pairs",
    "cross-polarization",
    "pol 1 pairs",
    "pol 0 autos",
    "pol 1 autos",
]


def sub_integration(config):
    return value(config, "n2k_sub_integration_ntime")


def bin_length(config):
    return SUBINTEGRATIONS * sub_integration(config)


def first_bin(config):
    """The first N2 bin boundary at or after the first sample, for bins of `SUBINTEGRATIONS`
    correlation frames (also for the default config that `variables` gets)."""
    length = bin_length(config)
    return -(-large_seq(config) // length) * length


def loss_boxes(config):
    """In every bin: the second half of its second correlation frame (unequal counts in the
    first pair) and all of its third (a pair without samples in one frame)."""
    S = sub_integration(config)
    starts = first_bin(config) + bin_length(config) * np.arange(NUM_BINS)
    boxes = []
    for s in starts.tolist():
        boxes += [[s + S + S // 2, s + 2 * S], [s + 2 * S, s + 3 * S]]
    return boxes


def variables(tel, config, variant):
    snr = SNR[variant]
    num_freqs = value(config, "num_frequencies")
    var = {
        "first_fpga_seq_num": large_seq(config),
        "input_kind": "sky",
        "noise_rms": NOISE / math.sqrt(1 + snr),
        "noise_period_frames": 0,
        "fengine_num_taps": FENGINE_NUM_TAPS,
        "noise_sources": [{"snr": snr, "direction": DIRECTION[variant], "pol": [1, 1]}],
        "do_fringestop": False,
        "rfi_excision_enabled": False,
        "n2_num_subintegrations_per_bin": SUBINTEGRATIONS,
        "outputs": ["n2_vis"],
        "write_frames": {"n2_vis": NUM_BINS * num_freqs},
        "write_decimation": {"n2_vis": [NUM_FREQUENCIES, num_freqs]},
    }
    if variant == "loss":
        var["loss_rate"] = DENSE_RATE
        var["loss_seed"] = LOSS_SEED
        var["loss_boxes"] = loss_boxes(config)
        var["lost_voltage"] = "zero"
    return var


################################################################################
# Models


def hermite_moment(a, j, k, r, sigma):
    """E[Q^(j)(x) Q^(k)(y)] for Gaussian x, y with standard deviation `sigma` and correlation `r`,
    Q^(j) the j-th derivative of int4 rounding: Σ_n a_{n+j} a_{n+k} r^n / n! / σ^(j+k), with a
    the Hermite coefficients of Q (kit.int4_hermite)."""
    length = len(a) - 2
    return mehler(a[j : j + length], a[k : k + length], r) / sigma ** (j + k)


def second_derivatives(a, sigma, r_re, r_im):
    """H = E[∂²g] [n, 4, 4] for g = Re z and g = Im z, z = Q(x_a) Q(x_b)*, over the components
    (r_a, i_a, r_b, i_b), with Re z = Q(r_a) Q(r_b) + Q(i_a) Q(i_b) and
    Im z = Q(i_a) Q(r_b) - Q(r_a) Q(i_b); the pair correlations as in
    kit.quantized_product_moments."""
    h_re = np.zeros((len(r_re), 4, 4))
    h_im = np.zeros((len(r_re), 4, 4))

    def pair(h, v, w, r, sign):
        h[:, v, v] = sign * hermite_moment(a, 2, 0, r, sigma)
        h[:, w, w] = sign * hermite_moment(a, 0, 2, r, sigma)
        h[:, v, w] = h[:, w, v] = sign * hermite_moment(a, 1, 1, r, sigma)

    pair(h_re, 0, 2, r_re, 1)
    pair(h_re, 1, 3, r_re, 1)
    pair(h_im, 1, 2, r_im, 1)
    pair(h_im, 0, 3, -r_im, -1)
    return h_re, h_im


def cross_covariance(w_aa, w_bb, w_ab, w_ba):
    """The covariances C[n, v, w] between the components (r_a, i_a, r_b, i_b) at t (v) and at
    t + m (w), from W_aa(m), W_bb(m) (real), W_ab(m) = E[x_a(t) x_b(t + m)*] and W_ba(m).
    """
    c = np.zeros((len(w_ab), 4, 4))
    c[:, 0, 0] = c[:, 1, 1] = w_aa / 2
    c[:, 2, 2] = c[:, 3, 3] = w_bb / 2
    c[:, 0, 2] = c[:, 1, 3] = w_ab.real / 2
    c[:, 1, 2] = w_ab.imag / 2
    c[:, 0, 3] = -w_ab.imag / 2
    c[:, 2, 0] = c[:, 3, 1] = w_ba.real / 2
    c[:, 3, 0] = w_ba.imag / 2
    c[:, 2, 1] = -w_ba.imag / 2
    return c


def lag_covariance(h, c):
    """½ tr(H C H Cᵀ): Cov(g(X_t), g(X_{t+m})) to second order in C."""
    return 0.5 * np.einsum("nij,nji->n", h @ c, h @ c.transpose(0, 2, 1))


def covariances(config, var, channels):
    """W[m] [F, E, E] = E[x_a(t) x_b(t + m)*] for lags 0 <= m <= `NUM_LAGS` of the Gaussian
    voltages of `channels` (element a = p D + d): the source (kit.source_visibility) plus the
    receiver noise 2 σ² ρ[m] on the diagonal. W(-m) = W(m)^H."""
    source = var["noise_sources"][0]
    rho = fengine_autocorrelation(fengine_shape(config))
    _, exists = dish_positions(config)
    E = 2 * len(exists)
    noise = np.diag(2 * var["noise_rms"] ** 2 * np.tile(exists, 2))
    subset = dict(config, frequency_channels=list(channels))
    return [
        source_visibility(subset, source, lag=m).reshape(len(channels), E, E)
        + rho[m] * noise
        for m in range(NUM_LAGS + 1)
    ]


class Model:
    """The model of one frequency (see the module docstring) for the cross products (`ia`,
    `ib`) and the autocorrelations, from the covariances `w` [m][E, E] (`covariances`).
    """

    def __init__(self, config, var, channel, w, ia, ib):
        source = var["noise_sources"][0]
        sigma_rx = var["noise_rms"]
        _, exists = dish_positions(config)
        on = np.tile(exists, 2)
        diag = w[0].diagonal().real
        require(
            np.ptp(diag[on]) < 1e-9 * diag[on].max(),
            "model: inputs have unequal noise",
        )
        sigma = math.sqrt(diag[on][0] / 2)
        self.sigma = sigma
        self.auto = 2 * rounding_variance(sigma)
        self.auto_gaussian = 2 * sigma**2

        # Autocorrelations: c = 2 Σ_m Cov(Q(x_t)², Q(x_{t+m})²), per component
        q2 = int4_hermite(sigma, TERMS, power=2)
        c_auto = (rounding_probabilities(sigma) * np.arange(-7, 8) ** 4).sum()
        c_auto -= q2[0] ** 2
        q2[0] = 0
        a0 = np.nonzero(on)[0][0]
        for m in range(1, NUM_LAGS + 1):
            c_auto += 2 * mehler(q2, q2, w[m][a0, a0].real / (2 * sigma**2))
        self.c_auto = 2 * c_auto

        # Cross products: V, the exact zero-lag variance, the lag terms to second order
        g = w[0][ia, ib]
        r_re, r_im = g.real / (2 * sigma**2), g.imag / (2 * sigma**2)
        self.gaussian = g
        self.vis = 2 * (
            quantized_correlation(sigma, r_re, TERMS)
            + 1j * quantized_correlation(sigma, r_im, TERMS)
        )
        self.linear = 2 * (
            quantized_correlation(sigma, r_re, 2)
            + 1j * quantized_correlation(sigma, r_im, 2)
        )
        e_re, e_im = quantized_product_moments(sigma, sigma, r_re, r_im, TERMS)
        c_re = e_re - self.vis.real**2
        c_im = e_im - self.vis.imag**2
        a = int4_hermite(sigma, TERMS)
        a[0] = 0
        h_re, h_im = second_derivatives(a, sigma, r_re, r_im)
        w_aa = [w[m][ia, ia].real for m in range(NUM_LAGS + 1)]
        w_bb = [w[m][ib, ib].real for m in range(NUM_LAGS + 1)]
        for m in range(1, NUM_LAGS + 1):
            for lag_ab, lag_ba in [
                (w[m][ia, ib], w[m][ib, ia]),
                (w[m][ib, ia].conj(), w[m][ia, ib].conj()),  # lag -m
            ]:
                c = cross_covariance(w_aa[m], w_bb[m], lag_ab, lag_ba)
                c_re += lag_covariance(h_re, c)
                c_im += lag_covariance(h_im, c)
        self.c_re, self.c_im = c_re, c_im

        # Narrow band: the source covariance at the channel centre, without decorrelation
        pos, _ = dish_positions(config)
        tau = np.tile(
            geometric_delay(config, direction_vector(source["direction"]), pos), 2
        )
        narrow = (
            2
            * source["snr"]
            * sigma_rx**2
            * np.exp(-2j * np.pi * sky_frequency(config, channel) * (tau[ia] - tau[ib]))
        )
        self.narrow = 2 * (
            quantized_correlation(sigma, narrow.real / (2 * sigma**2), TERMS)
            + 1j * quantized_correlation(sigma, narrow.imag / (2 * sigma**2), TERMS)
        )


################################################################################
# Check


def expected_counts(var, config, loss):
    """The valid and lost samples [bin, frequency] of every bin, and Σ Δn² over its pairs of
    correlation frames."""
    S = sub_integration(config)
    starts = first_bin(config) + bin_length(config) * np.arange(NUM_BINS)
    frames = starts[:, None] + S * np.arange(SUBINTEGRATIONS)  # [bin, frame]
    if loss is None:
        lost = np.zeros((*frames.shape, NUM_FREQUENCIES), dtype=np.int64)
    else:
        lost = loss.num_lost(frames, frames + S)[..., :NUM_FREQUENCIES]
    counts = S - lost  # [bin, frame, F]
    diff = counts[:, 1::2] - counts[:, 0::2]
    return counts.sum(axis=1), lost.sum(axis=1), (diff.astype(float) ** 2).sum(axis=1)


def read_frequency(files, f, num_freqs, keep):
    """Visibilities [bin, product] and weights of the kept products, and the attributes, of
    local frequency f."""
    vis = []
    weight = []
    attrs = []
    for b in range(NUM_BINS):
        with h5py.File(files[b * num_freqs + f], "r") as h5:
            v = h5["vis"][()][keep]
            vis.append(v[:, 0].astype(np.float64) + 1j * v[:, 1])
            weight.append(h5["weight"][()][keep].astype(np.float64))
            attrs.append(dict(h5.attrs))
    return np.array(vis), np.array(weight), attrs


def group_sums(values, groups, num_groups):
    """Σ over the products (axis 1) of each group: [bin, group]."""
    onehot = np.zeros((len(groups), num_groups))
    onehot[np.arange(len(groups)), groups] = 1
    return values @ onehot


def bin_mean(per_bin):
    """The mean over the bins (axis 0) and its error from their scatter."""
    n = per_bin.shape[0]
    err = per_bin.real.std(axis=0, ddof=1) + 1j * per_bin.imag.std(axis=0, ddof=1)
    return per_bin.mean(axis=0), err / math.sqrt(n)


class Products:
    """The products a <= b (N2 order, element a = p D + d) of existing dishes, and their groups:
    for the cross products the polarization pair (0, 1 cross-polarization, 2) by the bin of
    the baseline delay Δν |τ_a - τ_b| (quantiles); classes 0 to 2 (polarization pairs) and 3,
    4 (autocorrelations per polarization)."""

    def __init__(self, config, var):
        pos, exists = dish_positions(config)
        D = len(exists)
        on = np.tile(exists, 2)
        stations = n2_inputs(config)
        ia, ib = (stations[i] for i in np.triu_indices(len(stations)))
        self.keep = on[ia] & on[ib]
        self.ia, self.ib = ia[self.keep], ib[self.keep]
        auto = self.ia == self.ib
        self.autos = np.nonzero(auto)[0]
        self.cross = np.nonzero(~auto)[0]
        self.auto_of = np.full(2 * D, -1)
        self.auto_of[self.ia[self.autos]] = np.arange(len(self.autos))
        self.ca, self.cb = self.ia[self.cross], self.ib[self.cross]
        pol_class = self.ca // D + self.cb // D
        self.auto_class = self.ia[self.autos] // D
        self.classes = np.zeros(len(self.ia), dtype=int)
        self.classes[self.cross] = pol_class
        self.classes[self.autos] = 3 + self.auto_class
        direction = var["noise_sources"][0]["direction"]
        tau = np.tile(pos @ direction_vector(direction) / C0, 2)
        delay = np.abs(tau[self.ca] - tau[self.cb]) * abs(channel_width(config))
        self.delay_edges = np.quantile(delay, np.linspace(0, 1, NUM_DELAY_BINS + 1))
        self.delay_bin = np.clip(
            np.searchsorted(self.delay_edges, delay, side="right") - 1,
            0,
            NUM_DELAY_BINS - 1,
        )
        self.group = pol_class * NUM_DELAY_BINS + self.delay_bin


def frequency_stats(vis, weight, N, model, p, factor):
    """The statistics of one frequency, per bin: the gains of V_ab / sqrt(V_aa V_bb) against the
    model per group of `p.group` and against the alternative models per delay bin, V_aa per
    polarization, the scatter and N / weight per class against the model; and the time average
    per product with its model and error."""
    stats = {}
    v_auto = vis[:, p.autos].real
    stats["auto"] = group_sums(v_auto, p.auto_class, 2) / (len(p.autos) / 2)

    r_hat = vis[:, p.cross] / np.sqrt(
        v_auto[:, p.auto_of[p.ca]] * v_auto[:, p.auto_of[p.cb]]
    )
    models = {
        "model": (model.vis / model.auto, p.group, 3 * NUM_DELAY_BINS),
        "gaussian": (model.gaussian / model.auto_gaussian, p.delay_bin, NUM_DELAY_BINS),
        "linear": (model.linear / model.auto, p.delay_bin, NUM_DELAY_BINS),
        "narrow": (model.narrow / model.auto, p.delay_bin, NUM_DELAY_BINS),
    }
    for name, (m, group, num) in models.items():
        numer = group_sums(m.conj() * r_hat, group, num)
        stats[name] = numer / np.bincount(group, np.abs(m) ** 2, num)

    # Scatter between the bins: Σ_k N_k (V̂_k - V̄)² / (n - 1) estimates c per component
    c = np.zeros(len(p.ia), complex)
    c[p.cross] = model.c_re + 1j * model.c_im
    c[p.autos] = model.c_auto
    mean = (N[:, None] * vis).sum(axis=0) / N.sum()
    dev = N[:, None] * ((vis - mean).real ** 2 + 1j * (vis - mean).imag ** 2)
    dev = group_sums(dev, p.classes, 5) * NUM_BINS / (NUM_BINS - 1)
    c_re = np.bincount(p.classes, c.real, 5)
    c_im = np.bincount(p.classes, c.imag, 5)
    stats["scatter"] = dev.real / c_re + 1j * dev.imag / np.where(c_im > 0, c_im, 1)

    # N / weight estimates (c_re + c_im) times `factor` (CHIMEv1)
    inv = group_sums(N[:, None] / weight, p.classes, 5) / factor[:, None]
    stats["weights"] = inv / (c_re + c_im)
    stats["weights/scatter"] = inv.sum(axis=0) / (dev.real + dev.imag).sum(axis=0)
    stats["white"] = (model.c_re + model.c_im).mean() / model.auto**2

    vis_model = np.zeros(len(p.ia), complex)
    vis_model[p.cross] = model.vis
    vis_model[p.autos] = model.auto
    error = np.sqrt(c.real / N.sum()) + 1j * np.sqrt(c.imag / N.sum())
    stats["product"] = (mean, vis_model, error)
    return stats


def gain_line(label, per_bin):
    """The gain [F, bin, delay bin] averaged over frequencies, per delay bin."""
    mean, err = bin_mean(per_bin.mean(axis=0))
    return f"{label}: " + ", ".join(
        f"{m.real:.5f} ± {e.real:.5f} ({(m.real - 1) / e.real:+.1f}σ)"
        for m, e in zip(mean, err)
    )


def check(out_dir, var, config):
    mode = find_stages(config, "N2Accumulate")[0]["variance_mode"]
    channels = list(value(config, "frequency_channels"))[:NUM_FREQUENCIES]
    num_freqs = value(config, "num_frequencies")
    seq0 = var["first_fpga_seq_num"]
    L = bin_length(config)
    require(
        first_bin(config) == n2_bin_start(config, seq0),
        "config: the N2 bins differ from the check's",
    )
    files = frame_files(out_dir, "n2_vis")
    expected = [
        b * num_freqs + f for b in range(NUM_BINS) for f in range(NUM_FREQUENCIES)
    ]
    require(
        list(files) == expected,
        f"n2_vis: frames {list(files)[:4]}... written, expected the first "
        f"{NUM_FREQUENCIES} frequencies of {NUM_BINS} integrations",
    )
    loss = None
    if "loss_rate" in var:
        loss = Loss(var, seq0, first_bin(config) + NUM_BINS * L - seq0, num_freqs)
    n_valid, n_lost, diff_sq = expected_counts(var, config, loss)

    products = Products(config, var)
    w_all = covariances(config, var, channels)
    stats = []
    wrong_counts = 0
    for f, channel in enumerate(channels):
        vis, weight, attrs = read_frequency(files, f, num_freqs, products.keep)
        start = np.array([int(a["fpga_start_tick"]) for a in attrs])
        require(
            np.all(start == first_bin(config) + L * np.arange(NUM_BINS))
            and all(int(a["frame_length_fpga_ticks"]) == L for a in attrs)
            and all(int(a["freq_id"]) == channel for a in attrs),
            f"n2_vis: frequency {channel}: bins at {start[:3].tolist()}..., expected "
            f"{first_bin(config)} + k {L}",
        )
        N = np.array([a["n_valid_fpga_ticks"] for a in attrs], dtype=float)
        n_pl = np.array([a["n_pl_fpga_ticks"] for a in attrs])
        n_rfi = np.array([a["n_rfi_fpga_ticks"] for a in attrs])
        wrong_counts += np.count_nonzero(
            (N != n_valid[:, f]) | (n_pl != n_lost[:, f]) | (n_rfi != 0)
        )
        bad = ~np.isfinite(weight) | (weight == 0)
        require(
            not bad.any(),
            f"n2_vis: frequency {channel}: {np.count_nonzero(bad)} weights are 0 or not "
            "finite",
        )
        w = [w_m[f] for w_m in w_all]
        model = Model(config, var, channel, w, products.ca, products.cb)
        factor = 1 - diff_sq[:, f] / N**2 if mode == "CHIMEv1" else np.ones(NUM_BINS)
        stats.append(frequency_stats(vis, weight, N, model, products, factor))
    require(
        not wrong_counts,
        f"n2_vis: {wrong_counts} bins and frequencies with n_valid, n_pl or n_rfi other "
        "than the injected loss",
    )

    def per_frequency(name):
        mean, err = zip(*(bin_mean(s[name]) for s in stats))
        return np.array(mean), np.array(err)

    auto, auto_err = per_frequency("auto")
    gain, gain_err = per_frequency("model")
    scatter, scatter_err = per_frequency("scatter")
    weights, weights_err = per_frequency("weights")
    ratio = np.array([s["weights/scatter"] for s in stats])
    results = [
        f"counts: {NUM_BINS} bins of {L} samples, n_valid {int(n_valid.min())} to "
        f"{int(n_valid.max())} as injected, no RFI samples",
        f"input: σ {model.sigma:.4f} per component, V_aa {auto.mean():.4f} (model "
        f"{model.auto:.4f}), source correlation {np.abs(model.gaussian).max() / model.auto_gaussian:.4f} "
        f"before rounding, {np.abs(model.vis).max() / model.auto:.4f} after; {mode} weights",
        f"delay bins Δν Δτ {', '.join(f'{e:.3f}' for e in products.delay_edges)}",
    ]
    for name, label in [
        ("gaussian", "efficiency (gain against the unrounded correlation)"),
        ("linear", "gain against linear rounding"),
        ("narrow", "gain against a narrow-band source"),
        ("model", "gain against the model"),
    ]:
        per_bin = np.array([s[name] for s in stats])
        if name == "model":  # by delay bin, over the polarization pairs
            per_bin = per_bin.reshape(*per_bin.shape[:2], 3, -1).mean(axis=2)
        results.append(gain_line(label, per_bin))
    results.append(
        "scatter / model (Re): "
        + ", ".join(
            f"{c} {s.min():.4f} to {s.max():.4f}"
            for c, s in zip(CLASSES, scatter.real.T)
        )
        + f"; model c / (V_aa V_bb) {np.mean([s['white'] for s in stats]):.4f}"
    )
    results.append(
        f"N / weight over the model {weights.min():.4f} to {weights.max():.4f}, over the "
        f"measured scatter {ratio.min():.4f} to {ratio.max():.4f}"
    )

    f_axis = ("frequency", np.array(channels, dtype=float))
    c_axis = ("class", np.arange(5, dtype=float))
    g_axis = ("pol pair x delay bin", np.arange(3 * NUM_DELAY_BINS, dtype=float))
    p_axis = ("product", np.arange(len(products.ia), dtype=float))

    def point(label, measured, model, sigma, axes):
        measured = np.asarray(measured, dtype=float)
        model = np.broadcast_to(model, measured.shape)
        return (label, measured, model, sigma, np.ones(measured.shape, bool), axes)

    def per_frequency_and_mean(label, measured, model, sigma, axis):
        """The values per frequency and their mean over the frequencies, which are
        independent."""
        mean_error = np.sqrt((sigma**2).sum(axis=0)) / len(sigma)
        return [
            point(label, measured, model, sigma, [f_axis, axis]),
            point(f"{label}, mean", measured.mean(axis=0), model, mean_error, [axis]),
        ]

    aggregates = (
        per_frequency_and_mean(
            "V_aa", auto, model.auto, auto_err.real, ("pol", np.arange(2.0))
        )
        + per_frequency_and_mean("gain Re", gain.real, 1, gain_err.real, g_axis)
        + per_frequency_and_mean("gain Im", gain.imag, 0, gain_err.imag, g_axis)
        + per_frequency_and_mean(
            "scatter Re", scatter.real, 1, scatter_err.real, c_axis
        )
        + per_frequency_and_mean(
            "scatter Im",
            scatter.imag[:, :3],
            1,
            scatter_err.imag[:, :3],
            ("class", np.arange(3.0)),
        )
        + per_frequency_and_mean("N / weight", weights, 1, weights_err.real, c_axis)
    )
    mean, vis_model, sigma = (np.array(x) for x in zip(*(s["product"] for s in stats)))
    cross = products.cross
    per_product = [
        point("V Re", mean.real, vis_model.real, sigma.real, [f_axis, p_axis]),
        point(
            "V Im",
            mean.imag[:, cross],
            vis_model.imag[:, cross],
            sigma.imag[:, cross],
            [f_axis, ("product", cross.astype(float))],
        ),
    ]
    failures = []
    for label, points in [("aggregates", aggregates), ("per product", per_product)]:
        try:
            results += [f"{label}: {line}" for line in pass_rule(points)]
        except CheckFailed as error:
            failures.append(f"{label}: {error}")
    require(not failures, "\n    ".join(failures + results))
    return results
