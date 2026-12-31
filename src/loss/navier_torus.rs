// SPDX-License-Identifier: Apache-2.0
//! Clean-room Navier-Stokes self-similar selector loss, Lagrange exterior 2-form bivector loop
//! vorticity, Alpöge-Buckmaster shifted cell weights, and 5-irrational Weyl-Klein / Williams-DNA
//! torus schedules.
//!
//! Respects the KPS Clamped-Door ("Good & Gooder") law in `src/loss/mod.rs`:
//! - `good_weight` lies strictly in `[0.0, 1.0]` (`0.0` whenever `flip_margin <= 0.0`), plugging
//!   directly into `SuccessRow { w: out.good_weight as f32, turns }` without unclamping or pushing
//!   down failed draws.
//! - Selector hidden-state projection (`navier_torus_hidden_pair_step`) reads and backpropagates
//!   strictly through the `K <= 26` option rows of `LmHead` (`O(K * d)`), leaving all `V - K`
//!   reasoning/prose vocabulary coordinates at `0.0` bit-identically without allocating `[T, V]`.
//! - Lagrange's exterior 2-form wedge identity `||p^(a) ^ p^(b)||_2^2 = sum_{i<j} (p_i^(a) p_j^(b) - p_j^(a) p_i^(b))^2`
//!   eliminates floating-point `1 - cos^2(theta)` catastrophic cancellation near `theta = 0`,
//!   yielding `0.0` bit-identically (both value and gradient) when consecutive loop passes agree.

use serde::{Deserialize, Serialize};

use super::head::LmHead;
use super::LossError;

/// Golden-square fractional frequency `phi^-2 = (3 - sqrt(5)) / 2`.
pub const PHI_INV2: f64 = 0.38196601125010515;
/// Fractional silver root `sqrt(2) - 1`.
pub const FRAC_SQRT2: f64 = 0.41421356237309515;
/// Fractional Theodorus root `sqrt(3) - 1`.
pub const FRAC_SQRT3: f64 = 0.7320508075688772;
/// Fractional Euler constant `e - 2`.
pub const FRAC_E: f64 = 0.7182818284590451;
/// Fractional Archimedes constant `pi - 3`.
pub const FRAC_PI: f64 = 0.14159265358979312;
/// B-DNA minor-to-major groove phase offset `4 / 7`.
pub const B_DNA_GROOVE: f64 = 4.0 / 7.0;

/// Five-irrational Kronecker frequency vector on `T^5` used across FITQ2, Annul, and looped decision models.
pub const OMEGA_KPS: [f64; 5] = [PHI_INV2, FRAC_SQRT2, FRAC_SQRT3, FRAC_E, FRAC_PI];

/// Exact 4x4 Williams-DNA balanced Latin square:
/// - Every option appears once per slot across `orientation in 0..4` (`0.0` slot-exposure variance).
/// - Every ordered pair `(u, v)` of distinct options appears adjacent once across the 4 rows
///   (complete directed graph `K_4` decomposition -> `0.0` neighbor-order bias).
pub const WILLIAMS_DNA_4X4: [[usize; 4]; 4] = [
    [0, 1, 3, 2],
    [1, 2, 0, 3],
    [2, 3, 1, 0],
    [3, 0, 2, 1],
];

/// Default frozen-limit floor `eps0` in Navier self-similar profile normalization.
pub const DEFAULT_NAVIER_EPS0: f64 = 1e-3;
/// Default Mézard-Parisi Onsager cavity reaction coefficient `gamma`.
pub const DEFAULT_ONSAGER_GAMMA: f64 = 0.25;
/// Default self-similar boundary-flip target margin.
pub const DEFAULT_FLIP_MARGIN_TARGET: f64 = 1.5;
/// Default Constantin-Fefferman bivector vorticity smoothing `eps`.
pub const DEFAULT_VORTICITY_EPS: f64 = 1e-12;

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

fn coprime_stride(k: usize, raw: usize) -> usize {
    let mut coprimes = Vec::with_capacity(k);
    for s in 1..k {
        if gcd(s, k) == 1 {
            coprimes.push(s);
        }
    }
    coprimes[raw % coprimes.len()]
}

/// Evaluate the non-resonant 5-irrational Kronecker flow on `T^5 = [0, 1)^5` at `step`.
pub fn kronecker_torus_point(step: usize) -> [f64; 5] {
    let n = (step + 1) as f64;
    [
        (n * OMEGA_KPS[0] + B_DNA_GROOVE).fract(),
        (n * OMEGA_KPS[1]).fract(),
        (n * OMEGA_KPS[2]).fract(),
        (n * OMEGA_KPS[3]).fract(),
        (n * OMEGA_KPS[4]).fract(),
    ]
}

/// Deterministic 5-irrational Weyl-Klein + Williams-DNA option permutation `perm: slot -> canonical_option`
/// for `k in 2..=26`.
///
/// - At `k == 4`, composes the 5-irrational Weyl-Klein base permutation with `WILLIAMS_DNA_4X4[orientation % 4]`,
///   achieving both exact `0.0` slot-exposure variance and exact `0.0` directed-neighbor variance over `0..4`.
/// - For general `k in 2..=26`, `orientation in 0..k` forms an exact balanced Latin square over `0..k`.
pub fn weyl_klein_option_permutation(
    k: usize,
    item_index: usize,
    orientation: usize,
) -> Result<Vec<usize>, LossError> {
    if !(2..=26).contains(&k) {
        return Err(LossError::Shape(format!(
            "option count k ({k}) must lie in 2..=26"
        )));
    }
    let pt = kronecker_torus_point(item_index);
    let torus_sum = pt[0] + 0.5 * pt[1] + 0.25 * pt[2] + 0.125 * pt[3] + 0.0625 * pt[4];
    let base_shift = (item_index + (torus_sum.fract() * (k as f64)).floor() as usize) % k;
    let n = (item_index + 1) as f64;
    let stride_seed = (((n * FRAC_SQRT2 + n * FRAC_PI).fract()) * 97.0).floor() as usize;
    let stride = coprime_stride(k, stride_seed);

    let base_perm: Vec<usize> = (0..k).map(|s| (base_shift + s * stride) % k).collect();
    let r = orientation % k;
    if k == 4 {
        let w = WILLIAMS_DNA_4X4[r];
        return Ok((0..4).map(|s| base_perm[w[s]]).collect());
    }
    Ok((0..k).map(|s| base_perm[(s + r) % k]).collect())
}

/// Validate a permutation `perm` of `0..k` and return its inverse `inv: canonical_option -> slot`.
pub fn invert_option_permutation(perm: &[usize]) -> Result<Vec<usize>, LossError> {
    let k = perm.len();
    if !(2..=26).contains(&k) {
        return Err(LossError::Shape(format!(
            "permutation length ({k}) must lie in 2..=26"
        )));
    }
    let mut seen = [false; 26];
    let mut inv = vec![0usize; k];
    for (slot, &orig) in perm.iter().enumerate() {
        if orig >= k || seen[orig] {
            return Err(LossError::Shape(format!(
                "invalid option permutation at slot {slot}: index {orig} for k={k}"
            )));
        }
        seen[orig] = true;
        inv[orig] = slot;
    }
    Ok(inv)
}

/// Reorder slot-indexed values (such as permuted orientation probabilities or logits) back into
/// canonical option coordinates `0..k` given `perm: slot -> canonical_option`.
pub fn align_permuted_to_canonical<T: Copy>(
    slot_values: &[T],
    perm: &[usize],
) -> Result<Vec<T>, LossError> {
    if slot_values.len() != perm.len() {
        return Err(LossError::Shape(format!(
            "slot_values len ({}) != perm len ({})",
            slot_values.len(),
            perm.len()
        )));
    }
    let inv = invert_option_permutation(perm)?;
    Ok((0..perm.len()).map(|orig| slot_values[inv[orig]]).collect())
}

/// Alpöge-Buckmaster shifted cell weights `(|m| + 1/2)^2 = m^2 + m + 1/4` for `m in 0..n_cells`,
/// normalized to unit mean (`(1 / n_cells) * sum_m w_m == 1.0`).
///
/// Unlike unshifted `m^2 + 1/4` (whose derivative vanishes at `m = 0`), `(|m| + 1/2)^2` maintains
/// strictly positive linear restoring slope `+1` at `m -> 0+` while scaling quadratically across
/// deeper loop transitions and outer distractor cells.
pub fn alpoge_buckmaster_shifted_cell_weights(n_cells: usize) -> Result<Vec<f64>, LossError> {
    if n_cells == 0 {
        return Err(LossError::Shape("n_cells must be >= 1".into()));
    }
    let raw: Vec<f64> = (0..n_cells)
        .map(|m| {
            let x = (m as f64) + 0.5;
            x * x
        })
        .collect();
    let mean = raw.iter().sum::<f64>() / (n_cells as f64);
    Ok(raw.into_iter().map(|w| w / mean).collect())
}

/// Constantin-Fefferman loop vorticity `Omega(p^(a), p^(b)) in [0, 1]` via Lagrange's exterior
/// 2-form bivector wedge identity:
///   `W^2 = ||p^(a) ^ p^(b)||_2^2 = sum_{0 <= i < j < K} (p_i^(a) p_j^(b) - p_j^(a) p_i^(b))^2`
///   `s^2 = W^2 / (||p^(a)||_2^2 * ||p^(b)||_2^2)`
///   `Omega = sqrt(s^2 + eps) - sqrt(eps)`
///
/// Eliminates `1 - cos^2(theta)` catastrophic cancellation near `theta = 0`: when `p^(a) == p^(b)`,
/// every 2x2 minor vanishes so `Omega == 0.0` bit-identically.
pub fn bivector_loop_vorticity(pa: &[f64], pb: &[f64], eps: f64) -> Result<f64, LossError> {
    let (omega, _, _) = bivector_loop_vorticity_impl(pa, pb, eps, false)?;
    Ok(omega)
}

/// Compute `Omega(p^(a), p^(b))` alongside exact analytical gradients `(dOmega/dp^(a), dOmega/dp^(b))`
/// directly from the antisymmetric exterior 2-form `M_{ij} = p_i^(a) p_j^(b) - p_j^(a) p_i^(b)`.
pub fn bivector_loop_vorticity_and_grad(
    pa: &[f64],
    pb: &[f64],
    eps: f64,
) -> Result<(f64, Vec<f64>, Vec<f64>), LossError> {
    bivector_loop_vorticity_impl(pa, pb, eps, true)
}

fn bivector_loop_vorticity_impl(
    pa: &[f64],
    pb: &[f64],
    eps: f64,
    need_grad: bool,
) -> Result<(f64, Vec<f64>, Vec<f64>), LossError> {
    let k = pa.len();
    if k < 2 || pb.len() != k {
        return Err(LossError::Shape(format!(
            "bivector_loop_vorticity expects equal lengths >= 2, got {} and {}",
            pa.len(),
            pb.len()
        )));
    }
    if !eps.is_finite() || eps <= 0.0 {
        return Err(LossError::NonFinite("vorticity eps must be finite and > 0"));
    }
    let mut norm_a_sq = 0.0f64;
    let mut norm_b_sq = 0.0f64;
    for (&a, &b) in pa.iter().zip(pb.iter()) {
        if !a.is_finite() || !b.is_finite() {
            return Err(LossError::NonFinite("bivector_loop_vorticity input"));
        }
        norm_a_sq += a * a;
        norm_b_sq += b * b;
    }
    let ab = norm_a_sq * norm_b_sq;
    if ab <= 1e-300 {
        return Err(LossError::Shape(
            "bivector_loop_vorticity requires non-zero input norms".into(),
        ));
    }

    let mut wedge_sq = 0.0f64;
    for i in 0..k {
        let ai = pa[i];
        let bi = pb[i];
        for j in (i + 1)..k {
            let minor = ai * pb[j] - pa[j] * bi;
            wedge_sq += minor * minor;
        }
    }

    if wedge_sq == 0.0 {
        return Ok((
            0.0,
            if need_grad { vec![0.0f64; k] } else { Vec::new() },
            if need_grad { vec![0.0f64; k] } else { Vec::new() },
        ));
    }

    let sin_sq = (wedge_sq / ab).max(0.0);
    let root = (sin_sq + eps).sqrt();
    let omega = (root - eps.sqrt()).max(0.0);

    if !need_grad {
        return Ok((omega, Vec::new(), Vec::new()));
    }

    let scale = 1.0 / (root * ab);
    let ratio_a = wedge_sq / norm_a_sq;
    let ratio_b = wedge_sq / norm_b_sq;
    let mut grad_a = vec![0.0f64; k];
    let mut grad_b = vec![0.0f64; k];
    for i in 0..k {
        let ai = pa[i];
        let bi = pb[i];
        let mut sum_m_pb = 0.0f64;
        let mut sum_m_pa = 0.0f64;
        for j in 0..k {
            let m_ij = ai * pb[j] - pa[j] * bi;
            sum_m_pb += m_ij * pb[j];
            sum_m_pa += m_ij * pa[j];
        }
        grad_a[i] = scale * (sum_m_pb - ratio_a * ai);
        grad_b[i] = scale * (-sum_m_pa - ratio_b * bi);
    }
    Ok((omega, grad_a, grad_b))
}

/// Cole-Hopf viscous loop relaxation factor `exp(-nu_visc * omega^2) in (0, 1]`.
pub fn cole_hopf_vorticity_damping(omega: f64, nu_visc: f64) -> Result<f64, LossError> {
    if !omega.is_finite() || omega < 0.0 {
        return Err(LossError::NonFinite("omega must be finite and >= 0"));
    }
    if !nu_visc.is_finite() || nu_visc < 0.0 {
        return Err(LossError::NonFinite("nu_visc must be finite and >= 0"));
    }
    Ok((-nu_visc * omega * omega).exp())
}

fn stable_softmax_checked(logits: &[f64], inv_temp: f64) -> Result<Vec<f64>, LossError> {
    if logits.is_empty() {
        return Err(LossError::Shape("empty option logits".into()));
    }
    let mut max_v = f64::NEG_INFINITY;
    for &x in logits {
        if !x.is_finite() {
            return Err(LossError::NonFinite("option logit"));
        }
        let s = x * inv_temp;
        if s > max_v {
            max_v = s;
        }
    }
    let mut exps = Vec::with_capacity(logits.len());
    let mut sum = 0.0f64;
    for &x in logits {
        let e = (x * inv_temp - max_v).exp();
        exps.push(e);
        sum += e;
    }
    let inv_sum = 1.0 / sum;
    for e in &mut exps {
        *e *= inv_sum;
    }
    Ok(exps)
}

fn accumulate_softmax_vjp(
    probs: &[f64],
    grad_probs: &[f64],
    scale_inv_temp: f64,
    dst_dlogits: &mut [f64],
) {
    let dot: f64 = probs
        .iter()
        .zip(grad_probs.iter())
        .map(|(&p, &g)| p * g)
        .sum();
    for ((dst, &p), &g) in dst_dlogits.iter_mut().zip(probs.iter()).zip(grad_probs.iter()) {
        *dst += scale_inv_temp * p * (g - dot);
    }
}

/// Output of `loop_trajectory_vorticity_loss_and_grad` across `L >= 2` loop passes.
#[derive(Clone, Debug, PartialEq)]
pub struct LoopTrajectoryVorticityOut {
    /// Shifted-cell weighted mean vorticity `(1 / (L - 1)) * sum_{m=0..L-2} w_hat[m] * Omega_m`.
    pub loss: f64,
    /// Per-transition exterior 2-form bivector vorticity `Omega(p^(m), p^(m+1))` (`len == L - 1`).
    pub transition_omegas: Vec<f64>,
    /// Normalized Alpöge-Buckmaster shifted cell weights `w_hat[m] propto (m + 0.5)^2` (`len == L - 1`).
    pub transition_weights: Vec<f64>,
    /// Cole-Hopf terminal pass damping factor `exp(-loss^2)` in `(0, 1]`.
    pub terminal_damping: f64,
    /// Exact analytical gradient `d(loss) / d(pass_logits)` in row-major `[num_passes, num_options]`.
    pub d_pass_logits: Vec<f64>,
}

/// Multi-pass loop enstrophy regularizer coupling Lagrange exterior 2-form bivector vorticity
/// with Alpöge-Buckmaster shifted cell weights `(|m| + 1/2)^2` across transitions `m = 0..num_passes-2`.
///
/// Early loop transitions (`m = 0`) carry gentle penalty so the controller can re-index context freely,
/// while late transitions (`m = L - 2`, e.g. `25x` `m = 0` at `L = 4`) damp terminal oscillation onto
/// a laminar fixed point.
pub fn loop_trajectory_vorticity_loss_and_grad(
    pass_logits: &[f64],
    num_passes: usize,
    num_options: usize,
    temperature: f64,
    vorticity_eps: f64,
) -> Result<LoopTrajectoryVorticityOut, LossError> {
    if num_passes < 2 {
        return Err(LossError::Shape(format!(
            "num_passes ({num_passes}) must be >= 2"
        )));
    }
    if !(2..=26).contains(&num_options) {
        return Err(LossError::Shape(format!(
            "num_options ({num_options}) must lie in 2..=26"
        )));
    }
    if pass_logits.len() != num_passes * num_options {
        return Err(LossError::Shape(format!(
            "pass_logits len ({}) != num_passes * num_options ({num_passes} * {num_options})",
            pass_logits.len()
        )));
    }
    if !temperature.is_finite() || temperature <= 0.0 {
        return Err(LossError::NonFinite("temperature must be finite and > 0"));
    }
    let inv_t = 1.0 / temperature;
    let mut probs = Vec::with_capacity(num_passes);
    for d in 0..num_passes {
        let row = &pass_logits[d * num_options..(d + 1) * num_options];
        probs.push(stable_softmax_checked(row, inv_t)?);
    }

    let n_trans = num_passes - 1;
    let weights = alpoge_buckmaster_shifted_cell_weights(n_trans)?;
    let inv_n = 1.0 / (n_trans as f64);

    let mut omegas = Vec::with_capacity(n_trans);
    let mut grad_probs = vec![vec![0.0f64; num_options]; num_passes];
    let mut loss = 0.0f64;

    for m in 0..n_trans {
        let (om, ga, gb) = bivector_loop_vorticity_and_grad(&probs[m], &probs[m + 1], vorticity_eps)?;
        let coef = weights[m] * inv_n;
        loss += coef * om;
        omegas.push(om);
        for k in 0..num_options {
            grad_probs[m][k] += coef * ga[k];
            grad_probs[m + 1][k] += coef * gb[k];
        }
    }

    let mut d_pass_logits = vec![0.0f64; num_passes * num_options];
    for d in 0..num_passes {
        let dst = &mut d_pass_logits[d * num_options..(d + 1) * num_options];
        accumulate_softmax_vjp(&probs[d], &grad_probs[d], inv_t, dst);
    }
    let terminal_damping = cole_hopf_vorticity_damping(loss, 1.0)?;

    Ok(LoopTrajectoryVorticityOut {
        loss,
        transition_omegas: omegas,
        transition_weights: weights,
        terminal_damping,
        d_pass_logits,
    })
}

/// Self-similar Navier-Stokes frozen-limit normalization `z_tilde = (z - mean(z)) / sqrt(var(z) + eps0^2)`.
///
/// Prevents contrastive pair-loss gaming via unbounded logit norm inflation (which spikes bare-self KL).
/// Returns `(z_tilde, centered, denom)` for `navier_self_similar_backward`.
pub fn navier_self_similar_normalize(
    z: &[f64],
    eps0: f64,
) -> Result<(Vec<f64>, Vec<f64>, f64), LossError> {
    if z.len() < 2 {
        return Err(LossError::Shape(format!(
            "navier_self_similar_normalize expects length >= 2, got {}",
            z.len()
        )));
    }
    if !eps0.is_finite() || eps0 <= 0.0 {
        return Err(LossError::NonFinite("eps0 must be finite and > 0"));
    }
    for &x in z {
        if !x.is_finite() {
            return Err(LossError::NonFinite("selector option logit"));
        }
    }
    let k = z.len() as f64;
    let mu = z.iter().sum::<f64>() / k;
    let centered: Vec<f64> = z.iter().map(|&x| x - mu).collect();
    let var = centered.iter().map(|&c| c * c).sum::<f64>() / k;
    let denom = (var + eps0 * eps0).sqrt();
    let z_tilde = centered.iter().map(|&c| c / denom).collect();
    Ok((z_tilde, centered, denom))
}

/// Exact Jacobian-vector product `dL / dz` for `navier_self_similar_normalize`.
pub fn navier_self_similar_backward(
    grad_z_tilde: &[f64],
    centered: &[f64],
    denom: f64,
) -> Vec<f64> {
    debug_assert_eq!(grad_z_tilde.len(), centered.len());
    let k = centered.len() as f64;
    let g_mean = grad_z_tilde.iter().sum::<f64>() / k;
    let proj = grad_z_tilde
        .iter()
        .zip(centered.iter())
        .map(|(&g, &c)| g * (c / denom))
        .sum::<f64>()
        / k;
    grad_z_tilde
        .iter()
        .zip(centered.iter())
        .map(|(&g, &c)| (g - g_mean - (c / denom) * proj) / denom)
        .collect()
}

/// Hyperparameters for `navier_torus_pair_step` and `navier_torus_hidden_pair_step`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct NavierTorusConfig {
    /// Frozen-limit variance floor `eps0 > 0` in self-similar logit normalization.
    pub eps0: f64,
    /// Mézard-Parisi Onsager cavity reaction subtraction factor `gamma in [0, 1)`.
    pub gamma_cavity: f64,
    /// Target symmetric flip margin in self-similar units (`> 0`).
    pub margin_target: f64,
    /// Restricted `K`-simplex softmax temperature (`> 0`).
    pub temperature: f64,
    /// Alpöge-Buckmaster shifted-cell distractor penalty weight (`>= 0`; `0.0` disables cell potential).
    pub cell_shift_alpha: f64,
    /// Bivector loop vorticity regularization weight (`>= 0`) when previous-pass hidden states are supplied.
    pub lambda_vorticity: f64,
    /// Constantin-Fefferman bivector vorticity smoothing `eps > 0`.
    pub vorticity_eps: f64,
}

impl Default for NavierTorusConfig {
    fn default() -> Self {
        Self {
            eps0: DEFAULT_NAVIER_EPS0,
            gamma_cavity: DEFAULT_ONSAGER_GAMMA,
            margin_target: DEFAULT_FLIP_MARGIN_TARGET,
            temperature: 1.0,
            cell_shift_alpha: 0.0,
            lambda_vorticity: 0.0,
            vorticity_eps: DEFAULT_VORTICITY_EPS,
        }
    }
}

impl NavierTorusConfig {
    /// Activate both Alpöge-Buckmaster shifted-cell distractor potential and terminal-pass
    /// Lagrange exterior 2-form bivector vorticity damping.
    pub fn with_shifted_cells_and_vorticity(cell_shift_alpha: f64, lambda_vorticity: f64) -> Self {
        Self {
            cell_shift_alpha,
            lambda_vorticity,
            ..Self::default()
        }
    }

    /// Validate all configuration scalars before running forward or backward.
    pub fn validate(&self) -> Result<(), LossError> {
        if !self.eps0.is_finite() || self.eps0 <= 0.0 {
            return Err(LossError::NonFinite("eps0 must be finite and > 0"));
        }
        if !self.gamma_cavity.is_finite() || !(0.0..1.0).contains(&self.gamma_cavity) {
            return Err(LossError::Shape(format!(
                "gamma_cavity ({}) must lie in [0, 1)",
                self.gamma_cavity
            )));
        }
        if !self.margin_target.is_finite() || self.margin_target <= 0.0 {
            return Err(LossError::NonFinite("margin_target must be finite and > 0"));
        }
        if !self.temperature.is_finite() || self.temperature <= 0.0 {
            return Err(LossError::NonFinite("temperature must be finite and > 0"));
        }
        if !self.cell_shift_alpha.is_finite() || self.cell_shift_alpha < 0.0 {
            return Err(LossError::NonFinite(
                "cell_shift_alpha must be finite and >= 0",
            ));
        }
        if !self.lambda_vorticity.is_finite() || self.lambda_vorticity < 0.0 {
            return Err(LossError::NonFinite(
                "lambda_vorticity must be finite and >= 0",
            ));
        }
        if !self.vorticity_eps.is_finite() || self.vorticity_eps <= 0.0 {
            return Err(LossError::NonFinite("vorticity_eps must be finite and > 0"));
        }
        Ok(())
    }
}

/// Output of `navier_torus_pair_step` on a minimal boundary-flip pair `(z_pos, z_neg)`.
#[derive(Clone, Debug, PartialEq)]
pub struct NavierTorusPairOut {
    /// Total contrastive selector loss (including optional shifted-cell potential).
    pub pair_loss: f64,
    /// Clamped-Door graded success weight strictly in `[0.0, 1.0]` (`0.0` whenever `flip_margin <= 0.0`).
    pub good_weight: f64,
    /// Scale-invariant self-similar Onsager flip margin.
    pub flip_margin: f64,
    /// Mahler primal-dual volume product `max(flip_margin, 0) * dual_entropy_factor`.
    pub mahler_dual_product: f64,
    /// Alpöge-Buckmaster shifted-cell distractor penalty component (`0.0` when `cell_shift_alpha == 0.0`).
    pub shifted_cell_penalty: f64,
    /// Exact analytical gradient `d(pair_loss) / d(z_pos)` (`[K]`, zero-sum by scale invariance).
    pub grad_pos: Vec<f64>,
    /// Exact analytical gradient `d(pair_loss) / d(z_neg)` (`[K]`, zero-sum by scale invariance).
    pub grad_neg: Vec<f64>,
}

/// Build per-option Alpöge-Buckmaster shifted-cell distractor costs `c_i` (`0.0` on `y_target`,
/// `alpha * w_hat[1]` on boundary-flip partner `y_flip`, `alpha * w_hat[2..]` on remaining distractors).
fn boundary_shifted_cell_costs(
    k: usize,
    y_target: usize,
    y_flip: usize,
    alpha: f64,
) -> Result<Vec<f64>, LossError> {
    let w_hat = alpoge_buckmaster_shifted_cell_weights(k)?;
    let mut costs = vec![0.0f64; k];
    if alpha == 0.0 {
        return Ok(costs);
    }
    costs[y_flip] = alpha * w_hat[1];
    let mut cell = 2usize;
    for (i, c) in costs.iter_mut().enumerate() {
        if i != y_target && i != y_flip {
            *c = alpha * w_hat[cell];
            cell += 1;
        }
    }
    Ok(costs)
}

/// Contrastive Navier-Onsager selector pair step on `K`-option logits `(z_pos, z_neg)` with distinct
/// boundary-flip targets `y_pos != y_neg`.
///
/// Guarantees:
/// - `good_weight` lies strictly in `[0.0, 1.0]` and equals `0.0` whenever `flip_margin <= 0.0`
///   (directly admissible by `plan_success_step` / `SuccessRow`).
/// - Mean-shift and positive scale invariance on `z_pos` and `z_neg` up to `eps0`.
pub fn navier_torus_pair_step(
    z_pos: &[f64],
    z_neg: &[f64],
    y_pos: usize,
    y_neg: usize,
    cfg: &NavierTorusConfig,
) -> Result<NavierTorusPairOut, LossError> {
    cfg.validate()?;
    let k = z_pos.len();
    if !(2..=26).contains(&k) || z_neg.len() != k {
        return Err(LossError::Shape(format!(
            "z_pos ({}) and z_neg ({}) must have equal length in 2..=26",
            z_pos.len(),
            z_neg.len()
        )));
    }
    if y_pos >= k || y_neg >= k || y_pos == y_neg {
        return Err(LossError::Shape(format!(
            "expected distinct y_pos ({y_pos}) != y_neg ({y_neg}) in 0..{k}"
        )));
    }

    let (zp_ss, cp, dp) = navier_self_similar_normalize(z_pos, cfg.eps0)?;
    let (zn_ss, cn, dn) = navier_self_similar_normalize(z_neg, cfg.eps0)?;

    // Mézard-Parisi Onsager cavity echo debiasing across the shared prompt stem
    let mut echo: Vec<f64> = zp_ss
        .iter()
        .zip(&zn_ss)
        .map(|(&a, &b)| 0.5 * (a + b))
        .collect();
    let echo_mean = echo.iter().sum::<f64>() / (k as f64);
    for e in &mut echo {
        *e -= echo_mean;
    }
    let zp_eff: Vec<f64> = zp_ss
        .iter()
        .zip(&echo)
        .map(|(&z, &e)| z - cfg.gamma_cavity * e)
        .collect();
    let zn_eff: Vec<f64> = zn_ss
        .iter()
        .zip(&echo)
        .map(|(&z, &e)| z - cfg.gamma_cavity * e)
        .collect();

    let inv_t = 1.0 / cfg.temperature;
    let pp = stable_softmax_checked(&zp_eff, inv_t)?;
    let pn = stable_softmax_checked(&zn_eff, inv_t)?;

    let flip_margin = 0.5 * ((zp_eff[y_pos] - zp_eff[y_neg]) + (zn_eff[y_neg] - zn_eff[y_pos]));
    let diff = cfg.margin_target - flip_margin;
    let (sp, sig) = if diff > 30.0 {
        (diff, 1.0)
    } else if diff < -30.0 {
        let e = diff.exp();
        (e, e)
    } else {
        ((1.0 + diff.exp()).ln(), 1.0 / (1.0 + (-diff).exp()))
    };

    let nll = 0.5 * (-pp[y_pos].max(1e-300).ln() - pn[y_neg].max(1e-300).ln());

    // Optional Alpöge-Buckmaster shifted-cell distractor potential
    let (shifted_cell_penalty, costs_p, costs_n) = if cfg.cell_shift_alpha > 0.0 {
        let cp_cost = boundary_shifted_cell_costs(k, y_pos, y_neg, cfg.cell_shift_alpha)?;
        let cn_cost = boundary_shifted_cell_costs(k, y_neg, y_pos, cfg.cell_shift_alpha)?;
        let pen_p: f64 = pp.iter().zip(&cp_cost).map(|(&p, &c)| p * c).sum();
        let pen_n: f64 = pn.iter().zip(&cn_cost).map(|(&p, &c)| p * c).sum();
        (0.5 * (pen_p + pen_n), cp_cost, cn_cost)
    } else {
        (0.0, Vec::new(), Vec::new())
    };

    let pair_loss = nll + 0.5 * sp + shifted_cell_penalty;

    let mut gp_eff: Vec<f64> = pp.iter().map(|&p| 0.5 * inv_t * p).collect();
    gp_eff[y_pos] -= 0.5 * inv_t + 0.25 * sig;
    gp_eff[y_neg] += 0.25 * sig;

    let mut gn_eff: Vec<f64> = pn.iter().map(|&p| 0.5 * inv_t * p).collect();
    gn_eff[y_neg] -= 0.5 * inv_t + 0.25 * sig;
    gn_eff[y_pos] += 0.25 * sig;

    if cfg.cell_shift_alpha > 0.0 {
        accumulate_softmax_vjp(&pp, &costs_p, 0.5 * inv_t, &mut gp_eff);
        accumulate_softmax_vjp(&pn, &costs_n, 0.5 * inv_t, &mut gn_eff);
    }

    let g_sum: Vec<f64> = gp_eff.iter().zip(&gn_eff).map(|(&a, &b)| a + b).collect();
    let g_sum_mean = g_sum.iter().sum::<f64>() / (k as f64);
    let gp_ss: Vec<f64> = gp_eff
        .iter()
        .zip(&g_sum)
        .map(|(&g, &gs)| g - 0.5 * cfg.gamma_cavity * (gs - g_sum_mean))
        .collect();
    let gn_ss: Vec<f64> = gn_eff
        .iter()
        .zip(&g_sum)
        .map(|(&g, &gs)| g - 0.5 * cfg.gamma_cavity * (gs - g_sum_mean))
        .collect();

    let grad_pos = navier_self_similar_backward(&gp_ss, &cp, dp);
    let grad_neg = navier_self_similar_backward(&gn_ss, &cn, dn);

    let ln_k = (k as f64).ln();
    let ent_p = -pp.iter().map(|&p| p * p.max(1e-300).ln()).sum::<f64>() / ln_k;
    let ent_n = -pn.iter().map(|&p| p * p.max(1e-300).ln()).sum::<f64>() / ln_k;
    let dual_factor = 0.5 * (1.0 + 0.5 * (ent_p + ent_n));
    let clamped_primal = flip_margin.max(0.0);
    let mahler_dual_product = clamped_primal * dual_factor;
    let good_weight = if clamped_primal <= 0.0 {
        0.0
    } else {
        (mahler_dual_product / cfg.margin_target)
            .tanh()
            .clamp(0.0, 1.0)
    };

    Ok(NavierTorusPairOut {
        pair_loss,
        good_weight,
        flip_margin,
        mahler_dual_product,
        shifted_cell_penalty,
        grad_pos,
        grad_neg,
    })
}

/// Embed a `K`-option logit gradient into a full `vocab` vector with identically `0.0` gradient on
/// all `vocab - K` non-option reasoning/prose tokens.
pub fn embed_selector_grad_into_vocab(
    grad_options: &[f64],
    option_token_ids: &[u32],
    vocab: usize,
) -> Result<Vec<f64>, LossError> {
    let k = option_token_ids.len();
    if grad_options.len() != k || !(2..=26).contains(&k) {
        return Err(LossError::Shape(format!(
            "grad_options ({}) and option_token_ids ({k}) must match and lie in 2..=26",
            grad_options.len()
        )));
    }
    let mut full = vec![0.0f64; vocab];
    for (idx, &tid) in option_token_ids.iter().enumerate() {
        let u = tid as usize;
        if u >= vocab {
            return Err(LossError::Id { id: tid, vocab });
        }
        for &prev in &option_token_ids[..idx] {
            if prev == tid {
                return Err(LossError::Shape(format!(
                    "duplicate option token id {tid}"
                )));
            }
        }
        full[u] = grad_options[idx];
    }
    Ok(full)
}

/// End-to-end hidden-state selector step output over `LmHead` (`O(K * d)` memory, zero `[T, V]` buffer).
#[derive(Clone, Debug, PartialEq)]
pub struct NavierHiddenStepOut {
    /// Total scalar loss: `pair.pair_loss + lambda_vorticity * mean_loop_vorticity`.
    pub total_loss: f64,
    /// Underlying `K`-option Navier-Onsager pair metrics and option-logit gradients.
    pub pair: NavierTorusPairOut,
    /// Mean terminal-pass bivector vorticity `0.5 * (Omega_pos + Omega_neg)` (`0.0` if no `prev_pass_h`).
    pub mean_loop_vorticity: f64,
    /// Gradient `d(total_loss) / d(h_pos)` (`[d]`, ready to seed the tape's backward).
    pub dh_pos: Vec<f32>,
    /// Gradient `d(total_loss) / d(h_neg)` (`[d]`, ready to seed the tape's backward).
    pub dh_neg: Vec<f32>,
    /// Gradient `d(total_loss) / d(h_prev_pos)` (`[d]`) when previous loop-pass hidden states were supplied.
    pub dh_prev_pos: Option<Vec<f32>>,
    /// Gradient `d(total_loss) / d(h_prev_neg)` (`[d]`) when previous loop-pass hidden states were supplied.
    pub dh_prev_neg: Option<Vec<f32>>,
}

fn project_option_slice(
    head: &LmHead,
    h: &[f32],
    option_token_ids: &[u32],
) -> Result<(Vec<f64>, Vec<f64>), LossError> {
    let d = head.d();
    let vocab = head.vocab();
    if h.len() != d {
        return Err(LossError::Shape(format!(
            "hidden state len ({}) != head.d ({d})",
            h.len()
        )));
    }
    for &hv in h {
        if !hv.is_finite() {
            return Err(LossError::NonFinite("selector hidden state"));
        }
    }
    let k = option_token_ids.len();
    if !(2..=26).contains(&k) {
        return Err(LossError::Shape(format!(
            "option_token_ids len ({k}) must lie in 2..=26"
        )));
    }
    let w = head.weight();
    let cap = head.softcap().map(f64::from);
    let mut logits = Vec::with_capacity(k);
    let mut d_softcap = Vec::with_capacity(k);
    for (idx, &tid) in option_token_ids.iter().enumerate() {
        let u = tid as usize;
        if u >= vocab {
            return Err(LossError::Id { id: tid, vocab });
        }
        for &prev in &option_token_ids[..idx] {
            if prev == tid {
                return Err(LossError::Shape(format!(
                    "duplicate option token id {tid}"
                )));
            }
        }
        let w_row = &w[u * d..(u + 1) * d];
        let mut acc = 0.0f64;
        for (&hv, &wv) in h.iter().zip(w_row.iter()) {
            acc += (hv as f64) * (wv as f64);
        }
        match cap {
            Some(c) => {
                let t = (acc / c).tanh();
                logits.push(c * t);
                d_softcap.push(1.0 - t * t);
            }
            None => {
                logits.push(acc);
                d_softcap.push(1.0);
            }
        }
    }
    Ok((logits, d_softcap))
}

fn backprop_option_slice(
    head: &LmHead,
    option_token_ids: &[u32],
    dz: &[f64],
    d_softcap: &[f64],
) -> Vec<f32> {
    let d = head.d();
    let w = head.weight();
    let mut dh64 = vec![0.0f64; d];
    for (idx, &tid) in option_token_ids.iter().enumerate() {
        let dy = dz[idx] * d_softcap[idx];
        if dy == 0.0 {
            continue;
        }
        let u = tid as usize;
        let w_row = &w[u * d..(u + 1) * d];
        for (dst, &wv) in dh64.iter_mut().zip(w_row.iter()) {
            *dst += dy * (wv as f64);
        }
    }
    dh64.into_iter().map(|v| v as f32).collect()
}

/// End-to-end `LmHead` option-slice forward + backward for a contrastive boundary-flip pair,
/// optionally coupled to the preceding loop pass `(h_prev_pos, h_prev_neg)` via Lagrange exterior
/// 2-form bivector vorticity (`cfg.lambda_vorticity`).
///
/// Never allocates `[vocab]` logits and touches zero non-option vocabulary rows.
#[allow(clippy::too_many_arguments)]
pub fn navier_torus_hidden_pair_step(
    head: &LmHead,
    h_pos: &[f32],
    h_neg: &[f32],
    option_token_ids: &[u32],
    y_pos: usize,
    y_neg: usize,
    prev_pass_h: Option<(&[f32], &[f32])>,
    cfg: &NavierTorusConfig,
) -> Result<NavierHiddenStepOut, LossError> {
    cfg.validate()?;
    let (z_pos, dsc_pos) = project_option_slice(head, h_pos, option_token_ids)?;
    let (z_neg, dsc_neg) = project_option_slice(head, h_neg, option_token_ids)?;
    let pair = navier_torus_pair_step(&z_pos, &z_neg, y_pos, y_neg, cfg)?;

    let mut dz_pos = pair.grad_pos.clone();
    let mut dz_neg = pair.grad_neg.clone();
    let mut mean_loop_vorticity = 0.0f64;
    let mut dh_prev_pos = None;
    let mut dh_prev_neg = None;

    if let Some((hp_prev, hn_prev)) = prev_pass_h {
        let (zp_prev, dsc_p_prev) = project_option_slice(head, hp_prev, option_token_ids)?;
        let (zn_prev, dsc_n_prev) = project_option_slice(head, hn_prev, option_token_ids)?;
        let inv_t = 1.0 / cfg.temperature;
        let pp_prev = stable_softmax_checked(&zp_prev, inv_t)?;
        let pp_curr = stable_softmax_checked(&z_pos, inv_t)?;
        let pn_prev = stable_softmax_checked(&zn_prev, inv_t)?;
        let pn_curr = stable_softmax_checked(&z_neg, inv_t)?;

        let (om_p, ga_p, gb_p) =
            bivector_loop_vorticity_and_grad(&pp_prev, &pp_curr, cfg.vorticity_eps)?;
        let (om_n, ga_n, gb_n) =
            bivector_loop_vorticity_and_grad(&pn_prev, &pn_curr, cfg.vorticity_eps)?;
        mean_loop_vorticity = 0.5 * (om_p + om_n);

        let k = option_token_ids.len();
        let mut dz_p_prev = vec![0.0f64; k];
        let mut dz_n_prev = vec![0.0f64; k];
        if cfg.lambda_vorticity > 0.0 {
            let scale = 0.5 * cfg.lambda_vorticity * inv_t;
            accumulate_softmax_vjp(&pp_curr, &gb_p, scale, &mut dz_pos);
            accumulate_softmax_vjp(&pn_curr, &gb_n, scale, &mut dz_neg);
            accumulate_softmax_vjp(&pp_prev, &ga_p, scale, &mut dz_p_prev);
            accumulate_softmax_vjp(&pn_prev, &ga_n, scale, &mut dz_n_prev);
        }
        dh_prev_pos = Some(backprop_option_slice(
            head,
            option_token_ids,
            &dz_p_prev,
            &dsc_p_prev,
        ));
        dh_prev_neg = Some(backprop_option_slice(
            head,
            option_token_ids,
            &dz_n_prev,
            &dsc_n_prev,
        ));
    }

    let total_loss = pair.pair_loss + cfg.lambda_vorticity * mean_loop_vorticity;
    let dh_pos = backprop_option_slice(head, option_token_ids, &dz_pos, &dsc_pos);
    let dh_neg = backprop_option_slice(head, option_token_ids, &dz_neg, &dsc_neg);

    Ok(NavierHiddenStepOut {
        total_loss,
        pair,
        mean_loop_vorticity,
        dh_pos,
        dh_neg,
        dh_prev_pos,
        dh_prev_neg,
    })
}

/// Tropical `(min, +)` smooth worst-orientation envelope over `M` Latin/Williams duel margins.
#[derive(Clone, Debug, PartialEq)]
pub struct TropicalEnvelopeOut {
    /// Smooth concave soft-minimum `-tau * log((1/M) * sum_r exp(-m_r / tau))` in `[min(m), min(m) + tau * ln(M)]`.
    pub mean_upper: f64,
    /// Certified smooth lower bound `-tau * log(sum_r exp(-m_r / tau)) <= min_r m_r`.
    pub strict_lower: f64,
    /// Exact analytical gradient `d(mean_upper) / d(m_r)` on the simplex `Delta^M`.
    pub softmin_weights: Vec<f64>,
}

/// Compute the tropical `(min, +)` worst-orientation margin envelope and soft-min simplex weights.
pub fn tropical_min_plus_envelope(
    margins: &[f64],
    tau: f64,
) -> Result<TropicalEnvelopeOut, LossError> {
    if margins.is_empty() {
        return Err(LossError::Shape("margins must be non-empty".into()));
    }
    if !tau.is_finite() || tau <= 0.0 {
        return Err(LossError::NonFinite("tropical tau must be finite and > 0"));
    }
    let mut s_max = f64::NEG_INFINITY;
    for &m in margins {
        if !m.is_finite() {
            return Err(LossError::NonFinite("orientation margin"));
        }
        let s = -m / tau;
        if s > s_max {
            s_max = s;
        }
    }
    let mut exps = Vec::with_capacity(margins.len());
    let mut sum_exp = 0.0f64;
    for &m in margins {
        let e = (-m / tau - s_max).exp();
        exps.push(e);
        sum_exp += e;
    }
    let lse = s_max + sum_exp.ln();
    let mean_upper = -tau * (lse - (margins.len() as f64).ln());
    let strict_lower = -tau * lse;
    let inv_sum = 1.0 / sum_exp;
    for e in &mut exps {
        *e *= inv_sum;
    }
    Ok(TropicalEnvelopeOut {
        mean_upper,
        strict_lower,
        softmin_weights: exps,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{DType, Op, Tape};
    use crate::cpu::CpuDevice;
    use crate::loop_ctrl::LoopCtrls;
    use crate::loss::fixtures::head as fixture_head;
    use crate::loss::success_ce::{plan_success_step, SuccessRow};

    fn det_vec(n: usize, seed: u64, scale: f64) -> Vec<f64> {
        let mut s = seed;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let u = ((z >> 11) as f64) / ((1u64 << 53) as f64);
            out.push((u * 2.0 - 1.0) * scale);
        }
        out
    }

    #[test]
    fn five_irrational_torus_latin_exposure_and_williams_k4_complete_digraph() {
        for k in 2..=26 {
            for item in 0..24 {
                let mut slot_counts = vec![vec![0usize; k]; k];
                for r in 0..k {
                    let p = weyl_klein_option_permutation(k, item, r).unwrap();
                    let inv = invert_option_permutation(&p).unwrap();
                    for (slot, &orig) in p.iter().enumerate() {
                        assert_eq!(inv[orig], slot);
                        slot_counts[slot][orig] += 1;
                    }
                    let canonical: Vec<usize> = (0..k).collect();
                    let permuted: Vec<usize> = p.iter().map(|&orig| canonical[orig]).collect();
                    let restored = align_permuted_to_canonical(&permuted, &p).unwrap();
                    assert_eq!(restored, canonical);
                }
                for s in 0..k {
                    for o in 0..k {
                        assert_eq!(
                            slot_counts[s][o], 1,
                            "Latin slot exposure failed at k={k}, item={item}"
                        );
                    }
                }
            }
        }

        // Williams-DNA K=4 complete directed graph decomposition: every ordered pair (u, v), u != v
        // appears adjacent once across the 4 orientations!
        for item in 0..64 {
            let mut adj = [[0usize; 4]; 4];
            for r in 0..4 {
                let p = weyl_klein_option_permutation(4, item, r).unwrap();
                for s in 0..3 {
                    adj[p[s]][p[s + 1]] += 1;
                }
            }
            for u in 0..4 {
                for v in 0..4 {
                    assert_eq!(adj[u][v], usize::from(u != v));
                }
            }
        }

        // 5-irrational Kronecker equidistribution check over 2,048 steps: each coordinate's empirical
        // mean on [0, 1) must converge tightly to 0.5 without resonant collapse.
        let n_steps = 2048usize;
        let mut sums = [0.0f64; 5];
        for step in 0..n_steps {
            let pt = kronecker_torus_point(step);
            for c in 0..5 {
                assert!((0.0..1.0).contains(&pt[c]));
                sums[c] += pt[c];
            }
        }
        for (c, &s) in sums.iter().enumerate() {
            let mean = s / (n_steps as f64);
            assert!(
                (mean - 0.5).abs() < 0.01,
                "torus coord {c} mean {mean} drifted from 0.5"
            );
        }
    }

    #[test]
    fn bivector_vorticity_eliminates_near_zero_cancellation_and_matches_finite_diff() {
        // 1. Exact collinear / identical vectors yield bit-exact +0.0 value AND +0.0 gradients.
        let p = [0.62, 0.21, 0.11, 0.06];
        let (om0, ga0, gb0) = bivector_loop_vorticity_and_grad(&p, &p, 1e-12).unwrap();
        assert_eq!(om0.to_bits(), 0.0_f64.to_bits());
        assert!(ga0.iter().all(|&g| g.to_bits() == 0.0_f64.to_bits()));
        assert!(gb0.iter().all(|&g| g.to_bits() == 0.0_f64.to_bits()));

        // 2. Micro-perturbation delta = 1e-9 where naive `1.0 - cos^2(theta)` loses all 16 digits
        //    in float64 (`cos^2(1e-9) == 1.0` in IEEE-754 binary64!), while Lagrange's exterior 2-form
        //    wedge resolves sqrt(s^2 + eps) - sqrt(eps) to all 15+ significant digits!
        let pa = [1.0, 0.0, 0.0, 0.0];
        let pb = [1.0, 1e-9, 0.0, 0.0];
        let naive_cos = 1.0 / (1.0_f64 + 1e-18).sqrt();
        assert_eq!(
            1.0 - naive_cos * naive_cos,
            0.0,
            "naive 1 - cos^2 collapses to 0 at 1e-9"
        );
        let om_micro = bivector_loop_vorticity(&pa, &pb, 1e-24).unwrap();
        let exact_expected = (1e-18_f64 / (1.0 + 1e-18) + 1e-24).sqrt() - 1e-12;
        assert!(
            (om_micro - exact_expected).abs() < 1e-20,
            "exterior 2-form wedge mismatch: got {om_micro:.16e}, expected {exact_expected:.16e}"
        );

        // 3. Analytic gradient matches central finite differences across random simplex vectors.
        for seed in [17_u64, 42, 99] {
            let ra: Vec<f64> = det_vec(6, seed, 1.5).into_iter().map(f64::exp).collect();
            let rb: Vec<f64> = det_vec(6, seed + 1000, 1.5).into_iter().map(f64::exp).collect();
            let (om, ga, gb) = bivector_loop_vorticity_and_grad(&ra, &rb, 1e-8).unwrap();
            assert!(om >= 0.0 && om <= 1.0);
            // Radial scale invariance: pa . grad_a == 0 and pb . grad_b == 0
            let dot_a: f64 = ra.iter().zip(&ga).map(|(x, g)| x * g).sum();
            let dot_b: f64 = rb.iter().zip(&gb).map(|(x, g)| x * g).sum();
            assert!(dot_a.abs() < 1e-12 && dot_b.abs() < 1e-12);

            let eps_fd = 1e-6;
            for i in 0..ra.len() {
                let (mut ua, mut da) = (ra.clone(), ra.clone());
                ua[i] += eps_fd;
                da[i] -= eps_fd;
                let fd_a = (bivector_loop_vorticity(&ua, &rb, 1e-8).unwrap()
                    - bivector_loop_vorticity(&da, &rb, 1e-8).unwrap())
                    / (2.0 * eps_fd);
                assert!(
                    (fd_a - ga[i]).abs() < 1e-8,
                    "grad_a[{i}] mismatch: analytic={} fd={fd_a}",
                    ga[i]
                );

                let (mut ub, mut db) = (rb.clone(), rb.clone());
                ub[i] += eps_fd;
                db[i] -= eps_fd;
                let fd_b = (bivector_loop_vorticity(&ra, &ub, 1e-8).unwrap()
                    - bivector_loop_vorticity(&ra, &db, 1e-8).unwrap())
                    / (2.0 * eps_fd);
                assert!(
                    (fd_b - gb[i]).abs() < 1e-8,
                    "grad_b[{i}] mismatch: analytic={} fd={fd_b}",
                    gb[i]
                );
            }
        }
    }

    #[test]
    fn alpoge_buckmaster_shifted_cell_weights_and_loop_trajectory_gradcheck() {
        let w = alpoge_buckmaster_shifted_cell_weights(4).unwrap();
        assert_eq!(w.len(), 4);
        assert!(((w.iter().sum::<f64>() / 4.0) - 1.0).abs() < 1e-12);
        // Exact ratios (0.5)^2 : (1.5)^2 : (2.5)^2 : (3.5)^2 = 1 : 9 : 25 : 49
        assert!((w[1] / w[0] - 9.0).abs() < 1e-12);
        assert!((w[2] / w[0] - 25.0).abs() < 1e-12);
        assert!((w[3] / w[0] - 49.0).abs() < 1e-12);

        // Multi-pass K=4 loop trajectory enstrophy gradcheck
        let (num_passes, k) = (4usize, 5usize);
        let logits = det_vec(num_passes * k, 2026, 1.3);
        let out =
            loop_trajectory_vorticity_loss_and_grad(&logits, num_passes, k, 0.85, 1e-8).unwrap();
        assert_eq!(out.transition_omegas.len(), 3);
        assert!((out.transition_weights[2] / out.transition_weights[0] - 25.0).abs() < 1e-12);
        assert!(out.terminal_damping > 0.0 && out.terminal_damping <= 1.0);

        let eps = 1e-6;
        for idx in 0..logits.len() {
            let (mut up, mut dn) = (logits.clone(), logits.clone());
            up[idx] += eps;
            dn[idx] -= eps;
            let lp = loop_trajectory_vorticity_loss_and_grad(&up, num_passes, k, 0.85, 1e-8)
                .unwrap()
                .loss;
            let lm = loop_trajectory_vorticity_loss_and_grad(&dn, num_passes, k, 0.85, 1e-8)
                .unwrap()
                .loss;
            let fd = (lp - lm) / (2.0 * eps);
            assert!(
                (fd - out.d_pass_logits[idx]).abs() < 1e-8,
                "pass_logits grad[{idx}]: analytic={} fd={fd}",
                out.d_pass_logits[idx]
            );
        }

        // Identical passes must give bit-exact 0.0 enstrophy loss and 0.0 gradient
        let flat_row = [1.2, -0.4, 0.8, 0.1, -0.9];
        let repeated: Vec<f64> = (0..num_passes).flat_map(|_| flat_row).collect();
        let zero_out =
            loop_trajectory_vorticity_loss_and_grad(&repeated, num_passes, k, 1.0, 1e-12).unwrap();
        assert_eq!(zero_out.loss.to_bits(), 0.0_f64.to_bits());
        assert!(zero_out
            .d_pass_logits
            .iter()
            .all(|&g| g.to_bits() == 0.0_f64.to_bits()));
    }

    #[test]
    fn navier_torus_pair_step_gradcheck_shifted_cells_and_clamped_door_invariants() {
        let zp = [2.4, -0.7, 1.1, 0.3, -1.5];
        let zn = [-0.2, 2.1, 0.9, 0.4, -1.2];

        for cfg in [
            NavierTorusConfig::default(),
            NavierTorusConfig {
                temperature: 0.75,
                cell_shift_alpha: 0.20,
                gamma_cavity: 0.35,
                ..NavierTorusConfig::default()
            },
        ] {
            let out = navier_torus_pair_step(&zp, &zn, 0, 1, &cfg).unwrap();
            assert!((0.0..=1.0).contains(&out.good_weight));
            assert!(out.grad_pos.iter().sum::<f64>().abs() < 1e-12);
            assert!(out.grad_neg.iter().sum::<f64>().abs() < 1e-12);

            let eps = 1e-6;
            for i in 0..zp.len() {
                let (mut up, mut dn) = (zp, zp);
                up[i] += eps;
                dn[i] -= eps;
                let fd_p = (navier_torus_pair_step(&up, &zn, 0, 1, &cfg).unwrap().pair_loss
                    - navier_torus_pair_step(&dn, &zn, 0, 1, &cfg).unwrap().pair_loss)
                    / (2.0 * eps);
                assert!(
                    (fd_p - out.grad_pos[i]).abs() < 1e-8,
                    "pos grad[{i}] (alpha={}): analytic={} fd={fd_p}",
                    cfg.cell_shift_alpha,
                    out.grad_pos[i]
                );

                let (mut upn, mut dnn) = (zn, zn);
                upn[i] += eps;
                dnn[i] -= eps;
                let fd_n = (navier_torus_pair_step(&zp, &upn, 0, 1, &cfg).unwrap().pair_loss
                    - navier_torus_pair_step(&zp, &dnn, 0, 1, &cfg).unwrap().pair_loss)
                    / (2.0 * eps);
                assert!(
                    (fd_n - out.grad_neg[i]).abs() < 1e-8,
                    "neg grad[{i}] (alpha={}): analytic={} fd={fd_n}",
                    cfg.cell_shift_alpha,
                    out.grad_neg[i]
                );
            }

            // Clamped-Door law: anti-flipped / losing pairs yield good_weight == 0.0 (never < 0)
            // and plan_success_step accepts every generated weight without refusal.
            let losing = navier_torus_pair_step(&zn, &zp, 0, 1, &cfg).unwrap();
            assert_eq!(losing.good_weight, 0.0);
            let rows = [
                SuccessRow {
                    w: out.good_weight as f32,
                    turns: &[],
                },
                SuccessRow {
                    w: losing.good_weight as f32,
                    turns: &[],
                },
            ];
            let plan = plan_success_step(&rows).unwrap();
            assert_eq!(plan.dropped_rows, 1);
        }
    }

    #[test]
    fn hidden_pair_step_matches_finite_diff_with_softcap_and_leaves_prose_vocab_untouched() {
        let (d, vocab) = (10usize, 97usize);
        let hd = fixture_head(d, vocab, 31, Some(4.0));
        let opt_ids = [11_u32, 29, 43, 71];
        let h_pos: Vec<f32> = det_vec(d, 501, 0.8).into_iter().map(|v| v as f32).collect();
        let h_neg: Vec<f32> = det_vec(d, 502, 0.8).into_iter().map(|v| v as f32).collect();
        let hp_prev: Vec<f32> = det_vec(d, 503, 0.8).into_iter().map(|v| v as f32).collect();
        let hn_prev: Vec<f32> = det_vec(d, 504, 0.8).into_iter().map(|v| v as f32).collect();

        let cfg = NavierTorusConfig::with_shifted_cells_and_vorticity(0.18, 0.25);
        let out = navier_torus_hidden_pair_step(
            &hd,
            &h_pos,
            &h_neg,
            &opt_ids,
            0,
            2,
            Some((&hp_prev, &hn_prev)),
            &cfg,
        )
        .unwrap();

        // 1. Verify full-vocab embedded gradient is bit-exact 0.0 on all V - K prose tokens.
        let full_grad =
            embed_selector_grad_into_vocab(&out.pair.grad_pos, &opt_ids, vocab).unwrap();
        for (tok, &g) in full_grad.iter().enumerate() {
            if !opt_ids.contains(&(tok as u32)) {
                assert_eq!(g.to_bits(), 0.0_f64.to_bits(), "prose token {tok} touched!");
            }
        }

        // 2. Central finite-difference check on h_pos, h_neg, hp_prev, and hn_prev (through softcap!)
        let eps = 1e-3_f32;
        let dh_p_prev = out.dh_prev_pos.as_ref().unwrap();
        let dh_n_prev = out.dh_prev_neg.as_ref().unwrap();
        for j in 0..d {
            let (mut up, mut dn) = (h_pos.clone(), h_pos.clone());
            up[j] += eps;
            dn[j] -= eps;
            let lp = navier_torus_hidden_pair_step(
                &hd,
                &up,
                &h_neg,
                &opt_ids,
                0,
                2,
                Some((&hp_prev, &hn_prev)),
                &cfg,
            )
            .unwrap()
            .total_loss;
            let lm = navier_torus_hidden_pair_step(
                &hd,
                &dn,
                &h_neg,
                &opt_ids,
                0,
                2,
                Some((&hp_prev, &hn_prev)),
                &cfg,
            )
            .unwrap()
            .total_loss;
            let fd = (lp - lm) / (2.0 * eps as f64);
            assert!(
                (fd - out.dh_pos[j] as f64).abs() < 2e-4,
                "dh_pos[{j}]: analytic={} fd={fd}",
                out.dh_pos[j]
            );

            let (mut upn, mut dnn) = (h_neg.clone(), h_neg.clone());
            upn[j] += eps;
            dnn[j] -= eps;
            let lpn = navier_torus_hidden_pair_step(
                &hd,
                &h_pos,
                &upn,
                &opt_ids,
                0,
                2,
                Some((&hp_prev, &hn_prev)),
                &cfg,
            )
            .unwrap()
            .total_loss;
            let lmn = navier_torus_hidden_pair_step(
                &hd,
                &h_pos,
                &dnn,
                &opt_ids,
                0,
                2,
                Some((&hp_prev, &hn_prev)),
                &cfg,
            )
            .unwrap()
            .total_loss;
            let fdn = (lpn - lmn) / (2.0 * eps as f64);
            assert!(
                (fdn - out.dh_neg[j] as f64).abs() < 2e-4,
                "dh_neg[{j}]: analytic={} fd={fdn}",
                out.dh_neg[j]
            );

            let (mut upp, mut dnp) = (hp_prev.clone(), hp_prev.clone());
            upp[j] += eps;
            dnp[j] -= eps;
            let lpp = navier_torus_hidden_pair_step(
                &hd,
                &h_pos,
                &h_neg,
                &opt_ids,
                0,
                2,
                Some((&upp, &hn_prev)),
                &cfg,
            )
            .unwrap()
            .total_loss;
            let lmp = navier_torus_hidden_pair_step(
                &hd,
                &h_pos,
                &h_neg,
                &opt_ids,
                0,
                2,
                Some((&dnp, &hn_prev)),
                &cfg,
            )
            .unwrap()
            .total_loss;
            let fdp = (lpp - lmp) / (2.0 * eps as f64);
            assert!(
                (fdp - dh_p_prev[j] as f64).abs() < 2e-4,
                "dh_prev_pos[{j}]: analytic={} fd={fdp}",
                dh_p_prev[j]
            );

            let (mut upnp, mut dnnp) = (hn_prev.clone(), hn_prev.clone());
            upnp[j] += eps;
            dnnp[j] -= eps;
            let lpnp = navier_torus_hidden_pair_step(
                &hd,
                &h_pos,
                &h_neg,
                &opt_ids,
                0,
                2,
                Some((&hp_prev, &upnp)),
                &cfg,
            )
            .unwrap()
            .total_loss;
            let lmnp = navier_torus_hidden_pair_step(
                &hd,
                &h_pos,
                &h_neg,
                &opt_ids,
                0,
                2,
                Some((&hp_prev, &dnnp)),
                &cfg,
            )
            .unwrap()
            .total_loss;
            let fdnp = (lpnp - lmnp) / (2.0 * eps as f64);
            assert!(
                (fdnp - dh_n_prev[j] as f64).abs() < 2e-4,
                "dh_prev_neg[{j}]: analytic={} fd={fdnp}",
                dh_n_prev[j]
            );
        }
    }

    #[test]
    fn tropical_min_plus_envelope_bounds_and_softmin_gradcheck() {
        let margins = [1.42, 0.37, 0.91, 1.88];
        let min_m = 0.37;
        let tau = 0.12;
        let env = tropical_min_plus_envelope(&margins, tau).unwrap();
        assert!(env.strict_lower <= min_m + 1e-12);
        assert!(
            env.mean_upper >= min_m - 1e-12
                && env.mean_upper <= min_m + tau * (4.0_f64).ln() + 1e-12
        );
        assert!((env.softmin_weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);

        let eps = 1e-6;
        for r in 0..margins.len() {
            let (mut up, mut dn) = (margins, margins);
            up[r] += eps;
            dn[r] -= eps;
            let fd = (tropical_min_plus_envelope(&up, tau).unwrap().mean_upper
                - tropical_min_plus_envelope(&dn, tau).unwrap().mean_upper)
                / (2.0 * eps);
            assert!(
                (fd - env.softmin_weights[r]).abs() < 1e-9,
                "tropical grad[{r}]: analytic={} fd={fd}",
                env.softmin_weights[r]
            );
        }
    }

    #[test]
    fn end_to_end_tape_and_loop_ctrls_backward_with_torus_bivector_and_shifted_cells() {
        // Wire 5-irrational Williams-DNA permutation + LoopCtrls + LmHead + exterior 2-form vorticity
        // + Alpoge-Buckmaster shifted cell weight end-to-end on Incubator's autograd Tape!
        let (d, vocab) = (16usize, 64usize);
        let hd = fixture_head(d, vocab, 77, Some(30.0));
        let canonical_opt_ids = [10_u32, 11, 12, 13];
        let perm = weyl_klein_option_permutation(4, 19, 2).unwrap();
        let inv = invert_option_permutation(&perm).unwrap();
        let slot_opt_ids: Vec<u32> = perm.iter().map(|&orig| canonical_opt_ids[orig]).collect();
        let (y_pos_slot, y_neg_slot) = (inv[0], inv[2]);

        let mut tape = Tape::new(CpuDevice::<f32>::new());
        let ctrls = LoopCtrls::init_closed(&mut tape, 0, 1, 4, d, 2026).unwrap();

        let x_pos_data = det_vec(d, 9001, 1.1);
        let s_pos_data = det_vec(2 * d, 9002, 0.9);
        let x_pos = tape.input("x_pos", &[1, d], DType::F32, &x_pos_data).unwrap();
        let s_pos = tape
            .input("s_pos", &[2, 1, d], DType::F32, &s_pos_data)
            .unwrap();
        let msgs_pos = ctrls.messages(&mut tape, 0, &s_pos).unwrap();
        let y_pos_t = ctrls
            .control(&mut tape, 0, &x_pos, &msgs_pos[0], 0)
            .unwrap();

        // At closed init (gain=0, forget=0), pass-1 output equals pass-0 x_pos -> loop vorticity == 0.0!
        let h_pos_curr: Vec<f32> = tape
            .read(&y_pos_t)
            .unwrap()
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let h_pos_prev: Vec<f32> = x_pos_data.iter().map(|&v| v as f32).collect();
        let h_neg_curr: Vec<f32> = det_vec(d, 9003, 1.1).into_iter().map(|v| v as f32).collect();

        let cfg = NavierTorusConfig::with_shifted_cells_and_vorticity(0.15, 0.20);
        let step = navier_torus_hidden_pair_step(
            &hd,
            &h_pos_curr,
            &h_neg_curr,
            &slot_opt_ids,
            y_pos_slot,
            y_neg_slot,
            Some((&h_pos_prev, &h_neg_curr)),
            &cfg,
        )
        .unwrap();

        assert!(step.mean_loop_vorticity < 1e-12, "closed-init loop vorticity must vanish");
        assert!((0.0..=1.0).contains(&step.pair.good_weight));

        let seed: Vec<f64> = step.dh_pos.iter().map(|&g| g as f64).collect();
        let combined = tape.op(Op::Scale(1.0), &[&y_pos_t]).unwrap();
        tape.backward(&combined, Some(&seed)).unwrap();

        let dg = tape
            .read(&tape.grad(&ctrls.layers[&0].gain[0]).unwrap())
            .unwrap();
        let df = tape
            .read(&tape.grad(&ctrls.layers[&0].forget[0]).unwrap())
            .unwrap();
        assert!(
            dg.iter().map(|v| v.abs()).sum::<f64>() > 1e-4,
            "LoopCtrls gain must receive clean selector gradient"
        );
        assert!(
            df.iter().map(|v| v.abs()).sum::<f64>() > 1e-4,
            "LoopCtrls forget must receive clean selector gradient"
        );
    }
}
