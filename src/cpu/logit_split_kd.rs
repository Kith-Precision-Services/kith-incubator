// SPDX-License-Identifier: Apache-2.0
#![forbid(unsafe_code)]

//! Pure-Rust CPU-reference implementation of:
//! 1. Probability-preserving 1-to-K (`-ln K`) binary-to-multiclass logit-mass splitting
//! 2. Temperature-scaled KL divergence knowledge-distillation (KD) loss & blended KD+CE loss
//! 3. Symmetric per-tensor and per-channel INT8 quantization / dequantization
//!
//! Zero external crates; compiles cleanly with `rustc --edition 2021 --test -D warnings`
//! or `cargo test --lib`.

use std::fmt;

/// Minimum positive scale clamp preventing divide-by-zero on all-zero tensors.
pub const MIN_QUANT_SCALE: f32 = 1e-8;

/// Error type for invalid shapes, subclass counts, temperatures, or labels.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KdError {
    /// `num_attack_subclasses` was zero.
    InvalidSubclassCount,
    /// Temperature was non-positive or non-finite.
    InvalidTemperature,
    /// Blending weight `alpha` was outside `[0.0, 1.0]` or non-finite.
    InvalidAlpha,
    /// `student_logits` and `teacher_logits` slices were empty or differed in length.
    ShapeMismatch { student: usize, teacher: usize },
    /// Hard target class index was out of range for the logit vector.
    LabelOutOfRange { label: usize, num_classes: usize },
    /// Matrix dimensions did not match flat slice length.
    MatrixDimensionMismatch {
        expected: usize,
        actual: usize,
    },
}

impl fmt::Display for KdError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSubclassCount => write!(f, "num_attack_subclasses must be >= 1"),
            Self::InvalidTemperature => write!(f, "temperature must be finite and > 0"),
            Self::InvalidAlpha => write!(f, "alpha must be finite and within [0.0, 1.0]"),
            Self::ShapeMismatch { student, teacher } => {
                write!(f, "logit shape mismatch: student={student}, teacher={teacher}")
            }
            Self::LabelOutOfRange { label, num_classes } => {
                write!(f, "hard label {label} out of range for {num_classes} classes")
            }
            Self::MatrixDimensionMismatch { expected, actual } => {
                write!(f, "matrix element count mismatch: expected {expected}, got {actual}")
            }
        }
    }
}

impl std::error::Error for KdError {}

/// Numerically stable softmax over a slice of `f32` logits.
pub fn softmax(logits: &[f32]) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let max_val = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut exps = Vec::with_capacity(logits.len());
    let mut sum = 0.0_f64;
    for &x in logits {
        let e = f64::from(x - max_val).exp();
        exps.push(e);
        sum += e;
    }
    let inv_sum = if sum > 0.0 { 1.0 / sum } else { 0.0 };
    exps.into_iter().map(|e| (e * inv_sum) as f32).collect()
}

/// Numerically stable log-softmax over a slice of `f32` logits.
pub fn log_softmax(logits: &[f32]) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let max_val = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum_exp = 0.0_f64;
    for &x in logits {
        sum_exp += f64::from(x - max_val).exp();
    }
    let log_z = f64::from(max_val) + sum_exp.ln();
    logits.iter().map(|&x| (f64::from(x) - log_z) as f32).collect()
}

/// Split binary teacher logits `[l_0, l_1]` into `1 + K` multi-class logits using
/// exact probability-preserving `-ln(K)` mass splitting:
///
/// - `z[0] = l_0`
/// - `z[k] = l_1 - ln(K)` for `k in 1..=K`
///
/// Because `sum_{k=1..=K} exp(l_1 - ln(K)) = K * exp(l_1) / K = exp(l_1)`, the
/// resulting softmax preserves `P_split(0) == P_bin(0)` and
/// `sum_{k=1..=K} P_split(k) == P_bin(1)` identically.
pub fn split_binary_to_multiclass_logits(
    binary_logits: [f32; 2],
    num_attack_subclasses: usize,
) -> Result<Vec<f32>, KdError> {
    if num_attack_subclasses == 0 {
        return Err(KdError::InvalidSubclassCount);
    }
    let shift = (num_attack_subclasses as f64).ln() as f32;
    let split_attack = binary_logits[1] - shift;
    let mut out = Vec::with_capacity(1 + num_attack_subclasses);
    out.push(binary_logits[0]);
    for _ in 0..num_attack_subclasses {
        out.push(split_attack);
    }
    Ok(out)
}

/// Batch helper applying [`split_binary_to_multiclass_logits`] to every binary sample.
pub fn split_binary_batch(
    batch: &[[f32; 2]],
    num_attack_subclasses: usize,
) -> Result<Vec<Vec<f32>>, KdError> {
    if num_attack_subclasses == 0 {
        return Err(KdError::InvalidSubclassCount);
    }
    let mut out = Vec::with_capacity(batch.len());
    for &pair in batch {
        out.push(split_binary_to_multiclass_logits(pair, num_attack_subclasses)?);
    }
    Ok(out)
}

/// Temperature-scaled KL divergence KD loss for a single example:
/// `L_kd = T^2 * sum_c p_teacher(c; T) * (log p_teacher(c; T) - log p_student(c; T))`.
pub fn kl_divergence_kd_loss(
    student_logits: &[f32],
    teacher_logits: &[f32],
    temperature: f32,
) -> Result<f32, KdError> {
    if !temperature.is_finite() || temperature <= 0.0 {
        return Err(KdError::InvalidTemperature);
    }
    if student_logits.is_empty() || student_logits.len() != teacher_logits.len() {
        return Err(KdError::ShapeMismatch {
            student: student_logits.len(),
            teacher: teacher_logits.len(),
        });
    }
    let inv_t = 1.0_f32 / temperature;
    let s_scaled: Vec<f32> = student_logits.iter().map(|&v| v * inv_t).collect();
    let t_scaled: Vec<f32> = teacher_logits.iter().map(|&v| v * inv_t).collect();

    let log_p_s = log_softmax(&s_scaled);
    let log_p_t = log_softmax(&t_scaled);
    let p_t = softmax(&t_scaled);

    let mut kl = 0.0_f64;
    for i in 0..p_t.len() {
        let pt = f64::from(p_t[i]);
        if pt > 0.0 {
            kl += pt * (f64::from(log_p_t[i]) - f64::from(log_p_s[i]));
        }
    }
    let scaled = kl.max(0.0) * f64::from(temperature) * f64::from(temperature);
    Ok(scaled as f32)
}

/// Combined knowledge-distillation + hard-target cross-entropy loss:
/// `L = alpha * L_kd(student, teacher; T) + (1 - alpha) * CE(student, hard_label)`.
pub fn combined_kd_ce_loss(
    student_logits: &[f32],
    teacher_logits: &[f32],
    hard_label: usize,
    temperature: f32,
    alpha: f32,
) -> Result<f32, KdError> {
    if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
        return Err(KdError::InvalidAlpha);
    }
    if hard_label >= student_logits.len() {
        return Err(KdError::LabelOutOfRange {
            label: hard_label,
            num_classes: student_logits.len(),
        });
    }
    let kd = kl_divergence_kd_loss(student_logits, teacher_logits, temperature)?;
    let log_p_s = log_softmax(student_logits);
    let ce = -log_p_s[hard_label];
    Ok(alpha * kd + (1.0 - alpha) * ce)
}

/// Symmetric per-tensor INT8 quantized payload.
#[derive(Debug, Clone, PartialEq)]
pub struct QuantizedTensorI8 {
    pub data: Vec<i8>,
    pub scale: f32,
}

/// Symmetric per-output-channel INT8 quantized 2D weight matrix `[out_channels, in_features]`.
#[derive(Debug, Clone, PartialEq)]
pub struct PerChannelQuantizedI8 {
    pub out_channels: usize,
    pub in_features: usize,
    pub data: Vec<i8>,
    pub scales: Vec<f32>,
}

#[inline]
fn round_clamp_i8(val: f32, scale: f32) -> i8 {
    let q = (val / scale).round();
    q.clamp(-127.0, 127.0) as i8
}

/// Symmetric per-tensor INT8 quantization into `[-127, 127]`.
pub fn quantize_symmetric_i8(values: &[f32]) -> QuantizedTensorI8 {
    let max_abs = values
        .iter()
        .copied()
        .map(f32::abs)
        .fold(0.0_f32, f32::max);
    let scale = (max_abs / 127.0).max(MIN_QUANT_SCALE);
    let data = values.iter().map(|&v| round_clamp_i8(v, scale)).collect();
    QuantizedTensorI8 { data, scale }
}

/// Dequantize a symmetric per-tensor INT8 buffer back to `f32`.
pub fn dequantize_symmetric_i8(q: &QuantizedTensorI8) -> Vec<f32> {
    q.data.iter().map(|&v| f32::from(v) * q.scale).collect()
}

/// Symmetric per-output-channel INT8 quantization for a row-major `[out_channels, in_features]` matrix.
pub fn quantize_per_channel_i8(
    values: &[f32],
    out_channels: usize,
    in_features: usize,
) -> Result<PerChannelQuantizedI8, KdError> {
    let expected = out_channels.saturating_mul(in_features);
    if values.len() != expected {
        return Err(KdError::MatrixDimensionMismatch {
            expected,
            actual: values.len(),
        });
    }
    let mut data = Vec::with_capacity(expected);
    let mut scales = Vec::with_capacity(out_channels);

    for ch in 0..out_channels {
        let row = &values[ch * in_features..(ch + 1) * in_features];
        let max_abs = row.iter().copied().map(f32::abs).fold(0.0_f32, f32::max);
        let scale = (max_abs / 127.0).max(MIN_QUANT_SCALE);
        scales.push(scale);
        for &v in row {
            data.push(round_clamp_i8(v, scale));
        }
    }

    Ok(PerChannelQuantizedI8 {
        out_channels,
        in_features,
        data,
        scales,
    })
}

/// Dequantize a symmetric per-channel INT8 matrix back to row-major `f32`.
pub fn dequantize_per_channel_i8(q: &PerChannelQuantizedI8) -> Vec<f32> {
    let mut out = Vec::with_capacity(q.data.len());
    for ch in 0..q.out_channels {
        let scale = q.scales[ch];
        let row = &q.data[ch * q.in_features..(ch + 1) * q.in_features];
        for &v in row {
            out.push(f32::from(v) * scale);
        }
    }
    out
}

/// Maximum absolute difference between two equal-length `f32` slices.
pub fn max_abs_error(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "slices must have equal length");
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logit_split_conserves_exact_probability_mass_across_k() {
        let pairs = [
            [0.0_f32, 0.0_f32],
            [4.2, -1.7],
            [-3.5, 6.1],
            [1.1, 1.3],
            [-12.0, 14.5],
        ];
        for k in [1_usize, 2, 3, 4, 8] {
            for &pair in &pairs {
                let p_bin = softmax(&pair);
                let split = split_binary_to_multiclass_logits(pair, k).expect("valid k");
                assert_eq!(split.len(), 1 + k);

                let p_split = softmax(&split);
                assert!(
                    (p_split[0] - p_bin[0]).abs() < 1e-6,
                    "benign prob drifted for k={k}, pair={pair:?}: {} vs {}",
                    p_split[0],
                    p_bin[0]
                );

                let agg_attack: f32 = p_split[1..].iter().sum();
                assert!(
                    (agg_attack - p_bin[1]).abs() < 1e-6,
                    "attack mass drifted for k={k}, pair={pair:?}: {agg_attack} vs {}",
                    p_bin[1]
                );

                let expected_sub = p_bin[1] / (k as f32);
                for &p_sub in &p_split[1..] {
                    assert!((p_sub - expected_sub).abs() < 1e-6);
                }
            }
        }
    }

    #[test]
    fn ln_k_eliminates_naive_repetition_false_positive_inflation() {
        // Decision boundary [0, 0] has binary P(attack) = 0.50.
        // Naive 3x repetition [0, 0, 0, 0] inflates P(attack) to 0.75.
        let naive_probs = softmax(&[0.0, 0.0, 0.0, 0.0]);
        let naive_attack: f32 = naive_probs[1..].iter().sum();
        assert!((naive_attack - 0.75).abs() < 1e-6);

        let fixed = split_binary_to_multiclass_logits([0.0, 0.0], 3).unwrap();
        let fixed_probs = softmax(&fixed);
        let fixed_attack: f32 = fixed_probs[1..].iter().sum();
        assert!((fixed_attack - 0.50).abs() < 1e-6);
    }

    #[test]
    fn batch_split_matches_single_split() {
        let batch = [[1.5_f32, -0.5], [-2.0, 3.0]];
        let res = split_binary_batch(&batch, 3).unwrap();
        assert_eq!(res.len(), 2);
        assert_eq!(res[0], split_binary_to_multiclass_logits(batch[0], 3).unwrap());
        assert_eq!(res[1], split_binary_to_multiclass_logits(batch[1], 3).unwrap());
    }

    #[test]
    fn kl_kd_loss_is_zero_at_parity_and_positive_under_divergence() {
        let teacher = split_binary_to_multiclass_logits([2.5, -0.8], 3).unwrap();
        let zero = kl_divergence_kd_loss(&teacher, &teacher, 2.0).unwrap();
        assert!(zero < 1e-6, "expected ~0 KL at parity, got {zero}");

        let student = [-1.0_f32, 1.8, 0.4, -0.2];
        let pos = kl_divergence_kd_loss(&student, &teacher, 2.0).unwrap();
        assert!(pos > 0.5, "expected substantial positive KL, got {pos}");

        let combined = combined_kd_ce_loss(&student, &teacher, 0, 2.0, 0.5).unwrap();
        assert!(combined > 0.5);
    }

    #[test]
    fn symmetric_per_tensor_int8_quant_dequant_within_half_step_bound() {
        let values = [-3.0_f32, -1.75, -0.5, 0.0, 0.25, 1.125, 2.5, 3.0];
        let q = quantize_symmetric_i8(&values);
        let deq = dequantize_symmetric_i8(&q);
        let err = max_abs_error(&values, &deq);
        assert!(
            err <= (q.scale * 0.5) + 1e-6,
            "error {err} exceeded half-step {}",
            q.scale * 0.5
        );
    }

    #[test]
    fn symmetric_per_channel_int8_isolates_outlier_channel_precision() {
        // Row 0: large dynamic range [-100, 100]; Row 1: small range [-0.10, 0.10]
        let matrix = [
            -100.0_f32, -50.0, 0.0, 50.0, 100.0,
            -0.10, -0.05, 0.0, 0.05, 0.10,
        ];
        let q_tensor = quantize_symmetric_i8(&matrix);
        let deq_tensor = dequantize_symmetric_i8(&q_tensor);
        let err_tensor_row1 = max_abs_error(&matrix[5..10], &deq_tensor[5..10]);

        let q_chan = quantize_per_channel_i8(&matrix, 2, 5).unwrap();
        let deq_chan = dequantize_per_channel_i8(&q_chan);
        let err_chan_row1 = max_abs_error(&matrix[5..10], &deq_chan[5..10]);

        assert!(err_chan_row1 < 1e-3, "per-channel error too large: {err_chan_row1}");
        assert!(
            err_chan_row1 * 100.0 < err_tensor_row1,
            "expected >100x improvement on small-scale channel: chan={err_chan_row1} vs tensor={err_tensor_row1}"
        );
    }

    #[test]
    fn zero_tensor_quantization_is_stable_and_finite() {
        let zeros = [0.0_f32; 8];
        let q = quantize_symmetric_i8(&zeros);
        assert!(q.scale >= MIN_QUANT_SCALE);
        assert!(q.data.iter().all(|&b| b == 0));
        let deq = dequantize_symmetric_i8(&q);
        assert!(deq.iter().all(|&v| v == 0.0 && v.is_finite()));
    }

    #[test]
    fn validation_errors_fail_closed() {
        assert_eq!(
            split_binary_to_multiclass_logits([0.0, 1.0], 0),
            Err(KdError::InvalidSubclassCount)
        );
        assert_eq!(
            kl_divergence_kd_loss(&[0.0, 1.0], &[0.0, 1.0], 0.0),
            Err(KdError::InvalidTemperature)
        );
        assert_eq!(
            kl_divergence_kd_loss(&[0.0], &[0.0, 1.0], 2.0),
            Err(KdError::ShapeMismatch {
                student: 1,
                teacher: 2
            })
        );
        assert_eq!(
            combined_kd_ce_loss(&[0.0, 1.0], &[0.0, 1.0], 2, 2.0, 0.5),
            Err(KdError::LabelOutOfRange {
                label: 2,
                num_classes: 2
            })
        );
        assert_eq!(
            combined_kd_ce_loss(&[0.0, 1.0], &[0.0, 1.0], 0, 2.0, 1.5),
            Err(KdError::InvalidAlpha)
        );
        assert_eq!(
            quantize_per_channel_i8(&[1.0, 2.0, 3.0], 2, 2),
            Err(KdError::MatrixDimensionMismatch {
                expected: 4,
                actual: 3
            })
        );
    }
}
