// SPDX-License-Identifier: Apache-2.0
//! One-dimensional convolution over `[time][channel]` rows. A kernel laid out `[out][tap][in]` turns every output step
//! into one matrix row against the window of input behind it, so a convolution is a matrix product over gathered
//! windows; a transposed convolution is the same with its output steps folded into the rows.

use anyhow::{ensure, Result};

use super::kern::{add_bias, Mat};
use super::store::Store;

pub struct Conv {
    /// `[out * up][taps * in]`.
    w: Mat,
    b: Vec<f32>,
    pub taps: usize,
    pub dilation: usize,
    pub stride: usize,
    pub inp: usize,
    /// Channels out, and output steps per input step (1 but for a transposed convolution).
    pub out: usize,
    pub up: usize,
}

impl Conv {
    /// `<name>.weight` in upstream's `[out][in][tap]`, with `<name>.bias` where the file has one.
    pub fn load(s: &Store, name: &str, inp: usize, out: usize, taps: usize, dilation: usize, stride: usize) -> Result<Conv> {
        let w = s.f32s(&format!("{name}.weight"), &[out, inp, taps])?;
        let mut v = vec![0.0; w.len()];
        for o in 0..out {
            for i in 0..inp {
                for k in 0..taps {
                    v[(o * taps + k) * inp + i] = w[(o * inp + i) * taps + k];
                }
            }
        }
        let b = bias(s, name, out)?;
        Ok(Conv { w: Mat::from_f32(out, taps * inp, v), b, taps, dilation, stride, inp, out, up: 1 })
    }

    /// A transposed convolution, `<name>.weight` in upstream's `[in][out][tap]`, its kernel a whole number of strides:
    /// output step `t * up + p` is the input at `t` through tap `p`, plus the input at `t - 1` through tap `p + up`, and
    /// so on back. Cut to `up` steps an input step, as the causal codec cuts it.
    pub fn load_transposed(s: &Store, name: &str, inp: usize, out: usize, kernel: usize, up: usize) -> Result<Conv> {
        ensure!(kernel.is_multiple_of(up), "voice: {name}: kernel {kernel} over stride {up}");
        let w = s.f32s(&format!("{name}.weight"), &[inp, out, kernel])?;
        let taps = kernel / up;
        let mut v = vec![0.0; w.len()];
        for p in 0..up {
            for o in 0..out {
                for back in 0..taps {
                    for i in 0..inp {
                        v[((p * out + o) * taps + taps - 1 - back) * inp + i] = w[(i * out + o) * kernel + back * up + p];
                    }
                }
            }
        }
        let b = bias(s, name, out)?;
        Ok(Conv { w: Mat::from_f32(up * out, taps * inp, v), b, taps, dilation: 1, stride: 1, inp, out, up })
    }

    /// Input rows a causal step looks back over, its own `stride` apart.
    pub fn reach(&self) -> usize {
        (self.taps - 1) * self.dilation + 1 - self.stride
    }

    /// Every step whose whole window lies inside `x`.
    pub fn valid(&self, x: &[f32]) -> Vec<f32> {
        let rows = x.len() / self.inp;
        assert_eq!(x.len(), rows * self.inp, "voice: a convolution of {} channels", self.inp);
        let span = (self.taps - 1) * self.dilation + 1;
        let t = if rows < span { 0 } else { (rows - span) / self.stride + 1 };
        let mut y = vec![0.0; t * self.out * self.up];
        if self.taps == 1 && self.stride == 1 {
            self.w.mul_windows(t, &mut y, |t0, n, _| Some(&x[t0 * self.inp..][..n * self.inp]));
        } else {
            self.w.mul_windows(t, &mut y, |t0, n, s| {
                s.clear();
                for t in t0..t0 + n {
                    for k in 0..self.taps {
                        s.extend_from_slice(&x[(t * self.stride + k * self.dilation) * self.inp..][..self.inp]);
                    }
                }
                None
            });
        }
        add_bias(&mut y, &self.b);
        y
    }

    /// The next rows of a causal stream: `past` holds the rows before them (none yet: silence) and is moved on.
    pub fn push(&self, past: &mut Vec<f32>, x: &[f32]) -> Vec<f32> {
        debug_assert_eq!(self.stride, 1);
        let keep = self.reach() * self.inp;
        if keep == 0 {
            return self.valid(x);
        }
        if past.is_empty() {
            past.resize(keep, 0.0);
        }
        past.extend_from_slice(x);
        let y = self.valid(past);
        past.drain(..past.len() - keep);
        y
    }

    /// A whole causal pass over `x`: `first` before it, zeros or its own first row, and the same behind it out to a full
    /// last stride.
    pub fn causal(&self, x: &[f32], edge: Edge) -> Vec<f32> {
        let rows = x.len() / self.inp;
        let extra = rows.div_ceil(self.stride) * self.stride - rows;
        let mut padded = Vec::with_capacity(x.len() + (self.reach() + extra) * self.inp);
        let pad = |v: &mut Vec<f32>, n: usize, row: &[f32]| match edge {
            Edge::Zero => v.resize(v.len() + n * self.inp, 0.0),
            Edge::Repeat => (0..n).for_each(|_| v.extend_from_slice(row)),
        };
        pad(&mut padded, self.reach(), &x[..self.inp]);
        padded.extend_from_slice(x);
        pad(&mut padded, extra, &x[x.len() - self.inp..]);
        self.valid(&padded)
    }

    /// A whole centred pass over `x`, its ends mirrored, as many rows out as in.
    pub fn same_reflect(&self, x: &[f32]) -> Vec<f32> {
        let rows = x.len() / self.inp;
        let total = (self.taps - 1) * self.dilation;
        if total == 0 {
            return self.valid(x);
        }
        let (left, right) = (total / 2, total - total / 2);
        let mut padded = Vec::with_capacity(x.len() + total * self.inp);
        let row = |r: usize| &x[r * self.inp..][..self.inp];
        (0..left).for_each(|i| padded.extend_from_slice(row(left - i)));
        padded.extend_from_slice(x);
        (0..right).for_each(|i| padded.extend_from_slice(row(rows - 2 - i)));
        self.valid(&padded)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Edge {
    Zero,
    Repeat,
}

fn bias(s: &Store, name: &str, out: usize) -> Result<Vec<f32>> {
    let b = format!("{name}.bias");
    if s.has(&b) { s.f32s(&b, &[out]) } else { Ok(Vec::new()) }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use safetensors::tensor::{serialize_to_file, Dtype, TensorView};

    pub fn vals(n: usize, k: u32) -> Vec<f32> {
        (0..n as u32).map(|i| (i.wrapping_mul(2_654_435_761).wrapping_add(k) >> 8) as f32 / 8_388_608.0 - 1.0).collect()
    }

    pub fn store(dir: &std::path::Path, ts: &[(&str, &[usize], Vec<f32>)]) -> Store {
        let raw: Vec<Vec<u8>> = ts.iter().map(|t| t.2.iter().flat_map(|v| v.to_le_bytes()).collect()).collect();
        let views: Vec<_> =
            ts.iter().zip(&raw).map(|(t, r)| (t.0, TensorView::new(Dtype::F32, t.1.to_vec(), r).unwrap())).collect();
        let p = dir.join("t.safetensors");
        serialize_to_file(views, None, &p).unwrap();
        Store::open(&p).unwrap()
    }

    /// The textbook sums, channel first, as upstream's layers are defined.
    #[test]
    fn convolutions_are_the_textbook_sums_whole_or_in_pieces() {
        let d = tempfile::tempdir().unwrap();
        let (ci, co, k, t) = (3, 5, 4, 23);
        let s = store(
            d.path(),
            &[
                ("c.weight", &[co, ci, k], vals(co * ci * k, 1)),
                ("c.bias", &[co], vals(co, 2)),
                ("u.weight", &[ci, co, 6], vals(ci * co * 6, 3)),
                ("u.bias", &[co], vals(co, 4)),
            ],
        );
        let x = vals(t * ci, 9);
        let w = s.f32s("c.weight", &[co, ci, k]).unwrap();
        let b = s.f32s("c.bias", &[co]).unwrap();
        for (dil, stride) in [(1, 1), (3, 1), (1, 2), (1, 4)] {
            let c = Conv::load(&s, "c", ci, co, k, dil, stride).unwrap();
            let y = c.causal(&x, Edge::Zero);
            let steps = t.div_ceil(stride);
            assert_eq!(y.len(), steps * co, "dilation {dil} stride {stride}");
            for n in 0..steps {
                for o in 0..co {
                    let mut want = b[o];
                    for tap in 0..k {
                        let at = (n * stride + tap * dil) as isize - c.reach() as isize;
                        if (0..t as isize).contains(&at) {
                            want += (0..ci).map(|i| w[(o * ci + i) * k + tap] * x[at as usize * ci + i]).sum::<f32>();
                        }
                    }
                    assert!((y[n * co + o] - want).abs() < 1e-5, "dilation {dil} stride {stride} step {n}");
                }
            }
            if stride == 1 {
                let mut past = Vec::new();
                let pieces: Vec<f32> = [0..1, 1..2, 2..9, 9..t]
                    .into_iter()
                    .flat_map(|r| c.push(&mut past, &x[r.start * ci..r.end * ci]))
                    .collect();
                assert_eq!(pieces, y);
            }
        }
        let u = Conv::load_transposed(&s, "u", ci, co, 6, 3).unwrap();
        let (w, b) = (s.f32s("u.weight", &[ci, co, 6]).unwrap(), s.f32s("u.bias", &[co]).unwrap());
        let mut want = vec![0f32; (t - 1) * 3 * co + 6 * co];
        for n in 0..t {
            for i in 0..ci {
                for o in 0..co {
                    (0..6).for_each(|p| want[(n * 3 + p) * co + o] += x[n * ci + i] * w[(i * co + o) * 6 + p]);
                }
            }
        }
        let y = u.push(&mut Vec::new(), &x);
        assert_eq!(y.len(), t * 3 * co);
        for (i, v) in y.iter().enumerate() {
            assert!((v - want[i] - b[i % co]).abs() < 1e-5, "{i}");
        }
    }

    #[test]
    fn a_centred_pass_mirrors_its_ends() {
        let d = tempfile::tempdir().unwrap();
        let s = store(d.path(), &[("c.weight", &[1, 1, 3], vec![1.0, 10.0, 100.0])]);
        let c = Conv::load(&s, "c", 1, 1, 3, 2, 1).unwrap();
        let y = c.same_reflect(&[1.0, 2.0, 3.0, 4.0, 5.0]);
        assert_eq!(y, [3.0 + 10.0 + 300.0, 2.0 + 20.0 + 400.0, 1.0 + 30.0 + 500.0, 2.0 + 40.0 + 400.0, 3.0 + 50.0 + 300.0]);
    }
}
