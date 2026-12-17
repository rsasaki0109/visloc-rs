//! The verifier of `docs/object_pipeline_plan.md` (Phase 2): a small
//! two-layer perceptron that takes the features of one object track and
//! returns the probability that it is a real object.
//!
//! The network is small enough to train here, on a CPU, in milliseconds:
//! inputs standardized with the training set's mean and deviation, one
//! hidden layer of `tanh` units, a sigmoid output, binary cross-entropy with
//! weight decay, full-batch Adam. Initialization is seeded, so a fit is
//! repeatable.

/// Settings of [`Verifier::fit`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VerifierParams {
    /// Hidden units (16).
    pub hidden: usize,
    /// Full-batch Adam steps (2000).
    pub epochs: usize,
    /// Adam's step size (0.01).
    pub learning_rate: f64,
    /// L2 weight decay on the weights, not the biases (1e-3).
    pub weight_decay: f64,
    /// Weigh the classes equally, whatever their counts (true).
    pub balance: bool,
    /// Seed of the initial weights.
    pub seed: u64,
}

impl Default for VerifierParams {
    fn default() -> Self {
        Self {
            hidden: 16,
            epochs: 2000,
            learning_rate: 0.01,
            weight_decay: 1e-3,
            balance: true,
            seed: 1,
        }
    }
}

/// A trained verifier.
#[derive(Debug, Clone, PartialEq)]
pub struct Verifier {
    mean: Vec<f64>,
    scale: Vec<f64>,
    /// Hidden x inputs, row-major.
    w1: Vec<f64>,
    b1: Vec<f64>,
    w2: Vec<f64>,
    b2: f64,
}

/// A small deterministic generator for the initial weights.
struct SplitMix(u64);

impl SplitMix {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Uniform in (-a, a).
    fn uniform(&mut self, a: f64) -> f64 {
        (2.0 * self.next() - 1.0) * a
    }
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

impl Verifier {
    /// Train on `features` (one row per track, all the same length) and
    /// whether each is real. `None` without both classes or with ragged
    /// rows.
    pub fn fit(features: &[Vec<f64>], real: &[bool], params: &VerifierParams) -> Option<Self> {
        let n = features.len();
        let d = features.first()?.len();
        if n != real.len() || d == 0 || features.iter().any(|f| f.len() != d) {
            return None;
        }
        let positives = real.iter().filter(|r| **r).count();
        if positives == 0 || positives == n {
            return None;
        }
        let mut mean = vec![0.0; d];
        for f in features {
            for (m, x) in mean.iter_mut().zip(f) {
                *m += x / n as f64;
            }
        }
        let mut scale = vec![0.0; d];
        for f in features {
            for k in 0..d {
                scale[k] += (f[k] - mean[k]).powi(2) / n as f64;
            }
        }
        for s in &mut scale {
            *s = if *s > 1e-12 { s.sqrt() } else { 1.0 };
        }
        let x: Vec<Vec<f64>> = features
            .iter()
            .map(|f| (0..d).map(|k| (f[k] - mean[k]) / scale[k]).collect())
            .collect();
        let weight = |r: bool| -> f64 {
            if !params.balance {
                1.0 / n as f64
            } else if r {
                0.5 / positives as f64
            } else {
                0.5 / (n - positives) as f64
            }
        };

        let h = params.hidden.max(1);
        let mut rng = SplitMix(params.seed);
        let a1 = (6.0 / (d + h) as f64).sqrt();
        let a2 = (6.0 / (h + 1) as f64).sqrt();
        let mut v = Self {
            mean,
            scale,
            w1: (0..h * d).map(|_| rng.uniform(a1)).collect(),
            b1: vec![0.0; h],
            w2: (0..h).map(|_| rng.uniform(a2)).collect(),
            b2: 0.0,
        };
        // Parameters as one vector for Adam: w1, b1, w2, b2.
        let size = h * d + h + h + 1;
        let (mut m1, mut m2) = (vec![0.0; size], vec![0.0; size]);
        let (beta1, beta2, eps) = (0.9, 0.999, 1e-8);
        let mut hidden = vec![0.0; h];
        for step in 1..=params.epochs {
            let mut g = vec![0.0; size];
            for (xi, &ri) in x.iter().zip(real) {
                for (j, a) in hidden.iter_mut().enumerate() {
                    let z: f64 = v.b1[j]
                        + v.w1[j * d..(j + 1) * d]
                            .iter()
                            .zip(xi)
                            .map(|(w, x)| w * x)
                            .sum::<f64>();
                    *a = z.tanh();
                }
                let p = sigmoid(v.b2 + v.w2.iter().zip(&hidden).map(|(w, a)| w * a).sum::<f64>());
                // d(cross-entropy)/d(logit) = p - y.
                let e = (p - if ri { 1.0 } else { 0.0 }) * weight(ri);
                for j in 0..h {
                    g[h * d + h + j] += e * hidden[j];
                    let back = e * v.w2[j] * (1.0 - hidden[j] * hidden[j]);
                    g[h * d + j] += back;
                    for k in 0..d {
                        g[j * d + k] += back * xi[k];
                    }
                }
                g[size - 1] += e;
            }
            for (gk, w) in g.iter_mut().zip(&v.w1) {
                *gk += params.weight_decay * w;
            }
            for j in 0..h {
                g[h * d + h + j] += params.weight_decay * v.w2[j];
            }
            let (c1, c2) = (1.0 - beta_pow(beta1, step), 1.0 - beta_pow(beta2, step));
            for k in 0..size {
                m1[k] = beta1 * m1[k] + (1.0 - beta1) * g[k];
                m2[k] = beta2 * m2[k] + (1.0 - beta2) * g[k] * g[k];
                let delta = params.learning_rate * (m1[k] / c1) / ((m2[k] / c2).sqrt() + eps);
                let target = if k < h * d {
                    &mut v.w1[k]
                } else if k < h * d + h {
                    &mut v.b1[k - h * d]
                } else if k < size - 1 {
                    &mut v.w2[k - h * d - h]
                } else {
                    &mut v.b2
                };
                *target -= delta;
            }
        }
        Some(v)
    }

    /// The number of features the verifier takes.
    pub fn inputs(&self) -> usize {
        self.mean.len()
    }

    /// The verifier as text: its sizes, then each array on its own line,
    /// every number written so that [`Verifier::from_text`] reads it back
    /// exactly.
    pub fn to_text(&self) -> String {
        let line = |name: &str, values: &[f64]| {
            let values: Vec<String> = values.iter().map(|v| format!("{v:?}")).collect();
            format!("{name} {}\n", values.join(" "))
        };
        format!("inputs {}\nhidden {}\n", self.mean.len(), self.b1.len())
            + &line("mean", &self.mean)
            + &line("scale", &self.scale)
            + &line("w1", &self.w1)
            + &line("b1", &self.b1)
            + &line("w2", &self.w2)
            + &line("b2", &[self.b2])
    }

    /// Reads what [`Verifier::to_text`] writes. `None` when a line is
    /// missing or malformed, or an array has the wrong length.
    pub fn from_text(text: &str) -> Option<Self> {
        let mut lines = text.lines();
        let mut next = |name: &str| -> Option<Vec<f64>> {
            let line = lines.next()?;
            let rest = line.strip_prefix(name)?.strip_prefix(' ')?;
            rest.split(' ').map(|v| v.parse().ok()).collect()
        };
        let size = |v: Vec<f64>| -> Option<usize> {
            (v.len() == 1 && v[0] >= 1.0 && v[0].fract() == 0.0).then_some(v[0] as usize)
        };
        let inputs = size(next("inputs")?)?;
        let hidden = size(next("hidden")?)?;
        let v = Self {
            mean: next("mean")?,
            scale: next("scale")?,
            w1: next("w1")?,
            b1: next("b1")?,
            w2: next("w2")?,
            b2: *next("b2")?.first()?,
        };
        (v.mean.len() == inputs
            && v.scale.len() == inputs
            && v.w1.len() == inputs * hidden
            && v.b1.len() == hidden
            && v.w2.len() == hidden)
            .then_some(v)
    }

    /// The probability that a track with these features is real.
    pub fn predict(&self, features: &[f64]) -> f64 {
        let d = self.mean.len();
        let x: Vec<f64> = (0..d)
            .map(|k| {
                (features.get(k).copied().unwrap_or(self.mean[k]) - self.mean[k]) / self.scale[k]
            })
            .collect();
        let logit = self.b2
            + self
                .w2
                .iter()
                .enumerate()
                .map(|(j, w)| {
                    let z: f64 = self.b1[j]
                        + self.w1[j * d..(j + 1) * d]
                            .iter()
                            .zip(&x)
                            .map(|(w, x)| w * x)
                            .sum::<f64>();
                    w * z.tanh()
                })
                .sum::<f64>();
        sigmoid(logit)
    }
}

fn beta_pow(beta: f64, step: usize) -> f64 {
    beta.powi(step.min(i32::MAX as usize) as i32)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data(n: usize, seed: u64) -> (Vec<Vec<f64>>, Vec<bool>) {
        let mut rng = SplitMix(seed);
        let mut x = Vec::new();
        let mut y = Vec::new();
        for _ in 0..n {
            // Real inside a disc, plus a feature on another scale that is noise.
            let (a, b) = (rng.uniform(2.0), rng.uniform(2.0));
            x.push(vec![a, b, rng.uniform(1000.0)]);
            y.push((a * a + b * b).sqrt() < 1.2);
        }
        (x, y)
    }

    #[test]
    fn learns_a_boundary_no_line_draws_alone() {
        let (x, y) = data(600, 3);
        let v = Verifier::fit(&x, &y, &VerifierParams::default()).expect("trained");
        let (tx, ty) = data(400, 4);
        let right = tx
            .iter()
            .zip(&ty)
            .filter(|(f, r)| (v.predict(f) > 0.5) == **r)
            .count();
        assert!(
            right as f64 / tx.len() as f64 > 0.9,
            "accuracy {right} / 400"
        );
    }

    #[test]
    fn text_round_trips_exactly() {
        let (x, y) = data(100, 6);
        let p = VerifierParams {
            epochs: 50,
            ..VerifierParams::default()
        };
        let v = Verifier::fit(&x, &y, &p).expect("trained");
        let read = Verifier::from_text(&v.to_text()).expect("read back");
        assert_eq!(read, v);
        assert_eq!(read.inputs(), 3);
        let text = v.to_text();
        assert!(Verifier::from_text(&text.replace("hidden 16", "hidden 15")).is_none());
        assert!(Verifier::from_text(&text.replace("b2 ", "b3 ")).is_none());
        assert!(Verifier::from_text("").is_none());
    }

    #[test]
    fn needs_both_classes() {
        let x = vec![vec![0.0], vec![1.0]];
        assert!(Verifier::fit(&x, &[true, true], &VerifierParams::default()).is_none());
        assert!(Verifier::fit(&x, &[true], &VerifierParams::default()).is_none());
    }

    #[test]
    fn is_repeatable() {
        let (x, y) = data(100, 5);
        let p = VerifierParams {
            epochs: 50,
            ..VerifierParams::default()
        };
        assert_eq!(Verifier::fit(&x, &y, &p), Verifier::fit(&x, &y, &p));
    }
}
