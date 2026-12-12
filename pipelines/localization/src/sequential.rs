//! Sequential detection of a slowly growing inconsistency in a stream of
//! χ² statistics, e.g. the normalized innovation squared (NIS) of each map
//! fix against the odometry.
//!
//! A per-fix gate catches a fix that is far off. It cannot catch a run of
//! fixes that are each only somewhat inconsistent, as when the odometry's
//! scale drifts, the map pose slowly slides off, or a covariance is
//! systematically too optimistic: each NIS stays under the gate, but too many
//! are large. Page's CUSUM (Page 1954; Basseville & Nikiforov 1993, §2.2) on
//! the log-likelihood ratio of a variance change accumulates that evidence:
//!
//! - under H0 the statistic is χ²(k);
//! - under H1 it is `s · χ²(k)`, the innovations `sqrt(s)` times larger than
//!   their covariance says;
//! - each statistic adds `ℓ = −(k/2) ln s + (x/2)(1 − 1/s)` to
//!   `S = max(0, S + ℓ)`, and `S > h` is an alarm.
//!
//! `ℓ` grows linearly in `x`, so one gross outlier would raise an alarm on its
//! own; that is the per-fix gate's job. `x` is clipped at `clip` (the gate's
//! threshold), which caps a single statistic's contribution, so an alarm takes
//! a run of evidence. The mean run length to a false alarm grows about as
//! `exp(h)`; see the tests for measured values.

/// [`ChiSquareCusum`]'s tuning.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChiSquareCusumConfig {
    /// Degrees of freedom of each statistic.
    pub degrees_of_freedom: f64,
    /// Variance inflation `s > 1` the detector is tuned to.
    pub variance_ratio: f64,
    /// Alarm threshold `h`.
    pub threshold: f64,
    /// Each statistic is clipped at this before it counts (`f64::INFINITY`:
    /// no clipping).
    pub clip: f64,
}

impl ChiSquareCusumConfig {
    /// For NIS of position and yaw (4 degrees of freedom), tuned to
    /// innovations twice their covariance's size (`s = 4`), `h = 10`, clipped
    /// at the χ²(4) 0.999 quantile.
    pub fn nis4() -> Self {
        Self {
            degrees_of_freedom: 4.0,
            variance_ratio: 4.0,
            threshold: 10.0,
            clip: crate::chi_square_quantile(0.999, 4.0),
        }
    }

    /// The increment `ℓ(x)` with clipping.
    pub fn log_likelihood_ratio(&self, statistic: f64) -> f64 {
        let s = self.variance_ratio;
        let x = statistic.min(self.clip).max(0.0);
        -0.5 * self.degrees_of_freedom * s.ln() + 0.5 * x * (1.0 - s.recip())
    }

    /// Whether the configuration is usable.
    pub fn is_valid(&self) -> bool {
        self.degrees_of_freedom > 0.0
            && self.variance_ratio > 1.0
            && self.variance_ratio.is_finite()
            && self.threshold > 0.0
            && self.threshold.is_finite()
            && self.clip > 0.0
    }
}

/// Page's CUSUM on χ² statistics; see the module docs.
#[derive(Clone, Debug, PartialEq)]
pub struct ChiSquareCusum {
    config: ChiSquareCusumConfig,
    statistic: f64,
    /// Statistics added since the last reset or alarm.
    samples: usize,
}

impl ChiSquareCusum {
    pub fn new(config: ChiSquareCusumConfig) -> Self {
        Self {
            config,
            statistic: 0.0,
            samples: 0,
        }
    }

    pub const fn config(&self) -> &ChiSquareCusumConfig {
        &self.config
    }

    /// The decision statistic `S`.
    pub const fn statistic(&self) -> f64 {
        self.statistic
    }

    /// Statistics added since the last reset or alarm.
    pub const fn samples(&self) -> usize {
        self.samples
    }

    /// Adds one statistic; `true` is an alarm, after which `S` restarts at 0.
    /// A NaN statistic counts as the clip value.
    pub fn update(&mut self, statistic: f64) -> bool {
        let statistic = if statistic.is_nan() {
            self.config.clip
        } else {
            statistic
        };
        self.statistic = (self.statistic + self.config.log_likelihood_ratio(statistic)).max(0.0);
        self.samples += 1;
        if self.statistic > self.config.threshold {
            self.reset();
            return true;
        }
        false
    }

    /// Forgets the evidence (e.g. after the estimate it watches was reset).
    pub fn reset(&mut self) {
        self.statistic = 0.0;
        self.samples = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic Gaussian numbers (xorshift, Box-Muller).
    struct Rng(u64);
    impl Rng {
        fn uniform(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        }
        fn gaussian(&mut self) -> f64 {
            let (u, v) = (self.uniform(), self.uniform());
            (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
        }
        /// `scale · χ²(4)`.
        fn chi2_4(&mut self, scale: f64) -> f64 {
            scale * (0..4).map(|_| self.gaussian().powi(2)).sum::<f64>()
        }
    }

    /// Mean number of statistics to the first alarm, over `runs` runs of at
    /// most `cap` statistics each, and the share of runs that alarmed.
    fn run_length(scale: f64, runs: usize, cap: usize, seed: u64) -> (f64, f64) {
        let mut rng = Rng(seed);
        let (mut total, mut alarmed) = (0usize, 0usize);
        for _ in 0..runs {
            let mut cusum = ChiSquareCusum::new(ChiSquareCusumConfig::nis4());
            let mut length = cap;
            for k in 0..cap {
                if cusum.update(rng.chi2_4(scale)) {
                    length = k + 1;
                    alarmed += 1;
                    break;
                }
            }
            total += length;
        }
        (total as f64 / runs as f64, alarmed as f64 / runs as f64)
    }

    #[test]
    fn consistent_statistics_rarely_alarm() {
        // H0: 200 runs of 2,000 fixes each (about 7 minutes at 5 Hz).
        let (_, alarmed) = run_length(1.0, 200, 2_000, 0x2545_f491_4f6c_dd1d);
        eprintln!("H0: {:.1}% of 2,000-fix runs alarmed", 100.0 * alarmed);
        assert!(alarmed < 0.05, "{alarmed}");
    }

    #[test]
    fn inflated_statistics_alarm_within_a_few_fixes() {
        for (scale, max_delay) in [(4.0, 8.0), (2.0, 60.0)] {
            let (delay, alarmed) = run_length(scale, 500, 2_000, 99);
            eprintln!("variance x{scale}: mean delay {delay:.1} fixes");
            assert_eq!(alarmed, 1.0);
            assert!(delay < max_delay, "x{scale}: {delay}");
        }
    }

    #[test]
    fn variance_x2_slips_through_a_consecutive_rejection_rule() {
        // The per-fix gate at the 0.999 quantile with "3 rejected in a row"
        // (`recover_after`) almost never fires at twice the variance, where
        // the CUSUM fires within tens of fixes (above).
        let gate = crate::chi_square_quantile(0.999, 4.0);
        let mut rng = Rng(7);
        let (mut in_a_row, mut fired) = (0, 0);
        for _ in 0..20_000 {
            if rng.chi2_4(2.0) > gate {
                in_a_row += 1;
                if in_a_row == 3 {
                    fired += 1;
                    in_a_row = 0;
                }
            } else {
                in_a_row = 0;
            }
        }
        eprintln!("variance x2: 3-in-a-row fired {fired} times in 20,000 fixes");
        assert!(fired <= 5, "{fired}");
    }

    #[test]
    fn one_gross_outlier_does_not_alarm_but_three_do() {
        let mut cusum = ChiSquareCusum::new(ChiSquareCusumConfig::nis4());
        assert!(!cusum.update(1e6));
        assert!(!cusum.update(4.0));
        let mut cusum = ChiSquareCusum::new(ChiSquareCusumConfig::nis4());
        assert!(!cusum.update(1e6) && !cusum.update(1e6));
        assert!(cusum.update(1e6));
        assert_eq!(cusum.statistic(), 0.0);
        assert!(!cusum.update(f64::NAN));
        assert!(ChiSquareCusumConfig::nis4().is_valid());
        assert!(!ChiSquareCusumConfig {
            variance_ratio: 1.0,
            ..ChiSquareCusumConfig::nis4()
        }
        .is_valid());
    }
}
