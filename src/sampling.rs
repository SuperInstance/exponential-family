//! Sampling from exponential family distributions.
//!
//! Simple sampling using the inverse CDF method and specialized algorithms.
//! No external random number dependency — uses a simple xorshift PRNG.

use crate::family::{
    Bernoulli, Categorical, Gamma, Normal, Poisson,
};

/// A simple xorshift64 PRNG for reproducible sampling without external deps.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Rng {
    state: u64,
}

impl Rng {
    /// Create a new PRNG with the given seed.
    pub fn new(seed: u64) -> Self {
        assert!(seed != 0, "seed must be non-zero");
        Self { state: seed }
    }

    /// Create a PRNG with a default seed.
    pub fn with_seed() -> Self {
        Self::new(0x1234567890ABCDEFu64)
    }

    /// Generate a uniform random number in [0, 1).
    pub fn uniform(&mut self) -> f64 {
        self.state ^= self.state << 13;
        self.state ^= self.state >> 7;
        self.state ^= self.state << 17;
        (self.state >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Generate a standard Normal sample using the Box-Muller transform.
    pub fn standard_normal(&mut self) -> f64 {
        let u1 = self.uniform().max(1e-15);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    /// Generate an exponential(λ=1) sample.
    pub fn exponential(&mut self) -> f64 {
        -self.uniform().max(1e-15).ln()
    }
}

/// Trait for sampling from distributions.
pub trait DistributionSampler {
    /// The sample type.
    type Sample;

    /// Draw a single sample.
    fn sample(&self, rng: &mut Rng) -> Self::Sample;

    /// Draw n samples.
    fn sample_n(&self, rng: &mut Rng, n: usize) -> Vec<Self::Sample> {
        (0..n).map(|_| self.sample(rng)).collect()
    }
}

impl DistributionSampler for Normal {
    type Sample = f64;

    fn sample(&self, rng: &mut Rng) -> f64 {
        let z = rng.standard_normal();
        self.mu + self.sigma2.sqrt() * z
    }
}

impl DistributionSampler for Bernoulli {
    type Sample = u8;

    fn sample(&self, rng: &mut Rng) -> u8 {
        if rng.uniform() < self.p { 1 } else { 0 }
    }
}

impl DistributionSampler for Poisson {
    type Sample = u64;

    fn sample(&self, rng: &mut Rng) -> u64 {
        // Knuth's algorithm for Poisson sampling
        let l = (-self.lambda).exp();
        let mut k = 0u64;
        let mut p = 1.0;
        loop {
            p *= rng.uniform();
            if p <= l { break; }
            k += 1;
        }
        k
    }
}

impl DistributionSampler for Gamma {
    type Sample = f64;

    fn sample(&self, rng: &mut Rng) -> f64 {
        // Marsaglia and Tsang's method for alpha >= 1
        let alpha = if self.alpha < 1.0 {
            self.alpha + 1.0 // boost, fix below
        } else {
            self.alpha
        };
        let d = alpha - 1.0 / 3.0;
        let c = (9.0 * d).recip().sqrt();

        let x = loop {
            let normal = rng.standard_normal();
            let v = (1.0 + c * normal).powi(3);
            if v > 0.0 {
                let u = rng.uniform();
                if u < 1.0 - 0.0331 * normal.powi(4).powi(2) ||
                   u.ln() < 0.5 * normal * normal + d - d * v.ln() + d * v - 1.0 {
                    break d * v / self.beta;
                }
            }
        };

        if self.alpha < 1.0 {
            x * rng.uniform().powf(1.0 / self.alpha)
        } else {
            x
        }
    }
}

impl DistributionSampler for Categorical {
    type Sample = usize;

    fn sample(&self, rng: &mut Rng) -> usize {
        let u = rng.uniform();
        let mut cumsum = 0.0;
        for (i, &p) in self.probs.iter().enumerate() {
            cumsum += p;
            if u < cumsum {
                return i;
            }
        }
        self.probs.len() - 1 // fallback for floating point edge case
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normal_sample_statistics() {
        let n = Normal::new(5.0, 2.0);
        let mut rng = Rng::new(42);
        let samples = n.sample_n(&mut rng, 10000);
        let mean = samples.iter().sum::<f64>() / samples.len() as f64;
        let var = samples.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / samples.len() as f64;
        assert!((mean - 5.0).abs() < 0.1, "mean should be ~5.0, got {mean}");
        assert!((var - 2.0).abs() < 0.15, "variance should be ~2.0, got {var}");
    }

    #[test]
    fn bernoulli_sample_frequency() {
        let b = Bernoulli::new(0.3);
        let mut rng = Rng::new(42);
        let samples = b.sample_n(&mut rng, 10000);
        let ones = samples.iter().filter(|&&x| x == 1).count() as f64;
        let freq = ones / samples.len() as f64;
        assert!((freq - 0.3).abs() < 0.03, "frequency should be ~0.3, got {freq}");
    }

    #[test]
    fn poisson_sample_mean() {
        let p = Poisson::new(5.0);
        let mut rng = Rng::new(42);
        let samples = p.sample_n(&mut rng, 10000);
        let mean = samples.iter().map(|&x| x as f64).sum::<f64>() / samples.len() as f64;
        assert!((mean - 5.0).abs() < 0.15, "mean should be ~5.0, got {mean}");
    }

    #[test]
    fn categorical_sample_frequencies() {
        let c = Categorical::new(vec![0.2, 0.3, 0.5]);
        let mut rng = Rng::new(42);
        let samples = c.sample_n(&mut rng, 10000);
        let mut counts = vec![0usize; 3];
        for &x in &samples { counts[x] += 1; }
        for (i, &count) in counts.iter().enumerate() {
            let freq = count as f64 / samples.len() as f64;
            assert!((freq - c.probs[i]).abs() < 0.03, "category {i} freq {freq} vs expected {}", c.probs[i]);
        }
    }

    #[test]
    fn gamma_sample_positive() {
        let g = Gamma::new(2.0, 1.0);
        let mut rng = Rng::new(42);
        for _ in 0..1000 {
            let x = g.sample(&mut rng);
            assert!(x > 0.0, "Gamma samples must be positive");
        }
    }

    #[test]
    fn gamma_sample_mean() {
        let g = Gamma::new(3.0, 2.0); // mean = alpha/beta = 1.5
        let mut rng = Rng::new(42);
        let samples = g.sample_n(&mut rng, 10000);
        let mean = samples.iter().sum::<f64>() / samples.len() as f64;
        assert!((mean - 1.5).abs() < 0.1, "mean should be ~1.5, got {mean}");
    }

    #[test]
    fn rng_deterministic() {
        let mut rng1 = Rng::new(123);
        let mut rng2 = Rng::new(123);
        for _ in 0..100 {
            assert_eq!(rng1.uniform(), rng2.uniform());
        }
    }

    #[test]
    fn rng_uniform_range() {
        let mut rng = Rng::new(42);
        for _ in 0..10000 {
            let u = rng.uniform();
            assert!(u >= 0.0 && u < 1.0, "uniform must be in [0,1), got {u}");
        }
    }

    #[test]
    fn sample_then_fit_roundtrip() {
        // Sample from Normal(5.0, 2.0), fit MLE, check recovery
        use crate::fitting::MleFit;
        let n = Normal::new(5.0, 2.0);
        let mut rng = Rng::new(42);
        let samples = n.sample_n(&mut rng, 5000);
        let fit = Normal::fit_mle(&samples).unwrap();
        assert!((fit.dist.mu - 5.0).abs() < 0.15, "recovered mu: {}", fit.dist.mu);
        assert!((fit.dist.sigma2 - 2.0).abs() < 0.2, "recovered sigma2: {}", fit.dist.sigma2);
    }
}
