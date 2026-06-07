//! Core exponential family trait and distribution implementations.
//!
//! An exponential family has the density:
//!
//! ```text
//! p(x | θ) = h(x) · exp(θᵀ T(x) − A(θ))
//! ```
//!
//! where:
//! - `h(x)` is the base measure
//! - `θ` is the natural parameter
//! - `T(x)` is the sufficient statistic
//! - `A(θ)` is the log-partition function

use serde::{Deserialize, Serialize};

/// The core trait for exponential family distributions.
///
/// Every member of the exponential family is characterized by four components:
/// a base measure h(x), sufficient statistic T(x), natural parameter θ, and
/// log-partition function A(θ).
pub trait ExponentialFamily {
    /// The natural parameter type.
    type NaturalParam;

    /// The sufficient statistic type.
    type SufficientStat;

    /// The observation type.
    type Obs;

    /// Log-partition function A(θ).
    ///
    /// Normalizes the distribution: A(θ) = log ∫ h(x) exp(θᵀ T(x)) dx
    fn log_partition(theta: &Self::NaturalParam) -> f64;

    /// Sufficient statistic T(x).
    ///
    /// Captures all information about θ that the data provides.
    fn sufficient_statistic(x: &Self::Obs) -> Self::SufficientStat;

    /// Base measure h(x).
    ///
    /// The non-exponential part of the density.
    fn base_measure(x: &Self::Obs) -> f64;

    /// Natural parameter θ for this distribution's current parameterization.
    fn natural_param(&self) -> Self::NaturalParam;

    /// Log-probability log p(x | θ).
    fn log_prob(&self, x: &Self::Obs) -> f64 {
        let theta = self.natural_param();
        let t = Self::sufficient_statistic(x);
        let h = Self::base_measure(x);
        h + Self::dot(&theta, &t) - Self::log_partition(&theta)
    }

    /// Dot product θᵀ T(x) — default implementation for f64.
    fn dot(theta: &Self::NaturalParam, stat: &Self::SufficientStat) -> f64;
}

/// Identifies which exponential family a distribution belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DistributionFamily {
    Normal,
    Bernoulli,
    Poisson,
    Gamma,
    Categorical { k: usize },
}

// ---------------------------------------------------------------------------
// Normal distribution (known σ² for natural parameter form)
// ---------------------------------------------------------------------------

/// Normal distribution in exponential family form.
///
/// Natural parameters: θ₁ = μ/σ², θ₂ = −1/(2σ²)
/// Sufficient statistics: T₁(x) = x, T₂(x) = x²
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Normal {
    /// Mean μ.
    pub mu: f64,
    /// Variance σ².
    pub sigma2: f64,
}

/// Natural parameters for Normal: (θ₁, θ₂).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NormalNaturalParam {
    pub theta1: f64,
    pub theta2: f64,
}

/// Sufficient statistic for Normal: (x, x²).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NormalSuffStat {
    pub t1: f64,
    pub t2: f64,
}

impl Normal {
    pub fn new(mu: f64, sigma2: f64) -> Self {
        assert!(sigma2 > 0.0, "variance must be positive");
        Self { mu, sigma2 }
    }

    /// Convert to natural parameters.
    pub fn to_natural(&self) -> NormalNaturalParam {
        NormalNaturalParam {
            theta1: self.mu / self.sigma2,
            theta2: -1.0 / (2.0 * self.sigma2),
        }
    }

    /// Convert from natural parameters back to (μ, σ²).
    pub fn from_natural(np: &NormalNaturalParam) -> Self {
        assert!(np.theta2 < 0.0, "theta2 must be negative");
        let sigma2 = -1.0 / (2.0 * np.theta2);
        let mu = sigma2 * np.theta1;
        Self { mu, sigma2 }
    }
}

impl ExponentialFamily for Normal {
    type NaturalParam = NormalNaturalParam;
    type SufficientStat = NormalSuffStat;
    type Obs = f64;

    fn log_partition(theta: &Self::NaturalParam) -> f64 {
        // A(θ) = -θ₁²/(4θ₂) + ½ ln(−π/θ₂)
        let a = -theta.theta1 * theta.theta1 / (4.0 * theta.theta2);
        let b = 0.5 * (-std::f64::consts::PI / theta.theta2).ln();
        a + b
    }

    fn sufficient_statistic(x: &Self::Obs) -> Self::SufficientStat {
        NormalSuffStat { t1: *x, t2: x * x }
    }

    fn base_measure(_x: &Self::Obs) -> f64 {
        0.0 // absorbed into log-partition
    }

    fn natural_param(&self) -> Self::NaturalParam {
        self.to_natural()
    }

    fn dot(theta: &Self::NaturalParam, stat: &Self::SufficientStat) -> f64 {
        theta.theta1 * stat.t1 + theta.theta2 * stat.t2
    }
}

// ---------------------------------------------------------------------------
// Bernoulli distribution
// ---------------------------------------------------------------------------

/// Bernoulli distribution in exponential family form.
///
/// Natural parameter: θ = ln(p / (1−p)) (logit)
/// Sufficient statistic: T(x) = x
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Bernoulli {
    /// Success probability p ∈ (0, 1).
    pub p: f64,
}

/// Natural parameter for Bernoulli.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BernoulliNaturalParam {
    pub theta: f64,
}

/// Sufficient statistic for Bernoulli.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BernoulliSuffStat {
    pub t: f64,
}

impl Bernoulli {
    pub fn new(p: f64) -> Self {
        assert!((0.0..=1.0).contains(&p), "p must be in [0, 1]");
        Self { p }
    }

    pub fn to_natural(&self) -> BernoulliNaturalParam {
        BernoulliNaturalParam {
            theta: (self.p / (1.0 - self.p)).ln(),
        }
    }

    pub fn from_natural(np: &BernoulliNaturalParam) -> Self {
        let p = 1.0 / (1.0 + (-np.theta).exp());
        Self { p }
    }
}

impl ExponentialFamily for Bernoulli {
    type NaturalParam = BernoulliNaturalParam;
    type SufficientStat = BernoulliSuffStat;
    type Obs = u8;

    fn log_partition(theta: &Self::NaturalParam) -> f64 {
        // A(θ) = ln(1 + eᶿ)
        theta.theta.exp_1p().ln()
    }

    fn sufficient_statistic(x: &Self::Obs) -> Self::SufficientStat {
        BernoulliSuffStat { t: *x as f64 }
    }

    fn base_measure(_x: &Self::Obs) -> f64 {
        0.0 // h(x) = 1, in log-space = ln(1) = 0
    }

    fn natural_param(&self) -> Self::NaturalParam {
        self.to_natural()
    }

    fn dot(theta: &Self::NaturalParam, stat: &Self::SufficientStat) -> f64 {
        theta.theta * stat.t
    }
}

// ---------------------------------------------------------------------------
// Poisson distribution
// ---------------------------------------------------------------------------

/// Poisson distribution in exponential family form.
///
/// Natural parameter: θ = ln(λ)
/// Sufficient statistic: T(x) = x
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Poisson {
    /// Rate parameter λ > 0.
    pub lambda: f64,
}

/// Natural parameter for Poisson.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PoissonNaturalParam {
    pub theta: f64,
}

/// Sufficient statistic for Poisson.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PoissonSuffStat {
    pub t: f64,
}

impl Poisson {
    pub fn new(lambda: f64) -> Self {
        assert!(lambda > 0.0, "lambda must be positive");
        Self { lambda }
    }

    pub fn to_natural(&self) -> PoissonNaturalParam {
        PoissonNaturalParam {
            theta: self.lambda.ln(),
        }
    }

    pub fn from_natural(np: &PoissonNaturalParam) -> Self {
        Self {
            lambda: np.theta.exp(),
        }
    }
}

impl ExponentialFamily for Poisson {
    type NaturalParam = PoissonNaturalParam;
    type SufficientStat = PoissonSuffStat;
    type Obs = u64;

    fn log_partition(theta: &Self::NaturalParam) -> f64 {
        // A(θ) = eᶿ
        theta.theta.exp()
    }

    fn sufficient_statistic(x: &Self::Obs) -> Self::SufficientStat {
        PoissonSuffStat { t: *x as f64 }
    }

    fn base_measure(x: &Self::Obs) -> f64 {
        // h(x) = 1/x!
        let fact: f64 = (1..=*x as usize).fold(1.0, |acc, i| acc * i as f64);
        -fact.ln()
    }

    fn natural_param(&self) -> Self::NaturalParam {
        self.to_natural()
    }

    fn dot(theta: &Self::NaturalParam, stat: &Self::SufficientStat) -> f64 {
        theta.theta * stat.t
    }
}

// ---------------------------------------------------------------------------
// Gamma distribution
// ---------------------------------------------------------------------------

/// Gamma distribution in exponential family form (fixed shape α).
///
/// Natural parameters: θ₁ = α − 1 (for T₁ = ln x), θ₂ = −β (for T₂ = x)
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Gamma {
    /// Shape α > 0.
    pub alpha: f64,
    /// Rate β > 0.
    pub beta: f64,
}

/// Natural parameters for Gamma: (θ₁, θ₂).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GammaNaturalParam {
    pub theta1: f64,
    pub theta2: f64,
}

/// Sufficient statistic for Gamma: (ln x, x).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GammaSuffStat {
    pub t1: f64,
    pub t2: f64,
}

impl Gamma {
    pub fn new(alpha: f64, beta: f64) -> Self {
        assert!(alpha > 0.0 && beta > 0.0);
        Self { alpha, beta }
    }

    pub fn to_natural(&self) -> GammaNaturalParam {
        GammaNaturalParam {
            theta1: self.alpha - 1.0,
            theta2: -self.beta,
        }
    }

    pub fn from_natural_shape(np: &GammaNaturalParam, alpha: f64) -> Self {
        assert!(np.theta2 < 0.0);
        Self {
            alpha,
            beta: -np.theta2,
        }
    }
}

impl ExponentialFamily for Gamma {
    type NaturalParam = GammaNaturalParam;
    type SufficientStat = GammaSuffStat;
    type Obs = f64;

    fn log_partition(theta: &Self::NaturalParam) -> f64 {
        // A(θ) = α ln Γ(α) − α ln(−θ₂)  where α = θ₁ + 1
        let alpha = theta.theta1 + 1.0;
        let gamma_val = gamma_fn(alpha);
        alpha * gamma_val.ln() - alpha * (-theta.theta2).ln()
    }

    fn sufficient_statistic(x: &Self::Obs) -> Self::SufficientStat {
        GammaSuffStat { t1: x.ln(), t2: *x }
    }

    fn base_measure(_x: &Self::Obs) -> f64 {
        0.0 // absorbed
    }

    fn natural_param(&self) -> Self::NaturalParam {
        self.to_natural()
    }

    fn dot(theta: &Self::NaturalParam, stat: &Self::SufficientStat) -> f64 {
        theta.theta1 * stat.t1 + theta.theta2 * stat.t2
    }
}

// ---------------------------------------------------------------------------
// Categorical distribution
// ---------------------------------------------------------------------------

/// Categorical distribution over {0, 1, ..., k−1} in exponential family form.
///
/// Uses the overparameterized form with k natural parameters θ₁, ..., θₖ.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Categorical {
    /// Probabilities (length k, sum to 1).
    pub probs: Vec<f64>,
}

/// Natural parameters for Categorical.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CategoricalNaturalParam {
    pub thetas: Vec<f64>,
}

/// Sufficient statistic for Categorical: one-hot encoding.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CategoricalSuffStat {
    pub indicators: Vec<f64>,
}

impl Categorical {
    pub fn new(probs: Vec<f64>) -> Self {
        let sum: f64 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-10, "probs must sum to 1");
        assert!(
            probs.iter().all(|p| *p >= 0.0),
            "probs must be non-negative"
        );
        Self { probs }
    }

    pub fn k(&self) -> usize {
        self.probs.len()
    }

    pub fn to_natural(&self) -> CategoricalNaturalParam {
        CategoricalNaturalParam {
            thetas: self.probs.iter().map(|p| p.ln()).collect(),
        }
    }

    pub fn from_natural(np: &CategoricalNaturalParam) -> Self {
        let max_theta = np.thetas.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let sum: f64 = np.thetas.iter().map(|t| (t - max_theta).exp()).sum();
        let probs: Vec<f64> = np
            .thetas
            .iter()
            .map(|t| (t - max_theta).exp() / sum)
            .collect();
        Self { probs }
    }
}

impl ExponentialFamily for Categorical {
    type NaturalParam = CategoricalNaturalParam;
    type SufficientStat = CategoricalSuffStat;
    type Obs = usize;

    fn log_partition(theta: &Self::NaturalParam) -> f64 {
        // A(θ) = ln Σᵢ eθⁱ  (log-sum-exp)
        let max = theta
            .thetas
            .iter()
            .cloned()
            .fold(f64::NEG_INFINITY, f64::max);
        max + theta
            .thetas
            .iter()
            .map(|t| (t - max).exp())
            .sum::<f64>()
            .ln()
    }

    fn sufficient_statistic(x: &Self::Obs) -> Self::SufficientStat {
        // Minimal indicator (length 1) — for proper one-hot with known k,
        // use the SufficientStatistic trait with (obs, k) tuple
        CategoricalSuffStat {
            indicators: vec![if *x == 0 { 1.0 } else { 0.0 }],
        }
    }

    fn base_measure(_x: &Self::Obs) -> f64 {
        0.0 // h(x) = 1, in log-space = ln(1) = 0
    }

    fn natural_param(&self) -> Self::NaturalParam {
        self.to_natural()
    }

    fn log_prob(&self, x: &Self::Obs) -> f64 {
        // Direct computation: log p(x) = log probs[x]
        // This avoids the sufficient_statistic issue (can't produce proper one-hot without k)
        if *x < self.probs.len() && self.probs[*x] > 0.0 {
            self.probs[*x].ln()
        } else {
            f64::NEG_INFINITY
        }
    }

    fn dot(theta: &Self::NaturalParam, stat: &Self::SufficientStat) -> f64 {
        theta
            .thetas
            .iter()
            .zip(&stat.indicators)
            .map(|(a, b)| a * b)
            .sum()
    }
}

// ---------------------------------------------------------------------------
// Gamma function (Stirling-based approximation)
// ---------------------------------------------------------------------------

/// Gamma function via Lanczos approximation.
pub(crate) fn gamma_fn(z: f64) -> f64 {
    if z < 0.5 {
        std::f64::consts::PI / ((std::f64::consts::PI * z).sin() * gamma_fn(1.0 - z))
    } else {
        let z = z - 1.0;
        let g = 7.0;
        let c = [
            0.999_999_999_999_809_9,
            676.5203681218851,
            -1259.1392167224028,
            771.323_428_777_653_1,
            -176.615_029_162_140_6,
            12.507343278686905,
            -0.13857109526572012,
            9.984_369_578_019_572e-6,
            1.5056327351493116e-7,
        ];
        let x = c[0]
            + c.iter()
                .skip(1)
                .enumerate()
                .map(|(i, ci)| ci / (z + i as f64 + 1.0))
                .sum::<f64>();
        let t = z + g + 0.5;
        (2.0 * std::f64::consts::PI).sqrt() * t.powf(z + 0.5) * (-t).exp() * x
    }
}

/// Log-gamma function.
#[allow(dead_code)]
pub(crate) fn lgamma_fn(z: f64) -> f64 {
    gamma_fn(z).ln()
}

// Helper trait for numerically stable exp_1p = 1 + e^x
trait Exp1p: Sized {
    fn exp_1p(self) -> Self;
}

impl Exp1p for f64 {
    fn exp_1p(self) -> f64 {
        if self > 0.0 {
            self.exp() + 1.0
        } else {
            self.exp_m1() + 2.0 // e^x = expm1(x) + 1, so 1 + e^x = expm1(x) + 2
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normal_roundtrip() {
        let n = Normal::new(3.0, 4.0);
        let np = n.to_natural();
        let n2 = Normal::from_natural(&np);
        assert!((n2.mu - 3.0).abs() < 1e-10);
        assert!((n2.sigma2 - 4.0).abs() < 1e-10);
    }

    #[test]
    fn bernoulli_roundtrip() {
        let b = Bernoulli::new(0.3);
        let np = b.to_natural();
        let b2 = Bernoulli::from_natural(&np);
        assert!((b2.p - 0.3).abs() < 1e-10);
    }

    #[test]
    fn poisson_roundtrip() {
        let p = Poisson::new(5.0);
        let np = p.to_natural();
        let p2 = Poisson::from_natural(&np);
        assert!((p2.lambda - 5.0).abs() < 1e-10);
    }

    #[test]
    fn categorical_roundtrip() {
        let c = Categorical::new(vec![0.2, 0.3, 0.5]);
        let np = c.to_natural();
        let c2 = Categorical::from_natural(&np);
        for (a, b) in c.probs.iter().zip(&c2.probs) {
            assert!((a - b).abs() < 1e-10);
        }
    }

    #[test]
    fn normal_log_prob() {
        let n = Normal::new(0.0, 1.0);
        let lp = n.log_prob(&0.0);
        let expected = -0.5 * (2.0 * std::f64::consts::PI).ln();
        assert!((lp - expected).abs() < 1e-10);
    }

    #[test]
    fn gamma_function_values() {
        assert!((gamma_fn(1.0) - 1.0).abs() < 1e-10);
        assert!((gamma_fn(2.0) - 1.0).abs() < 1e-10);
        assert!((gamma_fn(3.0) - 2.0).abs() < 1e-8);
        assert!((gamma_fn(5.0) - 24.0).abs() < 1e-6);
    }
}
