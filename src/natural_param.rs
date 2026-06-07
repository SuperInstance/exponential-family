//! Natural parameter conversions and Legendre duality.
//!
//! The natural parameterization θ is related to the mean parameterization μ via
//! Legendre duality:
//!
//! ```text
//! μ = ∇A(θ)      (mean = gradient of log-partition)
//! θ = ∇A*(μ)     (natural param = gradient of conjugate)
//! ```
//!
//! The log-partition A(θ) is convex; its Legendre-Fenchel conjugate A*(μ) is
//! the negative Shannon entropy.

use crate::family::{
    BernoulliNaturalParam, CategoricalNaturalParam, GammaNaturalParam, NormalNaturalParam,
    PoissonNaturalParam,
};
use serde::{Deserialize, Serialize};

/// Trait for converting between mean and natural parameterizations.
pub trait NaturalParameter {
    /// Mean parameter type.
    type MeanParam;

    /// Convert from mean parameters to natural parameters.
    fn to_natural(mean: &Self::MeanParam) -> Self;

    /// Convert from natural parameters to mean parameters.
    fn to_mean(natural: &Self) -> Self::MeanParam;

    /// Verify that mean ↔ natural roundtrip preserves values within tolerance.
    fn verify_roundtrip(mean: &Self::MeanParam, tol: f64) -> bool
    where
        Self: Sized,
        Self::MeanParam: MeanParamEq,
    {
        let natural = Self::to_natural(mean);
        let mean2 = Self::to_mean(&natural);
        mean_close(mean, &mean2, tol)
    }
}

/// Compare two f64 values for approximate equality.
fn approx(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() < tol
}

/// Trait object for comparing mean params — implemented per distribution.
fn mean_close<T: MeanParamEq>(a: &T, b: &T, tol: f64) -> bool {
    a.approx_eq(b, tol)
}

/// Trait for comparing mean parameters.
pub trait MeanParamEq {
    fn approx_eq(&self, other: &Self, tol: f64) -> bool;
}

// ---- Normal ----

/// Mean parameters for Normal: (μ, σ²).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NormalMeanParam {
    pub mu: f64,
    pub sigma2: f64,
}

impl MeanParamEq for NormalMeanParam {
    fn approx_eq(&self, other: &Self, tol: f64) -> bool {
        approx(self.mu, other.mu, tol) && approx(self.sigma2, other.sigma2, tol)
    }
}

impl NaturalParameter for NormalNaturalParam {
    type MeanParam = NormalMeanParam;

    fn to_natural(mean: &Self::MeanParam) -> Self {
        NormalNaturalParam {
            theta1: mean.mu / mean.sigma2,
            theta2: -1.0 / (2.0 * mean.sigma2),
        }
    }

    fn to_mean(natural: &Self) -> Self::MeanParam {
        let sigma2 = -1.0 / (2.0 * natural.theta2);
        let mu = sigma2 * natural.theta1;
        NormalMeanParam { mu, sigma2 }
    }
}

// ---- Bernoulli ----

/// Mean parameter for Bernoulli: p.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BernoulliMeanParam {
    pub p: f64,
}

impl MeanParamEq for BernoulliMeanParam {
    fn approx_eq(&self, other: &Self, tol: f64) -> bool {
        approx(self.p, other.p, tol)
    }
}

impl NaturalParameter for BernoulliNaturalParam {
    type MeanParam = BernoulliMeanParam;

    fn to_natural(mean: &Self::MeanParam) -> Self {
        BernoulliNaturalParam {
            theta: (mean.p / (1.0 - mean.p)).ln(),
        }
    }

    fn to_mean(natural: &Self) -> Self::MeanParam {
        BernoulliMeanParam {
            p: 1.0 / (1.0 + (-natural.theta).exp()),
        }
    }
}

// ---- Poisson ----

/// Mean parameter for Poisson: λ.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PoissonMeanParam {
    pub lambda: f64,
}

impl MeanParamEq for PoissonMeanParam {
    fn approx_eq(&self, other: &Self, tol: f64) -> bool {
        approx(self.lambda, other.lambda, tol)
    }
}

impl NaturalParameter for PoissonNaturalParam {
    type MeanParam = PoissonMeanParam;

    fn to_natural(mean: &Self::MeanParam) -> Self {
        PoissonNaturalParam {
            theta: mean.lambda.ln(),
        }
    }

    fn to_mean(natural: &Self) -> Self::MeanParam {
        PoissonMeanParam {
            lambda: natural.theta.exp(),
        }
    }
}

// ---- Gamma ----

/// Mean parameters for Gamma: (α, β).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GammaMeanParam {
    pub alpha: f64,
    pub beta: f64,
}

impl MeanParamEq for GammaMeanParam {
    fn approx_eq(&self, other: &Self, tol: f64) -> bool {
        approx(self.alpha, other.alpha, tol) && approx(self.beta, other.beta, tol)
    }
}

impl NaturalParameter for GammaNaturalParam {
    type MeanParam = GammaMeanParam;

    fn to_natural(mean: &Self::MeanParam) -> Self {
        GammaNaturalParam {
            theta1: mean.alpha - 1.0,
            theta2: -mean.beta,
        }
    }

    fn to_mean(natural: &Self) -> Self::MeanParam {
        GammaMeanParam {
            alpha: natural.theta1 + 1.0,
            beta: -natural.theta2,
        }
    }
}

// ---- Categorical ----

/// Mean parameters for Categorical: probabilities.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CategoricalMeanParam {
    pub probs: Vec<f64>,
}

impl MeanParamEq for CategoricalMeanParam {
    fn approx_eq(&self, other: &Self, tol: f64) -> bool {
        self.probs.len() == other.probs.len()
            && self
                .probs
                .iter()
                .zip(&other.probs)
                .all(|(a, b)| approx(*a, *b, tol))
    }
}

impl NaturalParameter for CategoricalNaturalParam {
    type MeanParam = CategoricalMeanParam;

    fn to_natural(mean: &Self::MeanParam) -> Self {
        CategoricalNaturalParam {
            thetas: mean.probs.iter().map(|p| p.ln()).collect(),
        }
    }

    fn to_mean(natural: &Self) -> Self::MeanParam {
        let max = natural
            .thetas
            .iter()
            .cloned()
            .fold(f64::NEG_INFINITY, f64::max);
        let sum: f64 = natural.thetas.iter().map(|t| (t - max).exp()).sum();
        CategoricalMeanParam {
            probs: natural
                .thetas
                .iter()
                .map(|t| (t - max).exp() / sum)
                .collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normal_natural_mean_roundtrip() {
        let mean = NormalMeanParam {
            mu: 2.5,
            sigma2: 3.0,
        };
        assert!(NormalNaturalParam::verify_roundtrip(&mean, 1e-10));
    }

    #[test]
    fn bernoulli_natural_mean_roundtrip() {
        let mean = BernoulliMeanParam { p: 0.7 };
        assert!(BernoulliNaturalParam::verify_roundtrip(&mean, 1e-10));
    }

    #[test]
    fn poisson_natural_mean_roundtrip() {
        let mean = PoissonMeanParam { lambda: 4.0 };
        assert!(PoissonNaturalParam::verify_roundtrip(&mean, 1e-10));
    }

    #[test]
    fn gamma_natural_mean_roundtrip() {
        let mean = GammaMeanParam {
            alpha: 2.5,
            beta: 1.5,
        };
        assert!(GammaNaturalParam::verify_roundtrip(&mean, 1e-10));
    }

    #[test]
    fn categorical_natural_mean_roundtrip() {
        let mean = CategoricalMeanParam {
            probs: vec![0.1, 0.4, 0.5],
        };
        assert!(CategoricalNaturalParam::verify_roundtrip(&mean, 1e-10));
    }

    #[test]
    fn normal_gradient_equals_mean() {
        // ∇A(θ) should give back E[T(x)]
        use crate::partition::LogPartition;
        let np = NormalNaturalParam {
            theta1: 0.5,
            theta2: -0.5,
        };
        let grad = NormalNaturalParam::grad_a(&np);
        // sigma2 = 1.0, mu = 0.5 → E[x] = 0.5, E[x²] = 1.25
        assert!((grad[0] - 0.5).abs() < 1e-8);
        assert!((grad[1] - 1.25).abs() < 1e-8);
    }
}
