//! Moment mapping from natural parameters.
//!
//! The key identity of exponential families:
//!
//! ```text
//! E[T(x)] = ∇A(θ)       (first moment = gradient of log-partition)
//! Var[T(x)] = ∇²A(θ)    (second moment = Hessian = Fisher information)
//! ```
//!
//! This module provides mean-covariance parameterization via the moment map.

use crate::family::{
    Bernoulli, BernoulliNaturalParam, Categorical, CategoricalNaturalParam, Gamma,
    GammaNaturalParam, Normal, NormalNaturalParam, Poisson, PoissonNaturalParam,
};
use crate::partition::LogPartition;
use serde::{Deserialize, Serialize};

/// Trait for computing moments from natural parameters.
pub trait MomentMap {
    /// Mean parameters E[T(x)] = ∇A(θ).
    fn mean(theta: &Self) -> Vec<f64>;

    /// Covariance matrix Var[T(x)] = ∇²A(θ) (Fisher information).
    fn covariance(theta: &Self) -> Vec<f64>;

    /// Recover distribution from natural parameters using moment map.
    fn from_moments(theta: &Self) -> RecoveredDistribution;
}

/// A recovered distribution from moment mapping.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum RecoveredDistribution {
    Normal { mu: f64, sigma2: f64 },
    Bernoulli { p: f64 },
    Poisson { lambda: f64 },
    Gamma { alpha: f64, beta: f64 },
    Categorical { probs: Vec<f64> },
}

impl MomentMap for NormalNaturalParam {
    fn mean(theta: &Self) -> Vec<f64> {
        // E[x] = -θ₁/(2θ₂), E[x²] = θ₁²/(4θ₂²) - 1/(2θ₂)
        Self::grad_a(theta)
    }

    fn covariance(theta: &Self) -> Vec<f64> {
        Self::hessian_a(theta)
    }

    fn from_moments(theta: &Self) -> RecoveredDistribution {
        let n = Normal::from_natural(theta);
        RecoveredDistribution::Normal {
            mu: n.mu,
            sigma2: n.sigma2,
        }
    }
}

impl MomentMap for BernoulliNaturalParam {
    fn mean(theta: &Self) -> Vec<f64> {
        Self::grad_a(theta) // [σ(θ)] = [p]
    }

    fn covariance(theta: &Self) -> Vec<f64> {
        Self::hessian_a(theta) // [p(1-p)]
    }

    fn from_moments(theta: &Self) -> RecoveredDistribution {
        let b = Bernoulli::from_natural(theta);
        RecoveredDistribution::Bernoulli { p: b.p }
    }
}

impl MomentMap for PoissonNaturalParam {
    fn mean(theta: &Self) -> Vec<f64> {
        Self::grad_a(theta) // [λ]
    }

    fn covariance(theta: &Self) -> Vec<f64> {
        Self::hessian_a(theta) // [λ]
    }

    fn from_moments(theta: &Self) -> RecoveredDistribution {
        let p = Poisson::from_natural(theta);
        RecoveredDistribution::Poisson { lambda: p.lambda }
    }
}

impl MomentMap for GammaNaturalParam {
    fn mean(theta: &Self) -> Vec<f64> {
        let alpha = theta.theta1 + 1.0;
        let beta = -theta.theta2;
        let digamma = digamma_approx(alpha);
        vec![digamma - beta.ln(), alpha / beta]
    }

    fn covariance(theta: &Self) -> Vec<f64> {
        Self::hessian_a(theta)
    }

    fn from_moments(theta: &Self) -> RecoveredDistribution {
        let g = Gamma::from_natural_shape(theta, theta.theta1 + 1.0);
        RecoveredDistribution::Gamma {
            alpha: g.alpha,
            beta: g.beta,
        }
    }
}

impl MomentMap for CategoricalNaturalParam {
    fn mean(theta: &Self) -> Vec<f64> {
        Self::grad_a(theta) // softmax(θ)
    }

    fn covariance(theta: &Self) -> Vec<f64> {
        Self::hessian_a(theta)
    }

    fn from_moments(theta: &Self) -> RecoveredDistribution {
        let c = Categorical::from_natural(theta);
        RecoveredDistribution::Categorical { probs: c.probs }
    }
}

/// Digamma approximation (duplicated from partition to keep module self-contained).
fn digamma_approx(x: f64) -> f64 {
    let mut result = 0.0;
    let mut z = x;
    while z < 8.0 {
        result -= 1.0 / z;
        z += 1.0;
    }
    let r = 1.0 / z;
    let r2 = r * r;
    result + r.ln() - 0.5 * r
        + r2 * (-1.0 / 12.0
            + r2 * (1.0 / 120.0 + r2 * (-1.0 / 252.0 + r2 * (1.0 / 240.0 + r2 * (-1.0 / 132.0)))))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normal_moment_recovery() {
        let n = Normal::new(2.0, 3.0);
        let np = n.to_natural();
        let dist = NormalNaturalParam::from_moments(&np);
        match dist {
            RecoveredDistribution::Normal { mu, sigma2 } => {
                assert!((mu - 2.0).abs() < 1e-10);
                assert!((sigma2 - 3.0).abs() < 1e-10);
            }
            _ => panic!("wrong distribution"),
        }
    }

    #[test]
    fn bernoulli_moment_recovery() {
        let b = Bernoulli::new(0.75);
        let np = b.to_natural();
        let dist = BernoulliNaturalParam::from_moments(&np);
        match dist {
            RecoveredDistribution::Bernoulli { p } => {
                assert!((p - 0.75).abs() < 1e-10);
            }
            _ => panic!("wrong distribution"),
        }
    }

    #[test]
    fn poisson_moment_recovery() {
        let p = Poisson::new(7.0);
        let np = p.to_natural();
        let dist = PoissonNaturalParam::from_moments(&np);
        match dist {
            RecoveredDistribution::Poisson { lambda } => {
                assert!((lambda - 7.0).abs() < 1e-10);
            }
            _ => panic!("wrong distribution"),
        }
    }

    #[test]
    fn bernoulli_mean_equals_p() {
        let b = Bernoulli::new(0.3);
        let np = b.to_natural();
        let mean = BernoulliNaturalParam::mean(&np);
        assert!((mean[0] - 0.3).abs() < 1e-10);
    }

    #[test]
    fn poisson_mean_equals_lambda() {
        let p = Poisson::new(3.0);
        let np = p.to_natural();
        let mean = PoissonNaturalParam::mean(&np);
        assert!((mean[0] - 3.0).abs() < 1e-10);
    }

    #[test]
    fn bernoulli_variance_p1mp() {
        let b = Bernoulli::new(0.3);
        let np = b.to_natural();
        let cov = BernoulliNaturalParam::covariance(&np);
        assert!((cov[0] - 0.3 * 0.7).abs() < 1e-10);
    }

    #[test]
    fn poisson_variance_equals_lambda() {
        let p = Poisson::new(4.0);
        let np = p.to_natural();
        let cov = PoissonNaturalParam::covariance(&np);
        assert!((cov[0] - 4.0).abs() < 1e-10);
    }

    #[test]
    fn categorical_moment_recovery() {
        let c = Categorical::new(vec![0.2, 0.3, 0.5]);
        let np = c.to_natural();
        let dist = CategoricalNaturalParam::from_moments(&np);
        match dist {
            RecoveredDistribution::Categorical { probs } => {
                assert!((probs[0] - 0.2).abs() < 1e-10);
                assert!((probs[1] - 0.3).abs() < 1e-10);
                assert!((probs[2] - 0.5).abs() < 1e-10);
            }
            _ => panic!("wrong distribution"),
        }
    }
}
