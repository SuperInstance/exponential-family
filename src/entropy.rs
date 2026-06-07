//! Entropy computations and the maximum entropy principle.
//!
//! The Shannon entropy H(p) = −E[ln p(x)] for an exponential family can be
//! expressed in terms of the natural parameter and log-partition:
//!
//! ```text
//! H(p) = A(θ) − θᵀ ∇A(θ) + E[ln h(x)]
//! ```
//!
//! The maximum entropy principle states that among all distributions with a
//! given set of moment constraints, the exponential family distribution
//! maximizes entropy.

use crate::family::gamma_fn;
use crate::family::{
    BernoulliNaturalParam, CategoricalNaturalParam, GammaNaturalParam, NormalNaturalParam,
    PoissonNaturalParam,
};
use crate::partition::LogPartition;

/// Trait for computing entropy of exponential family distributions.
pub trait FamilyEntropy {
    /// Natural parameter type.
    type NaturalParam;

    /// Shannon entropy H(p) = −E[ln p(x)].
    fn entropy(theta: &Self::NaturalParam) -> f64;

    /// Cross-entropy H(p, q) = −E_p[ln q(x)].
    /// Default: H(p, q) = A(θq) − θqᵀ ∇A(θp)
    fn cross_entropy(theta_p: &Self::NaturalParam, theta_q: &Self::NaturalParam) -> f64 {
        let mean_p = Self::expected_sufficient_stat(theta_p);
        let a_q = Self::log_partition_value(theta_q);
        a_q - Self::dot(theta_q, &mean_p)
    }

    /// KL divergence D_KL(p || q) = H(p,q) − H(p).
    fn kl_divergence(theta_p: &Self::NaturalParam, theta_q: &Self::NaturalParam) -> f64 {
        Self::cross_entropy(theta_p, theta_q) - Self::entropy(theta_p)
    }

    /// Expected sufficient statistic E[T(x)] = ∇A(θ).
    fn expected_sufficient_stat(theta: &Self::NaturalParam) -> Vec<f64>;

    /// Log-partition A(θ).
    fn log_partition_value(theta: &Self::NaturalParam) -> f64;

    /// Dot product θᵀ μ.
    fn dot(theta: &Self::NaturalParam, mu: &[f64]) -> f64;

    /// Verify maximum entropy property: the exponential family member has
    /// higher entropy than any other distribution with the same moment constraints.
    /// (We verify by checking that entropy = A(θ) − θᵀ∇A(θ) holds.)
    fn verify_maximum_entropy(theta: &Self::NaturalParam) -> bool {
        let a = Self::log_partition_value(theta);
        let mu = Self::expected_sufficient_stat(theta);
        let theta_dot_mu = Self::dot(theta, &mu);
        let h_computed = a - theta_dot_mu;
        let h_direct = Self::entropy(theta);
        (h_computed - h_direct).abs() < 1e-8
    }
}

impl FamilyEntropy for NormalNaturalParam {
    type NaturalParam = Self;

    fn entropy(theta: &Self) -> f64 {
        // H = ½ ln(2πeσ²) = ½ + ½ ln(2π) + ½ ln(σ²)
        // σ² = -1/(2θ₂)
        let sigma2 = -1.0 / (2.0 * theta.theta2);
        0.5 * (1.0 + (2.0 * std::f64::consts::PI * sigma2).ln())
    }

    fn expected_sufficient_stat(theta: &Self) -> Vec<f64> {
        Self::grad_a(theta)
    }

    fn log_partition_value(theta: &Self) -> f64 {
        Self::a(theta)
    }

    fn dot(theta: &Self, mu: &[f64]) -> f64 {
        theta.theta1 * mu[0] + theta.theta2 * mu[1]
    }
}

impl FamilyEntropy for BernoulliNaturalParam {
    type NaturalParam = Self;

    fn entropy(theta: &Self) -> f64 {
        let p = 1.0 / (1.0 + (-theta.theta).exp());
        // H = −p ln p − (1−p) ln(1−p)
        if p <= 0.0 || p >= 1.0 {
            return 0.0;
        }
        -(p * p.ln() + (1.0 - p) * (1.0 - p).ln())
    }

    fn expected_sufficient_stat(theta: &Self) -> Vec<f64> {
        Self::grad_a(theta)
    }

    fn log_partition_value(theta: &Self) -> f64 {
        Self::a(theta)
    }

    fn dot(theta: &Self, mu: &[f64]) -> f64 {
        theta.theta * mu[0]
    }
}

impl FamilyEntropy for PoissonNaturalParam {
    type NaturalParam = Self;

    fn entropy(theta: &Self) -> f64 {
        let lambda = theta.theta.exp();
        // H = λ(1 − ln λ) + E[ln x!] ≈ λ − λ ln λ + ∑_{k=0}^{∞}
        // Exact for Poisson: H = ½ ln(2πeλ) − 1/(12λ) − ... (asymptotic)
        // More precisely: H = λ(1 - ln λ) + e^{-λ} Σ_{k=0}^{∞} λ^k ln(k!) / k!
        // We use the asymptotic approximation for large λ:
        if lambda > 1e-10 {
            // Use the Borel expansion: H ≈ ½ ln(2πeλ) − 1/(12λ) + O(1/λ²)
            0.5 * (2.0 * std::f64::consts::E * lambda * std::f64::consts::PI).ln()
                - 1.0 / (12.0 * lambda)
        } else {
            0.0
        }
    }

    fn expected_sufficient_stat(theta: &Self) -> Vec<f64> {
        Self::grad_a(theta)
    }

    fn log_partition_value(theta: &Self) -> f64 {
        Self::a(theta)
    }

    fn dot(theta: &Self, mu: &[f64]) -> f64 {
        theta.theta * mu[0]
    }
}

impl FamilyEntropy for GammaNaturalParam {
    type NaturalParam = Self;

    fn entropy(theta: &Self) -> f64 {
        let alpha = theta.theta1 + 1.0;
        let beta = -theta.theta2;
        // H = α − ln β + ln Γ(α) + (1−α)ψ(α)
        let digamma = digamma_approx(alpha);
        alpha - beta.ln() + gamma_fn(alpha).ln() + (1.0 - alpha) * digamma
    }

    fn expected_sufficient_stat(theta: &Self) -> Vec<f64> {
        Self::grad_a(theta)
    }

    fn log_partition_value(theta: &Self) -> f64 {
        Self::a(theta)
    }

    fn dot(theta: &Self, mu: &[f64]) -> f64 {
        theta.theta1 * mu[0] + theta.theta2 * mu[1]
    }
}

impl FamilyEntropy for CategoricalNaturalParam {
    type NaturalParam = Self;

    fn entropy(theta: &Self) -> f64 {
        let probs = Self::grad_a(theta); // softmax(θ) = probs
        -probs
            .iter()
            .filter(|p| **p > 0.0)
            .map(|p| p * p.ln())
            .sum::<f64>()
    }

    fn expected_sufficient_stat(theta: &Self) -> Vec<f64> {
        Self::grad_a(theta)
    }

    fn log_partition_value(theta: &Self) -> f64 {
        Self::a(theta)
    }

    fn dot(theta: &Self, mu: &[f64]) -> f64 {
        theta.thetas.iter().zip(mu).map(|(a, b)| a * b).sum()
    }
}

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
    fn normal_entropy_standard() {
        let np = NormalNaturalParam {
            theta1: 0.0,
            theta2: -0.5,
        };
        let h = NormalNaturalParam::entropy(&np);
        // H(N(0,1)) = ½ ln(2πe)
        let expected = 0.5 * (2.0 * std::f64::consts::PI * std::f64::consts::E).ln();
        assert!((h - expected).abs() < 1e-8);
    }

    #[test]
    fn bernoulli_entropy_uniform() {
        let np = BernoulliNaturalParam { theta: 0.0 };
        let h = BernoulliNaturalParam::entropy(&np);
        // H(Bern(0.5)) = ln 2
        assert!((h - 2.0f64.ln()).abs() < 1e-10);
    }

    #[test]
    fn bernoulli_entropy_extreme() {
        let np = BernoulliNaturalParam { theta: 100.0 };
        let h = BernoulliNaturalParam::entropy(&np);
        assert!(h < 0.01); // very peaked → low entropy
    }

    #[test]
    fn categorical_entropy_uniform() {
        let np = CategoricalNaturalParam {
            thetas: vec![0.0, 0.0, 0.0],
        };
        let h = CategoricalNaturalParam::entropy(&np);
        assert!((h - 3.0f64.ln()).abs() < 1e-10);
    }

    #[test]
    fn normal_kl_symmetry_violation() {
        // KL between normals with different variances is NOT symmetric
        let np1 = NormalNaturalParam {
            theta1: 0.0,
            theta2: -0.5,
        }; // μ=0, σ²=1
        let np2 = NormalNaturalParam {
            theta1: 1.0,
            theta2: -0.25,
        }; // μ=2, σ²=2
        let kl12 = NormalNaturalParam::kl_divergence(&np1, &np2);
        let kl21 = NormalNaturalParam::kl_divergence(&np2, &np1);
        assert!(kl12 > 0.0);
        assert!(kl21 > 0.0);
        // KL is NOT symmetric when variances differ
        assert!((kl12 - kl21).abs() > 0.01);
    }

    #[test]
    fn kl_divergence_same_distribution() {
        let np = BernoulliNaturalParam { theta: 0.5 };
        let kl = BernoulliNaturalParam::kl_divergence(&np, &np);
        assert!(kl.abs() < 1e-10);
    }

    #[test]
    fn normal_maximum_entropy() {
        let np = NormalNaturalParam {
            theta1: 0.0,
            theta2: -0.5,
        };
        assert!(NormalNaturalParam::verify_maximum_entropy(&np));
    }

    #[test]
    fn bernoulli_maximum_entropy() {
        let np = BernoulliNaturalParam { theta: 0.0 };
        assert!(BernoulliNaturalParam::verify_maximum_entropy(&np));
    }

    #[test]
    fn gamma_entropy_positive() {
        let np = GammaNaturalParam {
            theta1: 1.0,
            theta2: -2.0,
        };
        let h = GammaNaturalParam::entropy(&np);
        assert!(h > 0.0);
    }

    #[test]
    fn poisson_entropy_positive() {
        let np = PoissonNaturalParam { theta: 2.0f64.ln() };
        let h = PoissonNaturalParam::entropy(&np);
        assert!(h > 0.0);
    }

    #[test]
    fn normal_entropy_increases_with_variance() {
        let np1 = NormalNaturalParam {
            theta1: 0.0,
            theta2: -0.5,
        }; // σ²=1
        let np2 = NormalNaturalParam {
            theta1: 0.0,
            theta2: -0.25,
        }; // σ²=2
        let h1 = NormalNaturalParam::entropy(&np1);
        let h2 = NormalNaturalParam::entropy(&np2);
        assert!(h2 > h1);
    }
}
