//! Log-partition functions A(θ) with gradient and Hessian.
//!
//! The log-partition function A(θ) = log ∫ h(x) exp(θᵀ T(x)) dx is the
//! cumulant generating function of the sufficient statistic. Its derivatives
//! give the moments:
//!
//! ```text
//! ∇A(θ) = E[T(x)]     (gradient = mean parameters)
//! ∇²A(θ) = Cov[T(x)]  (Hessian = Fisher information)
//! ```
//!
//! A(θ) is convex by Hölder's inequality.

use crate::family::{
    BernoulliNaturalParam, CategoricalNaturalParam, GammaNaturalParam, NormalNaturalParam,
    PoissonNaturalParam, gamma_fn,
};

/// Trait for computing the log-partition function and its derivatives.
pub trait LogPartition {
    /// Compute A(θ).
    fn a(theta: &Self) -> f64;

    /// Compute ∇A(θ) — returns E[T(x)].
    fn grad_a(theta: &Self) -> Vec<f64>;

    /// Compute ∇²A(θ) — returns Cov[T(x)] = Fisher information matrix (flattened).
    fn hessian_a(theta: &Self) -> Vec<f64>;

    /// Verify convexity: A(θ) should be convex, meaning ∇²A(θ) is positive
    /// semi-definite (all eigenvalues ≥ 0 for the Fisher information).
    fn verify_convexity(theta: &Self) -> bool;
}

impl LogPartition for NormalNaturalParam {
    fn a(theta: &Self) -> f64 {
        // A(θ) = -θ₁²/(4θ₂) + ½ ln(−π/θ₂)
        let a = -theta.theta1 * theta.theta1 / (4.0 * theta.theta2);
        let b = 0.5 * (-std::f64::consts::PI / theta.theta2).ln();
        a + b
    }

    fn grad_a(theta: &Self) -> Vec<f64> {
        // ∂A/∂θ₁ = -θ₁/(2θ₂)
        // ∂A/∂θ₂ = θ₁²/(4θ₂²) − 1/(2θ₂)
        let d1 = -theta.theta1 / (2.0 * theta.theta2);
        let d2 = theta.theta1 * theta.theta1 / (4.0 * theta.theta2 * theta.theta2)
            - 1.0 / (2.0 * theta.theta2);
        vec![d1, d2]
    }

    fn hessian_a(theta: &Self) -> Vec<f64> {
        // ∂²A/∂θ₁² = -1/(2θ₂)
        // ∂²A/∂θ₁∂θ₂ = θ₁/(2θ₂²)
        // ∂²A/∂θ₂² = -θ₁²/(2θ₄) + 1/(2θ₂²)
        let t2sq = theta.theta2 * theta.theta2;
        let h11 = -1.0 / (2.0 * theta.theta2);
        let h12 = theta.theta1 / (2.0 * t2sq);
        let h22 = -theta.theta1 * theta.theta1 / (2.0 * t2sq * theta.theta2) + 1.0 / (2.0 * t2sq);
        // Fisher information matrix: [[h11, h12], [h12, h22]]
        vec![h11, h12, h12, h22]
    }

    fn verify_convexity(theta: &Self) -> bool {
        // ∇²A must be positive semi-definite: det ≥ 0 and trace > 0
        let h = Self::hessian_a(theta);
        let det = h[0] * h[3] - h[1] * h[2];
        let trace = h[0] + h[3];
        // For Normal: h11 = -1/(2θ₂) > 0 since θ₂ < 0, always PSD
        det >= -1e-10 && trace > 0.0
    }
}

impl LogPartition for BernoulliNaturalParam {
    fn a(theta: &Self) -> f64 {
        // A(θ) = ln(1 + eθ)
        theta.theta.exp_1p().ln()
    }

    fn grad_a(theta: &Self) -> Vec<f64> {
        // ∂A/∂θ = eθ/(1 + eθ) = σ(θ)
        let exp_t = theta.theta.exp();
        vec![exp_t / (1.0 + exp_t)]
    }

    fn hessian_a(theta: &Self) -> Vec<f64> {
        // ∂²A/∂θ² = σ(θ)(1 − σ(θ))
        let sigma = 1.0 / (1.0 + (-theta.theta).exp());
        vec![sigma * (1.0 - sigma)]
    }

    fn verify_convexity(theta: &Self) -> bool {
        let h = Self::hessian_a(theta);
        h[0] >= 0.0
    }
}

impl LogPartition for PoissonNaturalParam {
    fn a(theta: &Self) -> f64 {
        // A(θ) = eθ
        theta.theta.exp()
    }

    fn grad_a(theta: &Self) -> Vec<f64> {
        // ∂A/∂θ = eθ = λ
        vec![theta.theta.exp()]
    }

    fn hessian_a(theta: &Self) -> Vec<f64> {
        // ∂²A/∂θ² = eθ = λ
        vec![theta.theta.exp()]
    }

    fn verify_convexity(_theta: &Self) -> bool {
        true // eθ > 0 always
    }
}

impl LogPartition for GammaNaturalParam {
    fn a(theta: &Self) -> f64 {
        // A(θ) = (θ₁+1) ln(θ₁+1) + ln Γ(θ₁+1) − (θ₁+1) ln(−θ₂)
        // Simplified with α = θ₁ + 1:
        let alpha = theta.theta1 + 1.0;
        let beta = -theta.theta2;
        alpha * beta.ln() + gamma_fn(alpha).ln()
    }

    fn grad_a(theta: &Self) -> Vec<f64> {
        let alpha = theta.theta1 + 1.0;
        let beta = -theta.theta2;
        let digamma = digamma(alpha);
        // ∂A/∂θ₁ = ψ(α) − ln(β)
        // ∂A/∂θ₂ = α/β
        vec![digamma - beta.ln(), alpha / beta]
    }

    fn hessian_a(theta: &Self) -> Vec<f64> {
        let alpha = theta.theta1 + 1.0;
        let beta = -theta.theta2;
        let trigamma = trigamma(alpha);
        // ∂²A/∂θ₁² = ψ'(α)
        // ∂²A/∂θ₁∂θ₂ = 1/β
        // ∂²A/∂θ₂² = α/β²
        vec![trigamma, 1.0 / beta, 1.0 / beta, alpha / (beta * beta)]
    }

    fn verify_convexity(theta: &Self) -> bool {
        let h = Self::hessian_a(theta);
        let det = h[0] * h[3] - h[1] * h[2];
        det >= -1e-10
    }
}

impl LogPartition for CategoricalNaturalParam {
    fn a(theta: &Self) -> f64 {
        // A(θ) = ln Σᵢ eθⁱ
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

    fn grad_a(theta: &Self) -> Vec<f64> {
        // ∂A/∂θᵢ = eθⁱ / Σⱼ eθʲ = softmax
        let max = theta
            .thetas
            .iter()
            .cloned()
            .fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = theta.thetas.iter().map(|t| (t - max).exp()).collect();
        let sum: f64 = exps.iter().sum();
        exps.iter().map(|e| e / sum).collect()
    }

    fn hessian_a(theta: &Self) -> Vec<f64> {
        let grad = Self::grad_a(theta);
        let k = grad.len();
        let mut hess = vec![0.0; k * k];
        for i in 0..k {
            for j in 0..k {
                if i == j {
                    hess[i * k + j] = grad[i] * (1.0 - grad[i]);
                } else {
                    hess[i * k + j] = -grad[i] * grad[j];
                }
            }
        }
        hess
    }

    fn verify_convexity(_theta: &Self) -> bool {
        true // Categorical Fisher info is always PSD
    }
}

// ---------------------------------------------------------------------------
// Digamma and trigamma via recurrence + asymptotic expansion
// ---------------------------------------------------------------------------

/// Digamma function ψ(x) = d/dx ln Γ(x).
fn digamma(x: f64) -> f64 {
    let mut result = 0.0;
    let mut z = x;
    while z < 8.0 {
        result -= 1.0 / z;
        z += 1.0;
    }
    // Asymptotic expansion
    let r = 1.0 / z;
    let r2 = r * r;
    result + r.ln() - 0.5 * r
        + r2 * (-1.0 / 12.0
            + r2 * (1.0 / 120.0 + r2 * (-1.0 / 252.0 + r2 * (1.0 / 240.0 + r2 * (-1.0 / 132.0)))))
}

/// Trigamma function ψ'(x) = d²/dx² ln Γ(x).
fn trigamma(x: f64) -> f64 {
    let mut result = 0.0;
    let mut z = x;
    while z < 8.0 {
        result += 1.0 / (z * z);
        z += 1.0;
    }
    let r = 1.0 / z;
    let r2 = r * r;
    result
        + r
        + 0.5 * r2
        + r2 * r * (1.0 / 6.0 + r2 * (-1.0 / 30.0 + r2 * (1.0 / 42.0 + r2 * (-1.0 / 30.0))))
}

// exp_1p helper (same as in family.rs, duplicated to avoid pub)
trait Exp1p: Sized {
    fn exp_1p(self) -> Self;
}
impl Exp1p for f64 {
    fn exp_1p(self) -> f64 {
        if self > 0.0 {
            self.exp() + 1.0
        } else {
            self.exp_m1() + 2.0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normal_log_partition() {
        // θ₁ = 0, θ₂ = -0.5 → μ=0, σ²=1
        let np = NormalNaturalParam {
            theta1: 0.0,
            theta2: -0.5,
        };
        let a = NormalNaturalParam::a(&np);
        let expected = 0.5 * (2.0 * std::f64::consts::PI).ln();
        assert!((a - expected).abs() < 1e-8);
    }

    #[test]
    fn normal_grad_gives_mean() {
        let np = NormalNaturalParam {
            theta1: 1.0,
            theta2: -0.5,
        };
        let grad = NormalNaturalParam::grad_a(&np);
        // μ = -θ₁/(2θ₂) = 1.0, σ²+μ² = -1/(2θ₂) + (θ₁/(2θ₂))² = 1+1=2
        assert!((grad[0] - 1.0).abs() < 1e-8);
        assert!((grad[1] - 2.0).abs() < 1e-8);
    }

    #[test]
    fn bernoulli_log_partition() {
        // θ = 0 → A(θ) = ln(2)
        let np = BernoulliNaturalParam { theta: 0.0 };
        let a = BernoulliNaturalParam::a(&np);
        assert!((a - 2.0f64.ln()).abs() < 1e-10);
    }

    #[test]
    fn bernoulli_grad_is_sigmoid() {
        let np = BernoulliNaturalParam { theta: 0.0 };
        let grad = BernoulliNaturalParam::grad_a(&np);
        assert!((grad[0] - 0.5).abs() < 1e-10);
    }

    #[test]
    fn poisson_log_partition() {
        // θ = ln(2) → A(θ) = e^ln(2) = 2
        let np = PoissonNaturalParam { theta: 2.0f64.ln() };
        let a = PoissonNaturalParam::a(&np);
        assert!((a - 2.0).abs() < 1e-8);
    }

    #[test]
    fn poisson_grad_equals_lambda() {
        let np = PoissonNaturalParam { theta: 2.0f64.ln() };
        let grad = PoissonNaturalParam::grad_a(&np);
        assert!((grad[0] - 2.0).abs() < 1e-8);
    }

    #[test]
    fn bernoulli_convexity() {
        let np = BernoulliNaturalParam { theta: 1.5 };
        assert!(BernoulliNaturalParam::verify_convexity(&np));
    }

    #[test]
    fn poisson_convexity() {
        let np = PoissonNaturalParam { theta: 0.5 };
        assert!(PoissonNaturalParam::verify_convexity(&np));
    }

    #[test]
    fn normal_convexity() {
        let np = NormalNaturalParam {
            theta1: 1.0,
            theta2: -1.0,
        };
        assert!(NormalNaturalParam::verify_convexity(&np));
    }

    #[test]
    fn categorical_grad_is_softmax() {
        let np = CategoricalNaturalParam {
            thetas: vec![0.0, 0.0, 0.0],
        };
        let grad = CategoricalNaturalParam::grad_a(&np);
        for g in &grad {
            assert!((g - 1.0 / 3.0).abs() < 1e-10);
        }
    }

    #[test]
    fn bernoulli_hessian_positive() {
        let np = BernoulliNaturalParam { theta: 0.0 };
        let h = BernoulliNaturalParam::hessian_a(&np);
        assert!(h[0] > 0.0);
        // At θ=0: σ(0)(1-σ(0)) = 0.25
        assert!((h[0] - 0.25).abs() < 1e-10);
    }
}
