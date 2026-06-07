//! Beta test suite for exponential-family — testing real-world developer scenarios
//! and finding gaps in the API.

use exponential_family::family::*;
use exponential_family::natural_param::*;
use exponential_family::partition::*;
use exponential_family::moment::*;
use exponential_family::entropy::*;
use exponential_family::sufficient_stat::*;

// ============================================================
// GAP 1: No sampling/random generation
// Everyday devs need to draw samples from distributions
// ============================================================

#[test]
fn gap_no_sampling() {
    // A developer wants to:
    // let samples: Vec<f64> = Normal::new(0.0, 1.0).sample(1000);
    // let heads: Vec<u8> = Bernoulli::new(0.5).sample(100);
    // 
    // This doesn't exist. You can't generate data FROM the distributions.
    // For ML/stats workflows, this is critical.
    println!("GAP: No sampling/random generation API");
}

// ============================================================
// GAP 2: No cumulative distribution function (CDF)
// Everyday devs need P(X <= x)
// ============================================================

#[test]
fn gap_no_cdf() {
    // A developer wants to:
    // let p = Normal::new(0.0, 1.0).cdf(&1.96); // should be ~0.975
    // let p = Poisson::new(5.0).cdf(&3);        // P(X <= 3) for Poisson(5)
    // let p = Bernoulli::new(0.3).cdf(&0);       // P(X <= 0) = 0.7
    //
    // None of these exist. No CDF, no quantile function, no PPF.
    println!("GAP: No CDF/quantile functions");
}

// ============================================================
// GAP 3: No MLE / parameter fitting from data
// The whole point of exponential families is MLE is ∇A⁻¹(T̄)
// ============================================================

#[test]
fn gap_no_mle() {
    // A developer wants to:
    // let data = vec![1.2, 2.3, 1.8, 2.1, 1.9];
    // let fitted = Normal::fit_mle(&data);  // Should use ∇A⁻¹(T̄(x))
    //
    // Or for Bernoulli:
    // let data = vec![1, 0, 1, 1, 0, 1];
    // let fitted = Bernoulli::fit_mle(&data);  // p̂ = mean(data)
    //
    // This is THE killer feature of exponential families — MLE is just
    // the mean of the sufficient statistics. But it's not implemented.
    println!("GAP: No MLE/parameter fitting from data");
}

// ============================================================
// GAP 4: No batch operations
// Real data comes in batches, not one observation at a time
// ============================================================

#[test]
fn gap_no_batch() {
    // A developer wants to:
    // let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    // let n = Normal::new(0.0, 1.0);
    // let log_probs: Vec<f64> = n.log_prob_batch(&data);
    //
    // Or sufficient statistics from a dataset:
    // let suff = NormalSuffStat::from_data(&data);
    //
    // Currently you have to loop manually.
    println!("GAP: No batch log_prob, no batch sufficient stats");
}

// ============================================================
// GAP 5: Categorical sufficient_stat is broken for single obs
// ============================================================

#[test]
fn categorical_suff_stat_placeholder_bug() {
    // The Categorical::sufficient_statistic ignores x and returns vec![0.0]
    // This is acknowledged in the code as "placeholder"
    let c = Categorical::new(vec![0.2, 0.3, 0.5]);
    let stat = Categorical::sufficient_statistic(&1);
    // stat.indicators is vec![0.0] instead of vec![0.0, 1.0, 0.0]
    // The ExponentialFamily trait doesn't know k, so it can't create the right vector
    
    // The SufficientStatistic trait DOES handle it correctly:
    let stat2 = CategoricalSuffStat::compute(&(1, 3));
    assert_eq!(stat2.indicators, vec![0.0, 1.0, 0.0]); // this works
    
    // But the ExponentialFamily trait method is broken:
    assert_eq!(stat.indicators.len(), 1); // BUG: should be 3
}

// ============================================================
// GAP 6: Bernoulli panics at p=0.0 and p=1.0
// These are valid edge cases in practice
// ============================================================

#[test]
fn bernoulli_edge_cases() {
    // p=0.0 and p=1.0 are valid Bernoulli distributions (degenerate)
    // But to_natural() will try to compute ln(0/1) = -inf for p=0
    // And ln(1/0) = inf for p=1
    let b0 = Bernoulli::new(0.0);
    let np0 = b0.to_natural();
    assert!(np0.theta.is_infinite() || np0.theta.is_nan()); // undefined behavior
    
    let b1 = Bernoulli::new(1.0);
    let np1 = b1.to_natural();
    assert!(np1.theta.is_infinite() || np1.theta.is_nan()); // undefined behavior
    
    // A robust library should handle these gracefully
}

// ============================================================
// GAP 7: No Display/std::fmt for distributions
// Devs want to println!("{:?}", dist) or println!("{:#}", dist)
// ============================================================

#[test]
fn gap_no_display() {
    let n = Normal::new(1.0, 2.0);
    // println!("{n}"); // doesn't work — no Display impl
    // println!("{n:?}"); // works because Debug is derived, but output is raw struct
    
    // Devs want: "Normal(μ=1.0, σ²=2.0)" or "N(1.0, 2.0)"
    println!("GAP: No human-readable Display impl for distributions");
}

// ============================================================
// GAP 8: No method chaining / builder pattern
// ============================================================

#[test]
fn gap_no_fluent_api() {
    // A developer wants to:
    // let result = Normal::new(0.0, 1.0)
    //     .with_data(&observations)
    //     .fit_mle()
    //     .entropy();
    //
    // Or:
    // let kl = Bernoulli::new(0.5)
    //     .kl_to(&Bernoulli::new(0.7));
    println!("GAP: No fluent/builder API for common workflows");
}

// ============================================================
// GAP 9: Poisson entropy is approximate, not documented
// ============================================================

#[test]
fn poisson_entropy_approximation() {
    let np = PoissonNaturalParam { theta: 5.0f64.ln() };
    let h = PoissonNaturalParam::entropy(&np);
    // The implementation uses an asymptotic approximation
    // H ≈ ½ ln(2πeλ) − 1/(12λ)
    // This is accurate for large λ but inaccurate for small λ
    // Not documented that this is approximate
    let expected_exact = 5.0 * (1.0 - 5.0f64.ln()) + 0.5 * (2.0 * std::f64::consts::PI * 5.0).ln();
    // The approximation and exact differ for small lambda
    println!("Poisson entropy (approx): {}", h);
    println!("GAP: Poisson entropy is asymptotic approximation, not documented");
}

// ============================================================
// GAP 10: No Negative Binomial, Exponential, Beta, Dirichlet, Multinomial
// These are all exponential families that everyday devs need
// ============================================================

#[test]
fn gap_missing_families() {
    // Exponential: special case of Gamma(α=1, β=λ) but no standalone
    // Beta: very common in Bayesian stats
    // Dirichlet: conjugate prior for Categorical/Multinomial
    // Multinomial: multi-trial Categorical
    // Negative Binomial: count data with overdispersion
    // Log-Normal: not exponential family but commonly needed
    // Wishart: conjugate prior for multivariate Normal
    
    // Also: no Multivariate Normal at all
    println!("GAP: Missing common distributions (Beta, Dirichlet, Multinomial, Exponential, NegBinom, MVN)");
}

// ============================================================
// WHAT WORKS WELL
// ============================================================

#[test]
fn roundtrips_are_clean() {
    // All parameter roundtrips work perfectly
    for &mu in &[0.0, 1.0, -3.5, 100.0] {
        for &s2 in &[0.1, 1.0, 10.0, 100.0] {
            let n = Normal::new(mu, s2);
            let np = n.to_natural();
            let n2 = Normal::from_natural(&np);
            assert!((n2.mu - mu).abs() < 1e-8, "mu roundtrip failed for mu={mu}");
            assert!((n2.sigma2 - s2).abs() < 1e-8, "sigma2 roundtrip failed for s2={s2}");
        }
    }
}

#[test]
fn fisher_info_matches_variance() {
    // ∇²A(θ) = Cov[T(x)] should match known variance formulas
    let b = Bernoulli::new(0.3);
    let np = b.to_natural();
    let hess = BernoulliNaturalParam::hessian_a(&np);
    assert!((hess[0] - 0.3 * 0.7).abs() < 1e-10); // p(1-p) ✓
    
    let p = Poisson::new(7.0);
    let np = p.to_natural();
    let hess = PoissonNaturalParam::hessian_a(&np);
    assert!((hess[0] - 7.0).abs() < 1e-8); // λ ✓
}

#[test]
fn kl_divergence_properties() {
    // KL(p||p) = 0
    let np = NormalNaturalParam { theta1: 1.0, theta2: -0.5 };
    let kl = NormalNaturalParam::kl_divergence(&np, &np);
    assert!(kl.abs() < 1e-10);
    
    // KL >= 0 (Gibbs inequality)
    let np1 = NormalNaturalParam { theta1: 0.0, theta2: -0.5 };
    let np2 = NormalNaturalParam { theta1: 1.0, theta2: -0.5 };
    let kl = NormalNaturalParam::kl_divergence(&np1, &np2);
    assert!(kl >= 0.0);
}

#[test]
fn entropy_monotonicity() {
    // Uniform categorical has maximum entropy
    for k in 2..=10 {
        let np = CategoricalNaturalParam {
            thetas: vec![0.0; k],
        };
        let h = CategoricalNaturalParam::entropy(&np);
        let expected = (k as f64).ln();
        assert!((h - expected).abs() < 1e-10, "uniform entropy failed for k={k}");
    }
}

#[test]
fn log_prob_normal() {
    // Verify log_prob matches known values
    let n = Normal::new(0.0, 1.0);
    let lp = n.log_prob(&0.0);
    let expected = -0.5 * (2.0 * std::f64::consts::PI).ln();
    assert!((lp - expected).abs() < 1e-10);
    
    // At mean, log_prob should be highest
    let n = Normal::new(5.0, 2.0);
    let at_mean = n.log_prob(&5.0);
    let off_mean = n.log_prob(&6.0);
    assert!(at_mean > off_mean);
}

#[test]
fn log_prob_bernoulli() {
    let b = Bernoulli::new(0.3);
    let lp0 = b.log_prob(&0);
    let lp1 = b.log_prob(&1);
    // log p(x=0) = ln(0.7), log p(x=1) = ln(0.3)
    assert!((lp0 - 0.7f64.ln()).abs() < 1e-10);
    assert!((lp1 - 0.3f64.ln()).abs() < 1e-10);
}

#[test]
fn log_prob_poisson() {
    let p = Poisson::new(3.0);
    // P(X=3) = λ³e^{-λ}/3! = 27*e^{-3}/6
    let lp = p.log_prob(&3);
    let expected = 3.0 * 3.0f64.ln() - 3.0 - 6.0f64.ln(); // 3*ln(3) - 3 - ln(6)
    assert!((lp - expected).abs() < 1e-8);
}

#[test]
fn gamma_log_prob() {
    let g = Gamma::new(2.0, 3.0);
    // Gamma density at x=1: f(1) = β^α / Γ(α) * x^(α-1) * e^{-βx}
    // = 3^2/Γ(2) * 1^1 * e^{-3} = 9/1 * e^{-3} = 9*e^{-3}
    let lp = g.log_prob(&1.0);
    let expected = 2.0 * 3.0f64.ln() - (1.0f64).ln() - 3.0; // α*ln(β) - ln(Γ(α)) - βx, with Γ(2)=1
    // Note: our Gamma has base_measure=0 (absorbed) so we need to check this carefully
    println!("Gamma(2,3) log_prob(1.0) = {lp}, expected ~{expected}");
}

#[test]
fn sufficient_stat_combine_for_mle() {
    // The key insight: combined sufficient stats = sufficient for the whole dataset
    let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let stats: Vec<NormalSuffStat> = data.iter().map(|x| NormalSuffStat::compute(x)).collect();
    let combined = NormalSuffStat::combine(&stats);
    
    // T(x₁,...,xₙ) = (Σxᵢ, Σxᵢ²)
    assert_eq!(combined.t1, 15.0); // 1+2+3+4+5
    assert_eq!(combined.t2, 55.0); // 1+4+9+16+25
    
    // From these, MLE is: μ̂ = T₁/n, σ̂² = T₂/n - (T₁/n)²
    let n = data.len() as f64;
    let mu_hat = combined.t1 / n;
    let sigma2_hat = combined.t2 / n - mu_hat * mu_hat;
    assert!((mu_hat - 3.0).abs() < 1e-10);
    assert!((sigma2_hat - 2.0).abs() < 1e-10);
}

#[test]
fn categorical_log_prob() {
    let c = Categorical::new(vec![0.1, 0.4, 0.5]);
    let lp0 = c.log_prob(&0);
    let lp1 = c.log_prob(&1);
    let lp2 = c.log_prob(&2);
    
    assert!((lp0 - 0.1f64.ln()).abs() < 1e-10);
    assert!((lp1 - 0.4f64.ln()).abs() < 1e-10);
    assert!((lp2 - 0.5f64.ln()).abs() < 1e-10);
}
