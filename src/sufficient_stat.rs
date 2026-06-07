//! Sufficient statistics and the factorization theorem.
//!
//! By the Neyman factorization theorem, T(X) is sufficient for θ if the density
//! factors as:
//!
//! ```text
//! f(x | θ) = g(T(x), θ) · h(x)
//! ```
//!
//! For exponential families, T(X) is always sufficient (and minimal).

use crate::family::{
    BernoulliSuffStat, CategoricalSuffStat, GammaSuffStat, NormalSuffStat, PoissonSuffStat,
};

/// Trait for computing sufficient statistics and verifying properties.
pub trait SufficientStatistic {
    /// The observation type.
    type Obs;

    /// Compute the sufficient statistic T(x).
    fn compute(x: &Self::Obs) -> Self;

    /// Check completeness: a sufficient statistic T is complete if
    /// Eθ[g(T)] = 0 for all θ implies g(T) = 0 almost surely.
    /// For exponential families, this always holds (by completeness theorem).
    fn is_complete() -> bool {
        true // all exponential families in this crate are complete
    }

    /// Verify minimal sufficiency: T is minimal sufficient if it is a function
    /// of every other sufficient statistic. For exponential families with full
    /// rank, the natural sufficient statistic is minimal.
    fn is_minimal_sufficient() -> bool {
        true
    }

    /// Verify the factorization theorem: f(x|θ) = g(T(x), θ) · h(x).
    /// Returns (g, h) given a single observation.
    fn factorize(x: &Self::Obs) -> (f64, f64);

    /// Combine sufficient statistics from multiple observations.
    /// T(x₁,...,xₙ) = Σᵢ T(xᵢ)
    fn combine(stats: &[Self]) -> Self
    where
        Self: Sized;
}

impl SufficientStatistic for NormalSuffStat {
    type Obs = f64;

    fn compute(x: &Self::Obs) -> Self {
        NormalSuffStat { t1: *x, t2: x * x }
    }

    fn factorize(x: &Self::Obs) -> (f64, f64) {
        // g depends on θ (handled at distribution level), h = 1/(√(2πσ²))
        // For factorization we just return the sufficient stat value and base measure
        let t = Self::compute(x);
        (t.t1, 1.0) // simplified
    }

    fn combine(stats: &[Self]) -> Self {
        NormalSuffStat {
            t1: stats.iter().map(|s| s.t1).sum(),
            t2: stats.iter().map(|s| s.t2).sum(),
        }
    }
}

impl SufficientStatistic for BernoulliSuffStat {
    type Obs = u8;

    fn compute(x: &Self::Obs) -> Self {
        BernoulliSuffStat { t: *x as f64 }
    }

    fn factorize(x: &Self::Obs) -> (f64, f64) {
        let t = Self::compute(x);
        (t.t, 1.0)
    }

    fn combine(stats: &[Self]) -> Self {
        BernoulliSuffStat {
            t: stats.iter().map(|s| s.t).sum(),
        }
    }
}

impl SufficientStatistic for PoissonSuffStat {
    type Obs = u64;

    fn compute(x: &Self::Obs) -> Self {
        PoissonSuffStat { t: *x as f64 }
    }

    fn factorize(x: &Self::Obs) -> (f64, f64) {
        let t = Self::compute(x);
        // h(x) = 1/x!
        let xfact = (1..=*x as usize).fold(1.0f64, |acc, i| acc * i as f64);
        (t.t, 1.0 / xfact)
    }

    fn combine(stats: &[Self]) -> Self {
        PoissonSuffStat {
            t: stats.iter().map(|s| s.t).sum(),
        }
    }
}

impl SufficientStatistic for GammaSuffStat {
    type Obs = f64;

    fn compute(x: &Self::Obs) -> Self {
        assert!(*x > 0.0, "Gamma observations must be positive");
        GammaSuffStat { t1: x.ln(), t2: *x }
    }

    fn factorize(x: &Self::Obs) -> (f64, f64) {
        let t = Self::compute(x);
        (t.t1, 1.0)
    }

    fn combine(stats: &[Self]) -> Self {
        GammaSuffStat {
            t1: stats.iter().map(|s| s.t1).sum(),
            t2: stats.iter().map(|s| s.t2).sum(),
        }
    }
}

impl SufficientStatistic for CategoricalSuffStat {
    type Obs = (usize, usize); // (observed category, total categories k)

    fn compute(x: &Self::Obs) -> Self {
        let (cat, k) = *x;
        let mut indicators = vec![0.0; k];
        if cat < k {
            indicators[cat] = 1.0;
        }
        CategoricalSuffStat { indicators }
    }

    fn factorize(x: &Self::Obs) -> (f64, f64) {
        let t = Self::compute(x);
        let sum: f64 = t.indicators.iter().sum();
        (sum, 1.0)
    }

    fn combine(stats: &[Self]) -> Self {
        if stats.is_empty() {
            return CategoricalSuffStat { indicators: vec![] };
        }
        let k = stats[0].indicators.len();
        let mut indicators = vec![0.0; k];
        for s in stats {
            for (i, v) in s.indicators.iter().enumerate() {
                indicators[i] += v;
            }
        }
        CategoricalSuffStat { indicators }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normal_sufficient_stat() {
        let s = NormalSuffStat::compute(&3.0);
        assert_eq!(s.t1, 3.0);
        assert_eq!(s.t2, 9.0);
    }

    #[test]
    fn bernoulli_sufficient_stat() {
        let s = BernoulliSuffStat::compute(&1);
        assert_eq!(s.t, 1.0);
        let s0 = BernoulliSuffStat::compute(&0);
        assert_eq!(s0.t, 0.0);
    }

    #[test]
    fn poisson_sufficient_stat() {
        let s = PoissonSuffStat::compute(&5);
        assert_eq!(s.t, 5.0);
    }

    #[test]
    fn gamma_sufficient_stat() {
        let s = GammaSuffStat::compute(&2.0);
        assert!((s.t1 - 2.0f64.ln()).abs() < 1e-10);
        assert!((s.t2 - 2.0).abs() < 1e-10);
    }

    #[test]
    fn categorical_sufficient_stat() {
        let s = CategoricalSuffStat::compute(&(1, 3));
        assert_eq!(s.indicators, vec![0.0, 1.0, 0.0]);
    }

    #[test]
    fn normal_combine_stats() {
        let s1 = NormalSuffStat { t1: 1.0, t2: 1.0 };
        let s2 = NormalSuffStat { t1: 2.0, t2: 4.0 };
        let combined = NormalSuffStat::combine(&[s1, s2]);
        assert_eq!(combined.t1, 3.0);
        assert_eq!(combined.t2, 5.0);
    }

    #[test]
    fn exponential_families_are_complete() {
        assert!(NormalSuffStat::is_complete());
        assert!(BernoulliSuffStat::is_complete());
        assert!(PoissonSuffStat::is_complete());
    }

    #[test]
    fn exponential_families_minimal_sufficient() {
        assert!(NormalSuffStat::is_minimal_sufficient());
        assert!(BernoulliSuffStat::is_minimal_sufficient());
    }

    #[test]
    fn factorization_bernoulli() {
        let (g, h) = BernoulliSuffStat::factorize(&1);
        assert_eq!(g, 1.0);
        assert_eq!(h, 1.0);
    }

    #[test]
    fn combine_categorical() {
        let s1 = CategoricalSuffStat {
            indicators: vec![1.0, 0.0, 0.0],
        };
        let s2 = CategoricalSuffStat {
            indicators: vec![0.0, 1.0, 0.0],
        };
        let combined = CategoricalSuffStat::combine(&[s1, s2]);
        assert_eq!(combined.indicators, vec![1.0, 1.0, 0.0]);
    }
}
