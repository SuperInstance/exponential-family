# exponential-family

**The periodic table of probability distributions.**

Exponential families are the backbone of information geometry — the elegant, universal framework that unifies statistics, information theory, and differential geometry into a single coherent whole. Just as Mendeleev's periodic table revealed the hidden structure of elements, exponential families reveal the hidden structure of distributions: every classical distribution you've ever used (Normal, Bernoulli, Poisson, Gamma, Categorical) lives here, governed by the same four mathematical objects — natural parameters, sufficient statistics, log-partition functions, and base measures.

This crate provides a complete, zero-dependency (except `serde`) implementation of exponential family distributions in Rust, with full support for parameter conversions, moment recovery, entropy computation, and information-geometric operations.

```
                         ┌─────────────────────────────────┐
                         │       exponential-family        │
                         │  "The Periodic Table of Distns" │
                         └──────────┬──────────────────────┘
                                    │
            ┌───────────────────────┼───────────────────────┐
            │                       │                       │
   ┌────────▼────────┐   ┌─────────▼─────────┐   ┌────────▼────────┐
   │     family       │   │  natural_param    │   │ sufficient_stat │
   │                  │   │                   │   │                 │
   │ ExponentialFamily│   │ NaturalParameter  │   │ Sufficient-     │
   │ trait + impls    │   │ trait: μ ↔ θ     │   │ Statistic trait │
   │ Normal           │   │ Legendre duality  │   │ Factorization   │
   │ Bernoulli        │   │ via ∇A(θ)        │   │ Completeness    │
   │ Poisson          │   └─────────┬─────────┘   │ Minimality      │
   │ Gamma            │             │             └────────┬────────┘
   │ Categorical      │             │                      │
   └──────────────────┘             │                      │
            │                       │                      │
            ▼                       ▼                      ▼
   ┌─────────────────────────────────────────────────────────────┐
   │                      partition                              │
   │                                                             │
   │  LogPartition trait: A(θ), ∇A(θ), ∇²A(θ)                 │
   │  • ∇A(θ) = E[T(x)]  — gradient yields mean parameters     │
   │  • ∇²A(θ) = Fisher information matrix                      │
   │  • Convexity verification                                   │
   └──────────┬──────────────────────────────────┬───────────────┘
              │                                  │
     ┌────────▼────────┐              ┌──────────▼──────────┐
     │     moment       │              │      entropy        │
     │                  │              │                     │
     │ MomentMap trait  │              │ FamilyEntropy trait │
     │ E[T(x)] = ∇A(θ) │              │ H(p), H(p,q)       │
     │ Var[T(x)] = ∇²A │              │ D_KL(p || q)       │
     │ Mean-covariance  │              │ Maximum entropy     │
     │ parameterization │              │ principle           │
     └──────────────────┘              └─────────────────────┘
```

## Why Exponential Families?

Exponential families are not just another classification scheme — they are *the* fundamental structure underlying:

- **Information geometry**: The Fisher information metric induces a Riemannian manifold on the space of distributions. Exponential families are the natural coordinate charts.
- **Statistical efficiency**: The Cramér-Rao bound is achieved *only* by exponential families. They are the most efficient parameterizations possible.
- **Maximum entropy**: Given moment constraints, the exponential family member is the unique maximum-entropy distribution — the least informative distribution consistent with your knowledge.
- **Conjugate priors**: In Bayesian inference, exponential families have conjugate priors that are *also* exponential families, enabling closed-form posterior updates.
- **Generalized linear models**: GLMs are precisely models where the response variable follows an exponential family distribution.

Every distribution in an exponential family has the form:

```
p(x | θ) = h(x) · exp(θᵀ T(x) − A(θ))
```

where:
- **h(x)** — base measure: the "background" density
- **θ** — natural parameters: the canonical coordinate system
- **T(x)** — sufficient statistics: all the information the data provides about θ
- **A(θ)** — log-partition function: normalizes the distribution, and its derivatives give moments

This deceptively simple form contains remarkable structure. The log-partition function A(θ) is the generating function for *everything*:

| Derivative | Meaning |
|---|---|
| A(θ) | Normalization constant |
| ∇A(θ) | Expected sufficient statistics E[T(x)] |
| ∇²A(θ) | Fisher information matrix / covariance of T(x) |

This is Legendre duality in action: A(θ) and its conjugate A*(μ) connect the natural parameterization θ to the mean parameterization μ through the bijective map μ = ∇A(θ).

## Installation

```toml
[dependencies]
exponential_family = "0.1"
```

## Quick Start

```rust
use exponential_family::family::{Normal, ExponentialFamily};

// Create a Normal(μ=2.0, σ²=3.0)
let n = Normal::new(2.0, 3.0);

// Convert to natural parameters: θ₁ = μ/σ², θ₂ = -1/(2σ²)
let np = n.to_natural();
assert!((np.theta1 - 2.0/3.0).abs() < 1e-10);
assert!((np.theta2 - (-1.0/6.0)).abs() < 1e-10);

// Convert back
let n2 = Normal::from_natural(&np);
assert!((n2.mu - 2.0).abs() < 1e-10);
assert!((n2.sigma2 - 3.0).abs() < 1e-10);

// Compute log-probability
let lp = n.log_prob(&2.0);
println!("log p(x=2.0 | N(2,3)) = {}", lp);
```

## Module Reference

| Module | Purpose | Key Types |
|---|---|---|
| `family` | Core trait and distribution implementations | `ExponentialFamily`, `Normal`, `Bernoulli`, `Poisson`, `Gamma`, `Categorical` |
| `natural_param` | Mean ↔ natural parameter conversions, Legendre duality | `NaturalParameter`, `NormalMeanParam`, `BernoulliMeanParam` |
| `sufficient_stat` | Sufficient statistics, factorization, completeness | `SufficientStatistic`, completeness/minimality checks |
| `partition` | Log-partition A(θ), ∇A(θ), ∇²A(θ), convexity | `LogPartition`, Fisher information via Hessian |
| `moment` | Moment recovery E[T(x)] = ∇A(θ), Var[T(x)] = ∇²A(θ) | `MomentMap`, `RecoveredDistribution` |
| `entropy` | Shannon entropy, KL divergence, cross-entropy | `FamilyEntropy`, maximum entropy verification |

## Detailed Examples

### Parameter Conversions

```rust
use exponential_family::natural_param::{NaturalParameter, NormalMeanParam, NormalNaturalParam};

// Start with mean parameters (μ, σ²)
let mean = NormalMeanParam { mu: 1.5, sigma2: 2.0 };

// Convert to natural parameters
let natural = NormalNaturalParam::to_natural(&mean);
// θ₁ = μ/σ² = 0.75, θ₂ = -1/(2σ²) = -0.25

// Convert back — Legendre duality guarantees invertibility
let mean_back = NormalNaturalParam::to_mean(&natural);
assert!((mean_back.mu - 1.5).abs() < 1e-10);
assert!((mean_back.sigma2 - 2.0).abs() < 1e-10);

// Verify roundtrip
assert!(NormalNaturalParam::verify_roundtrip(&mean, 1e-10));
```

### Bernoulli: Logit Link

```rust
use exponential_family::family::Bernoulli;
use exponential_family::natural_param::{NaturalParameter, BernoulliMeanParam, BernoulliNaturalParam};

let b = Bernoulli::new(0.8);

// Natural parameter is the logit: θ = ln(p/(1-p))
let np = b.to_natural();
assert!((np.theta - (0.8_f64 / 0.2_f64).ln()).abs() < 1e-10); // θ = ln(4)

// Roundtrip
let mean = BernoulliNaturalParam::to_mean(&np);
assert!((mean.p - 0.8).abs() < 1e-10);
```

### Log-Partition and Fisher Information

```rust
use exponential_family::partition::LogPartition;
use exponential_family::family::{BernoulliNaturalParam, NormalNaturalParam};

// Bernoulli: A(θ) = ln(1 + e^θ)
let np = BernoulliNaturalParam { theta: 0.0 };
let a = BernoulliNaturalParam::a(&np);
assert!((a - 2.0_f64.ln()).abs() < 1e-10); // ln(2)

// ∇A(θ) = sigmoid(θ) — the mean parameter
let grad = BernoulliNaturalParam::grad_a(&np);
assert!((grad[0] - 0.5).abs() < 1e-10);

// ∇²A(θ) = p(1-p) — the Fisher information (variance)
let hess = BernoulliNaturalParam::hessian_a(&np);
assert!((hess[0] - 0.25).abs() < 1e-10);

// Normal: convexity of A(θ)
let np = NormalNaturalParam { theta1: 1.0, theta2: -1.0 };
assert!(NormalNaturalParam::verify_convexity(&np));
```

### Moment Recovery

```rust
use exponential_family::moment::{MomentMap, RecoveredDistribution};
use exponential_family::family::{Poisson, PoissonNaturalParam, NormalNaturalParam, Normal};

// For Poisson: E[X] = λ, Var[X] = λ
let p = Poisson::new(5.0);
let np = p.to_natural();

let mean = PoissonNaturalParam::mean(&np);
assert!((mean[0] - 5.0).abs() < 1e-10); // E[X] = λ

let cov = PoissonNaturalParam::covariance(&np);
assert!((cov[0] - 5.0).abs() < 1e-10); // Var[X] = λ

// Recover the full distribution
let dist = PoissonNaturalParam::from_moments(&np);
match dist {
    RecoveredDistribution::Poisson { lambda } => {
        assert!((lambda - 5.0).abs() < 1e-10);
    }
    _ => panic!("unexpected distribution type"),
}
```

### Entropy and KL Divergence

```rust
use exponential_family::entropy::FamilyEntropy;
use exponential_family::family::{BernoulliNaturalParam, NormalNaturalParam};

// Bernoulli(0.5) has maximum entropy = ln(2)
let np = BernoulliNaturalParam { theta: 0.0 };
let h = BernoulliNaturalParam::entropy(&np);
assert!((h - 2.0_f64.ln()).abs() < 1e-10);

// KL divergence between two Bernoullis
let np1 = BernoulliNaturalParam { theta: 0.0 }; // p=0.5
let np2 = BernoulliNaturalParam { theta: 1.0 }; // p≈0.731
let kl = BernoulliNaturalParam::kl_divergence(&np1, &np2);
assert!(kl > 0.0);

// Same distribution → KL = 0
let kl_same = BernoulliNaturalParam::kl_divergence(&np1, &np1);
assert!(kl_same.abs() < 1e-10);

// Normal entropy: H(N(0,1)) = ½ ln(2πe)
let np = NormalNaturalParam { theta1: 0.0, theta2: -0.5 };
let h = NormalNaturalParam::entropy(&np);
let expected = 0.5 * (2.0 * std::f64::consts::PI * std::f64::consts::E).ln();
assert!((h - expected).abs() < 1e-8);
```

### Sufficient Statistics

```rust
use exponential_family::sufficient_stat::SufficientStatistic;
use exponential_family::family::{NormalSuffStat, BernoulliSuffStat, PoissonSuffStat};

// Compute T(x) for Normal: (x, x²)
let s = NormalSuffStat::compute(&3.0);
assert_eq!(s.t1, 3.0);
assert_eq!(s.t2, 9.0);

// Combine statistics from multiple observations: T(x₁,...,xₙ) = Σ T(xᵢ)
let s1 = NormalSuffStat { t1: 1.0, t2: 1.0 };
let s2 = NormalSuffStat { t1: 2.0, t2: 4.0 };
let combined = NormalSuffStat::combine(&[s1, s2]);
assert_eq!(combined.t1, 3.0);
assert_eq!(combined.t2, 5.0);

// Exponential family statistics are always complete and minimal
assert!(NormalSuffStat::is_complete());
assert!(NormalSuffStat::is_minimal_sufficient());
assert!(BernoulliSuffStat::is_complete());
assert!(PoissonSuffStat::is_minimal_sufficient());
```

## Mathematical Foundations

### Formal Definition

A family of distributions {p(x | θ) : θ ∈ Θ} is an exponential family if each member can be written as:

```
p(x | θ) = h(x) exp(⟨θ, T(x)⟩ − A(θ))
```

where:
- **θ ∈ ℝᵏ** are the *natural parameters* (also called canonical parameters)
- **T: X → ℝᵏ** is the *sufficient statistic* vector
- **h: X → ℝ₊** is the *base measure* (or carrier measure)
- **A: Θ → ℝ** is the *log-partition function* (or cumulant function, log-normalizer):
  ```
  A(θ) = log ∫ h(x) exp(⟨θ, T(x)⟩) dx
  ```

### Legendre Duality

The log-partition function A(θ) is **convex** (by Hölder's inequality) and its gradient gives the *mean parameters*:

```
μ = ∇A(θ) = E_θ[T(x)]
```

The inverse mapping θ = ∇A*(μ) uses the Legendre-Fenchel conjugate:

```
A*(μ) = sup_θ {⟨θ, μ⟩ − A(θ)}
```

This duality is the foundation of **information geometry**: the natural parameters θ and mean parameters μ form dual coordinate systems on the statistical manifold.

### Fisher Information

The Hessian of the log-partition function equals the Fisher information matrix:

```
G(θ) = ∇²A(θ) = Cov_θ[T(x)]
```

This is positive semi-definite (A is convex), and it defines the **Fisher-Rao metric** — the unique metric on the space of probability distributions that is invariant under sufficient statistics reparameterization.

### Maximum Entropy Principle

Among all distributions satisfying the moment constraints E[T(x)] = μ, the exponential family member has maximum entropy:

```
H(p_θ) = A(θ) − ⟨θ, ∇A(θ)⟩ + E_θ[ln h(x)]
```

This is why exponential families are "natural" — they make the fewest assumptions beyond the constraints you specify.

### Distribution Reference

| Distribution | Natural Parameters θ | Sufficient Statistics T(x) | Log-Partition A(θ) |
|---|---|---|---|
| Normal(μ, σ²) | (μ/σ², −1/(2σ²)) | (x, x²) | −θ₁²/(4θ₂) + ½ ln(−π/θ₂) |
| Bernoulli(p) | ln(p/(1−p)) | x | ln(1 + eθ) |
| Poisson(λ) | ln λ | x | eθ |
| Gamma(α, β) | (α−1, −β) | (ln x, x) | α ln β + ln Γ(α) − α ln α + α |
| Categorical(p) | (ln p₁, ..., ln pₖ) | one-hot(x) | ln Σ eθⁱ |

## Design Decisions

### Zero External Dependencies

Beyond `serde` for serialization, this crate has no external dependencies. All special functions (Gamma, digamma, trigamma) are implemented from scratch using Lanczos approximations and asymptotic expansions. This ensures:

- Fast compile times
- No transitive dependency risk
- Full control over numerical accuracy
- Easy to audit and verify

### Serde Everywhere

Every public type derives `Serialize` and `Deserialize`. Distributions, parameters, and sufficient statistics are first-class serializable values, making this crate suitable for:

- Saving fitted models to disk
- Transmitting distributions over the network
- Storing distribution parameters in databases

### Trait-Based Architecture

Each module defines a single core trait (`ExponentialFamily`, `NaturalParameter`, `SufficientStatistic`, `LogPartition`, `MomentMap`, `FamilyEntropy`) implemented for all five distributions. This means:

- Generic algorithms that work across all exponential families
- Easy to add new distributions (implement the traits)
- Clear separation of concerns

### Edition 2024

Built for Rust 2024 edition with modern idioms, strict Clippy compliance, and comprehensive test coverage.

## Testing

The crate includes 52 tests covering:

- **Parameter roundtrips**: Mean ↔ natural conversions for all 5 distributions
- **Log-partition computation**: Correct A(θ) for each family
- **Gradient verification**: ∇A(θ) = E[T(x)] for Normal, Bernoulli, Poisson, Categorical
- **Fisher information**: ∇²A(θ) correctness
- **Convexity**: All log-partition functions verified convex
- **Moment recovery**: Full distribution recovery from natural parameters
- **Entropy**: Shannon entropy for all families, KL divergence properties
- **Sufficient statistics**: Computation, combination, completeness, minimality
- **Special functions**: Gamma function accuracy

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
