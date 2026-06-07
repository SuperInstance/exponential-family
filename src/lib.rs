//! # exponential-family
//!
//! Exponential family distributions with sufficient statistics, natural parameters,
//! log-partition functions, and information geometry primitives.
//!
//! ## Modules
//!
//! - [`family`] — Core `ExponentialFamily` trait and distribution implementations
//! - [`natural_param`] — Natural parameter conversions and Legendre duality
//! - [`sufficient_stat`] — Sufficient statistics and the factorization theorem
//! - [`partition`] — Log-partition functions A(θ) with gradient and Hessian
//! - [`moment`] — Moment mapping from natural parameters via ∇A(θ)
//! - [`entropy`] — Entropy computations and maximum entropy principle

pub mod entropy;
pub mod family;
pub mod fitting;
pub mod moment;
pub mod natural_param;
pub mod partition;
pub mod sampling;
pub mod sufficient_stat;

pub use entropy::FamilyEntropy;
pub use family::{DistributionFamily, ExponentialFamily};
pub use fitting::MleFit;
pub use moment::MomentMap;
pub use natural_param::NaturalParameter;
pub use partition::LogPartition;
pub use sampling::DistributionSampler;
pub use sufficient_stat::SufficientStatistic;
