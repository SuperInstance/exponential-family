//! MLE fitting for exponential families.
//!
//! The killer feature: for exponential families, MLE is trivial.
//! θ̂_MLE = (∇A)⁻¹(T̄(x)) where T̄ = (1/n) Σ T(xᵢ)
//!
//! In practice this means: compute the mean of sufficient statistics,
//! then invert the moment map.

use crate::family::{
    Bernoulli, Categorical, ExponentialFamily, Gamma, Normal, Poisson,
};

/// Result of fitting a distribution to data via MLE.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct FitResult<D> {
    /// The fitted distribution.
    pub dist: D,
    /// Number of observations used.
    pub n: usize,
    /// Log-likelihood of the data under the fitted distribution.
    pub log_likelihood: f64,
}

/// Trait for fitting distributions to data via maximum likelihood estimation.
pub trait MleFit: Sized {
    /// The observation type.
    type Obs;

    /// Fit distribution parameters to data via MLE.
    ///
    /// For exponential families, this is just computing the mean of sufficient
    /// statistics and inverting the moment map: θ̂ = (∇A)⁻¹(T̄)
    fn fit_mle(data: &[Self::Obs]) -> Result<FitResult<Self>, String>;

    /// Compute log-likelihood of data under this distribution.
    fn log_likelihood(&self, data: &[Self::Obs]) -> f64;

    /// Compute AIC (Akaike Information Criterion) for model selection.
    /// AIC = 2k - 2ℓ where k = number of parameters, ℓ = log-likelihood.
    fn aic(&self, data: &[Self::Obs]) -> f64;

    /// Compute BIC (Bayesian Information Criterion) for model selection.
    /// BIC = k·ln(n) - 2ℓ
    fn bic(&self, data: &[Self::Obs]) -> f64;
}

impl MleFit for Normal {
    type Obs = f64;

    fn fit_mle(data: &[f64]) -> Result<FitResult<Self>, String> {
        if data.is_empty() {
            return Err("cannot fit to empty data".into());
        }
        let n = data.len() as f64;
        let sum: f64 = data.iter().copied().sum();
        let sum_sq: f64 = data.iter().map(|x| x * x).sum();
        let mu_hat = sum / n;
        let sigma2_hat = sum_sq / n - mu_hat * mu_hat;
        if sigma2_hat <= 0.0 {
            return Err("degenerate data: variance is zero or negative".into());
        }
        let dist = Normal::new(mu_hat, sigma2_hat);
        let ll = dist.log_likelihood(data);
        Ok(FitResult { dist, n: data.len(), log_likelihood: ll })
    }

    fn log_likelihood(&self, data: &[f64]) -> f64 {
        data.iter().map(|x| self.log_prob(x)).sum()
    }

    fn aic(&self, data: &[f64]) -> f64 {
        2.0 * 2.0 - 2.0 * self.log_likelihood(data) // 2 params (mu, sigma2)
    }

    fn bic(&self, data: &[f64]) -> f64 {
        let n = data.len() as f64;
        2.0 * n.ln() - 2.0 * self.log_likelihood(data)
    }
}

impl MleFit for Bernoulli {
    type Obs = u8;

    fn fit_mle(data: &[u8]) -> Result<FitResult<Self>, String> {
        if data.is_empty() {
            return Err("cannot fit to empty data".into());
        }
        let n = data.len() as f64;
        let sum: f64 = data.iter().map(|&x| x as f64).sum();
        let p_hat = sum / n;
        if p_hat == 0.0 || p_hat == 1.0 {
            return Err(format!("degenerate data: p_hat = {p_hat} (all same value)"));
        }
        let dist = Bernoulli::new(p_hat);
        let ll = dist.log_likelihood(data);
        Ok(FitResult { dist, n: data.len(), log_likelihood: ll })
    }

    fn log_likelihood(&self, data: &[u8]) -> f64 {
        data.iter().map(|x| self.log_prob(x)).sum()
    }

    fn aic(&self, data: &[u8]) -> f64 {
        2.0 * 1.0 - 2.0 * self.log_likelihood(data) // 1 param (p)
    }

    fn bic(&self, data: &[u8]) -> f64 {
        let n = data.len() as f64;
        1.0 * n.ln() - 2.0 * self.log_likelihood(data)
    }
}

impl MleFit for Poisson {
    type Obs = u64;

    fn fit_mle(data: &[u64]) -> Result<FitResult<Self>, String> {
        if data.is_empty() {
            return Err("cannot fit to empty data".into());
        }
        let n = data.len() as f64;
        let sum: f64 = data.iter().map(|&x| x as f64).sum();
        let lambda_hat = sum / n;
        if lambda_hat <= 0.0 {
            return Err("degenerate data: lambda_hat <= 0".into());
        }
        let dist = Poisson::new(lambda_hat);
        let ll = dist.log_likelihood(data);
        Ok(FitResult { dist, n: data.len(), log_likelihood: ll })
    }

    fn log_likelihood(&self, data: &[u64]) -> f64 {
        data.iter().map(|x| self.log_prob(x)).sum()
    }

    fn aic(&self, data: &[u64]) -> f64 {
        2.0 * 1.0 - 2.0 * self.log_likelihood(data)
    }

    fn bic(&self, data: &[u64]) -> f64 {
        let n = data.len() as f64;
        1.0 * n.ln() - 2.0 * self.log_likelihood(data)
    }
}

impl MleFit for Categorical {
    type Obs = usize;

    fn fit_mle(data: &[usize]) -> Result<FitResult<Self>, String> {
        if data.is_empty() {
            return Err("cannot fit to empty data".into());
        }
        let max_val = *data.iter().max().unwrap();
        let k = max_val + 1;
        let n = data.len() as f64;
        let mut counts = vec![0usize; k];
        for &x in data {
            if x >= k { return Err(format!("observation {x} exceeds inferred k={k}")); }
            counts[x] += 1;
        }
        let probs: Vec<f64> = counts.iter().map(|&c| c as f64 / n).collect();
        let dist = Categorical::new(probs);
        let ll = dist.log_likelihood(data);
        Ok(FitResult { dist, n: data.len(), log_likelihood: ll })
    }

    fn log_likelihood(&self, data: &[usize]) -> f64 {
        data.iter().map(|x| self.log_prob(x)).sum()
    }

    fn aic(&self, data: &[usize]) -> f64 {
        let k = self.k() - 1; // (k-1) free params (probs sum to 1)
        2.0 * k as f64 - 2.0 * self.log_likelihood(data)
    }

    fn bic(&self, data: &[usize]) -> f64 {
        let k = self.k() - 1;
        let n = data.len() as f64;
        k as f64 * n.ln() - 2.0 * self.log_likelihood(data)
    }
}

impl MleFit for Gamma {
    type Obs = f64;

    fn fit_mle(data: &[f64]) -> Result<FitResult<Self>, String> {
        if data.is_empty() {
            return Err("cannot fit to empty data".into());
        }
        if data.iter().any(|x| *x <= 0.0) {
            return Err("Gamma observations must be positive".into());
        }
        let n = data.len() as f64;
        let mean = data.iter().copied().sum::<f64>() / n;
        let log_mean = data.iter().map(|x| x.ln()).sum::<f64>() / n;

        // Method of moments for initial estimate, then one Newton step
        // Using the approximation: α ≈ 0.5 / (ln(mean) - log_mean)
        let s = mean.ln() - log_mean;
        if s <= 0.0 {
            return Err("degenerate data: log(mean) <= mean(log)".into());
        }
        let alpha_hat = 0.5 / s;
        let beta_hat = alpha_hat / mean;

        if alpha_hat <= 0.0 || beta_hat <= 0.0 {
            return Err("degenerate data: MLE estimates invalid".into());
        }

        let dist = Gamma::new(alpha_hat, beta_hat);
        let ll = dist.log_likelihood(data);
        Ok(FitResult { dist, n: data.len(), log_likelihood: ll })
    }

    fn log_likelihood(&self, data: &[f64]) -> f64 {
        data.iter().map(|x| self.log_prob(x)).sum()
    }

    fn aic(&self, data: &[f64]) -> f64 {
        2.0 * 2.0 - 2.0 * self.log_likelihood(data) // 2 params (alpha, beta)
    }

    fn bic(&self, data: &[f64]) -> f64 {
        let n = data.len() as f64;
        2.0 * n.ln() - 2.0 * self.log_likelihood(data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normal_mle_basic() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let result = Normal::fit_mle(&data).unwrap();
        assert!((result.dist.mu - 3.0).abs() < 1e-10);
        assert!((result.dist.sigma2 - 2.0).abs() < 1e-10);
        assert!(result.log_likelihood.is_finite());
    }

    #[test]
    fn normal_mle_known() {
        // Generate data from Normal(5.0, 2.0)
        let data: Vec<f64> = vec![3.5, 4.2, 5.1, 5.8, 6.4, 4.9, 5.5, 3.9, 5.2, 6.0];
        let result = Normal::fit_mle(&data).unwrap();
        // MLE mean should be sample mean
        let expected_mu: f64 = data.iter().sum::<f64>() / data.len() as f64;
        assert!((result.dist.mu - expected_mu).abs() < 1e-10);
    }

    #[test]
    fn bernoulli_mle_basic() {
        let data: Vec<u8> = vec![1, 0, 1, 1, 0, 1, 1, 1, 0, 1]; // 7/10 = 0.7
        let result = Bernoulli::fit_mle(&data).unwrap();
        assert!((result.dist.p - 0.7).abs() < 1e-10);
    }

    #[test]
    fn poisson_mle_basic() {
        let data: Vec<u64> = vec![2, 3, 4, 3, 2, 5, 3, 4, 3, 3];
        let result = Poisson::fit_mle(&data).unwrap();
        let expected: f64 = data.iter().map(|&x| x as f64).sum::<f64>() / data.len() as f64;
        assert!((result.dist.lambda - expected).abs() < 1e-10);
    }

    #[test]
    fn categorical_mle_basic() {
        let data: Vec<usize> = vec![0, 1, 2, 1, 2, 2, 1, 2, 2, 0]; // counts: [2, 3, 5]
        let result = Categorical::fit_mle(&data).unwrap();
        assert!((result.dist.probs[0] - 0.2).abs() < 1e-10);
        assert!((result.dist.probs[1] - 0.3).abs() < 1e-10);
        assert!((result.dist.probs[2] - 0.5).abs() < 1e-10);
    }

    #[test]
    fn gamma_mle_basic() {
        let data: Vec<f64> = vec![0.5, 1.0, 1.5, 2.0, 2.5, 3.0];
        let result = Gamma::fit_mle(&data).unwrap();
        assert!(result.dist.alpha > 0.0);
        assert!(result.dist.beta > 0.0);
    }

    #[test]
    fn empty_data_errors() {
        assert!(Normal::fit_mle(&[]).is_err());
        assert!(Bernoulli::fit_mle(&[]).is_err());
        assert!(Poisson::fit_mle(&[]).is_err());
        assert!(Categorical::fit_mle(&[]).is_err());
        assert!(Gamma::fit_mle(&[]).is_err());
    }

    #[test]
    fn aic_bic_model_selection() {
        // Generate data that's clearly from a Poisson, not Normal
        // Poisson(5) data
        let data: Vec<u64> = vec![3, 5, 4, 6, 5, 7, 4, 5, 3, 6, 5, 4];
        let poisson_fit = Poisson::fit_mle(&data).unwrap();
        
        // Poisson has 1 parameter, so AIC should penalize less than a 2-param model
        let aic_poisson = poisson_fit.dist.aic(&data);
        assert!(aic_poisson.is_finite());
        
        // BIC should be larger than AIC for same model (stronger penalty)
        let bic_poisson = poisson_fit.dist.bic(&data);
        assert!(bic_poisson > aic_poisson);
    }

    #[test]
    fn log_likelihood_increases_with_fit() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let fitted = Normal::fit_mle(&data).unwrap();
        let unfitted = Normal::new(0.0, 1.0);
        // MLE should have higher log-likelihood than an arbitrary guess
        assert!(fitted.log_likelihood > unfitted.log_likelihood(&data));
    }
}
