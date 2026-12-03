#ifndef VSS_MATH_SIGNAL_AUTOREGRESSION_HPP
#define VSS_MATH_SIGNAL_AUTOREGRESSION_HPP

#include <vss/math/Core.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Matrix.hpp>
#include <vss/math/MatrixView.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/Tensor.hpp>
#include <vss/math/VectorView.hpp>
#include <vss/math/linear/RankAware.hpp>
#include <vss/math/linear/SolvePolicy.hpp>

namespace vss::math {

/// @brief Owned finite-horizon forecast and certified dynamics classification.
/// @details `mean` has shape horizon×channels. `marginal_covariance` has rank
///          three and shape [horizon,channels,channels]; axis zero is forecast
///          step. `stable_dynamics` is true only after C100 certifies strict
///          Schur stability, and false only after it certifies instability.
struct AutoregressionForecast final {
  Matrix mean;                ///< Horizon×channel conditional means.
  Tensor marginal_covariance; ///< Tensor with shape [horizon,channel,channel].
  bool stable_dynamics{};     ///< C100 certified strict Schur classification.
};

} // namespace vss::math

namespace vss::math::signal {

/// @brief Fits a conditional univariate autoregression by rank-aware least
///        squares.
/// @details The input is a complete, finite, equally spaced sequence, as
///          declared by its caller; cadence is not inferred. For order p, use
///          rows t=p,...,n−1 with design [1,x[t−1],...,x[t−p]], newest lag
///          first, and response x[t]. The parameter matrix has shape
///          (p+1)×1. C008 supplies strict rank rejection or the selected
///          minimum-norm behavior. Residual norm, identified basis, rank and
///          cutoff are retained; covariance is absent because no innovation
///          distribution was supplied. No stationarity restriction is
///          imposed. Work is O(mq min(m,q)+mq+q min(m,q)); storage is O(mq)
///          plus the bounded C008 factor and returned estimate, where
///          m=n−p and q=p+1. No callbacks are invoked.
/// @param observations Borrowed finite scalar samples.
/// @param order Nonnegative autoregression order; require sample count > order.
/// @param policy C008 rank, conditioning and bounded factorization policy.
/// @param limits Peak temporary/output element and byte ceilings.
/// @return C008 diagnostics or its validation, sample, rank, convergence,
///         resource and representability failure status.
/// @throws std::bad_alloc if storage within the declared limits is unavailable.
[[nodiscard]] Result<linear::LinearEstimate> fitAR(ConstVectorView observations,
                                                   Index order,
                                                   SolvePolicy policy,
                                                   Limits limits);

/// @brief Fits a conditional multivariate autoregression by rank-aware least
///        squares.
/// @details Each row is a complete, finite, equally spaced d-channel sample.
///          For order p, rows t=p,...,n−1 use design
///          [1,x[t−1,0..d),...,x[t−p,0..d)] and response x[t,:], with newest
///          lag first. Parameters have shape (1+pd)×d: predictor coordinates
///          are rows and response channels are columns. C008 provides rank,
///          identified-basis, cutoff and original-coordinate residual
///          diagnostics; estimator covariance remains absent. Unstable fitted
///          dynamics are permitted. With m=n−p and q=1+pd, work is
///          O(mq min(m,q)+mqd+qd min(m,q)); storage is O(mq+md+qd) plus the
///          bounded C008 factor and returned diagnostics. No callbacks.
/// @param observations Borrowed finite observation matrix, one sample per row.
/// @param order Nonnegative autoregression order; require row count > order.
/// @param policy C008 rank, conditioning and bounded factorization policy.
/// @param limits Peak temporary/output element and byte ceilings.
/// @return C008 diagnostics or its validation, sample, rank, convergence,
///         resource and representability failure status.
/// @throws std::bad_alloc if storage within the declared limits is unavailable.
[[nodiscard]] Result<linear::LinearEstimate>
fitVAR(ConstMatrixView observations, Index order, SolvePolicy policy,
       Limits limits);

/// @brief Produces finite-horizon conditional means and marginal covariances.
/// @details Coefficients use fitVAR's (1+pd)×d layout; order is derived from
///          the coefficient extent. History contains exactly p oldest-first
///          rows and is treated as known. Innovations are zero-mean,
///          uncorrelated with history and with each other, with common finite
///          positive-semidefinite covariance Q. Coefficients are fixed, so
///          estimation uncertainty and fit diagnostics are not propagated.
///          Build the newest-to-oldest companion state and apply
///          P_next=F P Fᵀ+G Q Gᵀ. The C100 budgeted Schur certificate must
///          classify strict stability; unknown classification is
///          NoConvergence, never false. A certified unstable model may still
///          yield a finite bounded-horizon forecast. Scaled accumulation
///          permits cancellation without overflowing intermediate products;
///          an unrepresentable required output is NonFiniteResult. Horizon
///          outputs and C014/C100 scratch are preflighted before allocation.
///          For k=pd, work is O(h(k³+d²)) and peak storage is
///          O(k²+h(d²+d)) plus bounded C014/C100 certification. No callbacks.
/// @param coefficients Finite fitVAR-layout coefficient matrix.
/// @param history Finite p×d known history, oldest sample first.
/// @param innovation_covariance Finite symmetric positive-semidefinite d×d Q.
/// @param horizon Number of forecast steps; zero still validates inputs and
///        classifies stability.
/// @param policy Valid solve policy; `iteration.max_iterations` bounds C100
///        Schur sweeps. No rank solve is performed by forecasting.
/// @param limits Peak output, state, covariance, and certificate ceilings.
/// @return Owned mean and marginal covariance tensors with stability, or a
///         shape, finite-input, C014, C100, resource, convergence or
///         representability failure.
/// @throws std::bad_alloc if storage within the declared limits is unavailable.
[[nodiscard]] Result<AutoregressionForecast>
forecastVAR(ConstMatrixView coefficients, ConstMatrixView history,
            ConstMatrixView innovation_covariance, Index horizon,
            SolvePolicy policy, Limits limits);

} // namespace vss::math::signal

#endif // VSS_MATH_SIGNAL_AUTOREGRESSION_HPP
