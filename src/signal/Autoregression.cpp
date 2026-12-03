#include "linear/DenseWorkspace.hpp"
#include "signal/detail/StateCertificate.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Matrix.hpp>
#include <vss/math/MatrixView.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/Tensor.hpp>
#include <vss/math/TensorLimits.hpp>
#include <vss/math/TensorShape.hpp>
#include <vss/math/VectorView.hpp>
#include <vss/math/covariance/Covariance.hpp>
#include <vss/math/linear/RankAware.hpp>
#include <vss/math/linear/SolvePolicy.hpp>
#include <vss/math/signal/Autoregression.hpp>

namespace vss::math::signal {
namespace {

template <class T> Result<T> fail(ErrorCode code, const char* message) {
  return Result<T>::failure(code, message);
}

bool checkedAdd(std::size_t left, std::size_t right,
                std::size_t& result) noexcept {
  if (right > std::numeric_limits<std::size_t>::max() - left) {
    return false;
  }
  result = left + right;
  return true;
}

bool checkedMultiply(std::size_t left, std::size_t right,
                     std::size_t& result) noexcept {
  if (left != 0U && right > std::numeric_limits<std::size_t>::max() / left) {
    return false;
  }
  result = left * right;
  return true;
}

bool finite(ConstVectorView values) noexcept {
  for (Index i = 0U; i < values.size(); ++i) {
    if (!std::isfinite(values.at(i))) {
      return false;
    }
  }
  return true;
}

bool finite(ConstMatrixView values) noexcept {
  for (Index row = 0U; row < values.rows(); ++row) {
    for (Index column = 0U; column < values.columns(); ++column) {
      if (!std::isfinite(values.at(row, column))) {
        return false;
      }
    }
  }
  return true;
}

bool productBytes(std::size_t elements, std::size_t& bytes) noexcept {
  return checkedMultiply(elements, sizeof(Scalar), bytes);
}

bool validSolvePolicy(const SolvePolicy& policy) noexcept {
  return linear::detail::validNumericalPolicy(policy) &&
         (policy.rank == RankPolicy::reject ||
          policy.rank == RankPolicy::supported_subspace ||
          policy.rank == RankPolicy::minimum_norm);
}

struct ScaledValue final {
  long double fraction{};
  int exponent{};
};

struct ScaledTerm final {
  long double fraction{};
  int exponent{};
};

ScaledTerm scaledScalar(Scalar value) noexcept {
  if (value == 0.0) {
    return {};
  }
  int exponent = 0;
  const long double fraction =
      std::frexp(static_cast<long double>(value), &exponent);
  return {.fraction = fraction, .exponent = exponent};
}

ScaledTerm scaledProduct(Scalar left, Scalar right) noexcept {
  const ScaledTerm first = scaledScalar(left);
  const ScaledTerm second = scaledScalar(right);
  if (first.fraction == 0.0L || second.fraction == 0.0L) {
    return {};
  }
  return {.fraction = first.fraction * second.fraction,
          .exponent = first.exponent + second.exponent};
}

ScaledTerm scaledProduct(ScaledValue left, Scalar right) noexcept {
  const ScaledTerm second = scaledScalar(right);
  if (left.fraction == 0.0L || second.fraction == 0.0L) {
    return {};
  }
  return {.fraction = left.fraction * second.fraction,
          .exponent = left.exponent + second.exponent};
}

template <class TermAt>
std::optional<ScaledValue> scaledSum(Index count, TermAt termAt) noexcept {
  int maximum_exponent = std::numeric_limits<int>::min();
  for (Index term = 0U; term < count; ++term) {
    const ScaledTerm value = termAt(term);
    if (value.fraction != 0.0L) {
      maximum_exponent = std::max(maximum_exponent, value.exponent);
    }
  }
  if (maximum_exponent == std::numeric_limits<int>::min()) {
    return ScaledValue{};
  }

  long double sum = 0.0L;
  long double correction = 0.0L;
  for (Index term = 0U; term < count; ++term) {
    const ScaledTerm value = termAt(term);
    if (value.fraction == 0.0L) {
      continue;
    }
    const long double normalized =
        std::ldexp(value.fraction, value.exponent - maximum_exponent);
    const long double adjusted = normalized - correction;
    const long double next = sum + adjusted;
    correction = (next - sum) - adjusted;
    sum = next;
  }
  if (!std::isfinite(sum)) {
    return std::nullopt;
  }
  if (sum == 0.0L) {
    return ScaledValue{};
  }
  int adjustment = 0;
  const long double fraction = std::frexp(sum, &adjustment);
  if ((adjustment > 0 &&
       maximum_exponent > std::numeric_limits<int>::max() - adjustment) ||
      (adjustment < 0 &&
       maximum_exponent < std::numeric_limits<int>::min() - adjustment)) {
    return std::nullopt;
  }
  return ScaledValue{.fraction = fraction,
                     .exponent = maximum_exponent + adjustment};
}

std::optional<Scalar> toScalar(ScaledValue value) noexcept {
  if (value.fraction == 0.0L) {
    return Scalar{0.0};
  }
  if (value.exponent > std::numeric_limits<Scalar>::max_exponent) {
    return std::nullopt;
  }
  if (value.exponent < std::numeric_limits<Scalar>::min_exponent -
                           std::numeric_limits<Scalar>::digits - 1) {
    return std::copysign(Scalar{0.0}, static_cast<Scalar>(value.fraction));
  }
  const Scalar result =
      std::scalbn(static_cast<Scalar>(value.fraction), value.exponent);
  if (!std::isfinite(result)) {
    return std::nullopt;
  }
  return result;
}

Result<linear::LinearEstimate> fitConditional(ConstMatrixView observations,
                                              Index order, SolvePolicy policy,
                                              Limits limits) {
  if (!linear::detail::validNumericalPolicy(policy)) {
    return fail<linear::LinearEstimate>(
        ErrorCode::InvalidTolerance, "autoregression solve policy is invalid");
  }
  if (!validSolvePolicy(policy)) {
    return fail<linear::LinearEstimate>(
        ErrorCode::InvalidDomain, "autoregression rank policy is invalid");
  }
  const Index rows = observations.rows();
  const Index channels = observations.columns();
  if (channels == 0U) {
    return fail<linear::LinearEstimate>(ErrorCode::InvalidExtent,
                                        "VAR requires at least one channel");
  }
  if (rows <= order) {
    return fail<linear::LinearEstimate>(
        ErrorCode::InsufficientSamples,
        "autoregression requires more rows than its order");
  }
  if (!finite(observations)) {
    return fail<linear::LinearEstimate>(ErrorCode::NonFiniteInput,
                                        "observations must be finite");
  }
  if (order != 0U &&
      channels > (std::numeric_limits<Index>::max() - 1U) / order) {
    return fail<linear::LinearEstimate>(
        ErrorCode::SizeOverflow, "autoregression design extent overflow");
  }
  const Index predictors = 1U + order * channels;
  const Index support = rows - order;
  std::size_t design_elements = 0U;
  std::size_t response_elements = 0U;
  std::size_t scratch_elements = 0U;
  std::size_t scratch_bytes = 0U;
  if (!checkedMultiply(support, predictors, design_elements) ||
      !checkedMultiply(support, channels, response_elements) ||
      !checkedAdd(design_elements, response_elements, scratch_elements) ||
      !productBytes(scratch_elements, scratch_bytes) ||
      !checkedAdd(scratch_bytes, 2U * sizeof(Matrix), scratch_bytes)) {
    return fail<linear::LinearEstimate>(ErrorCode::SizeOverflow,
                                        "autoregression workspace overflow");
  }
  if (scratch_elements > limits.elements || scratch_bytes > limits.bytes) {
    return fail<linear::LinearEstimate>(ErrorCode::ResourceLimit,
                                        "autoregression design exceeds limits");
  }
  const Limits solve_limits{.elements = limits.elements - scratch_elements,
                            .bytes = limits.bytes - scratch_bytes,
                            .evaluations = limits.evaluations};
  if (solve_limits.elements == 0U || solve_limits.bytes == 0U) {
    return fail<linear::LinearEstimate>(
        ErrorCode::ResourceLimit, "least-squares workspace exceeds limits");
  }

  Matrix design(support, predictors, 0.0);
  Matrix response(support, channels, 0.0);
  for (Index row = 0U; row < support; ++row) {
    design.at(row, 0U) = 1.0;
    for (Index lag = 0U; lag < order; ++lag) {
      const Index source_row = order + row - lag - 1U;
      const Index design_offset = 1U + lag * channels;
      for (Index channel = 0U; channel < channels; ++channel) {
        design.at(row, design_offset + channel) =
            observations.at(source_row, channel);
      }
    }
    for (Index channel = 0U; channel < channels; ++channel) {
      response.at(row, channel) = observations.at(order + row, channel);
    }
  }
  return linear::leastSquaresMinNorm(design.view(), response.view(), policy,
                                     solve_limits);
}

} // namespace

Result<linear::LinearEstimate> fitAR(ConstVectorView observations, Index order,
                                     SolvePolicy policy, Limits limits) {
  if (!linear::detail::validNumericalPolicy(policy)) {
    return fail<linear::LinearEstimate>(
        ErrorCode::InvalidTolerance, "autoregression solve policy is invalid");
  }
  if (!validSolvePolicy(policy)) {
    return fail<linear::LinearEstimate>(
        ErrorCode::InvalidDomain, "autoregression rank policy is invalid");
  }
  if (observations.size() <= order) {
    return fail<linear::LinearEstimate>(
        ErrorCode::InsufficientSamples,
        "autoregression requires more rows than its order");
  }
  if (!finite(observations)) {
    return fail<linear::LinearEstimate>(ErrorCode::NonFiniteInput,
                                        "observations must be finite");
  }
  std::size_t copy_bytes = 0U;
  if (!productBytes(observations.size(), copy_bytes)) {
    return fail<linear::LinearEstimate>(ErrorCode::SizeOverflow,
                                        "autoregression input extent overflow");
  }
  if (observations.size() > limits.elements || limits.bytes < sizeof(Matrix) ||
      copy_bytes > limits.bytes - sizeof(Matrix)) {
    return fail<linear::LinearEstimate>(
        ErrorCode::ResourceLimit, "autoregression input copy exceeds limits");
  }
  const Limits remaining{.elements = limits.elements - observations.size(),
                         .bytes = limits.bytes - copy_bytes - sizeof(Matrix),
                         .evaluations = limits.evaluations};
  Matrix rows(observations.size(), 1U);
  for (Index i = 0U; i < observations.size(); ++i) {
    rows.at(i, 0U) = observations.at(i);
  }
  return fitConditional(rows.view(), order, policy, remaining);
}

Result<linear::LinearEstimate> fitVAR(ConstMatrixView observations, Index order,
                                      SolvePolicy policy, Limits limits) {
  return fitConditional(observations, order, policy, limits);
}

Result<AutoregressionForecast>
forecastVAR(ConstMatrixView coefficients, ConstMatrixView history,
            ConstMatrixView innovation_covariance, Index horizon,
            SolvePolicy policy, Limits limits) {
  if (!linear::detail::validNumericalPolicy(policy)) {
    return fail<AutoregressionForecast>(ErrorCode::InvalidTolerance,
                                        "forecast solve policy is invalid");
  }
  if (!validSolvePolicy(policy)) {
    return fail<AutoregressionForecast>(ErrorCode::InvalidDomain,
                                        "forecast rank policy is invalid");
  }
  const Index coefficient_rows = coefficients.rows();
  const Index channels = coefficients.columns();
  if (channels == 0U || coefficient_rows == 0U) {
    return fail<AutoregressionForecast>(ErrorCode::InvalidExtent,
                                        "VAR coefficients must be nonempty");
  }
  if ((coefficient_rows - 1U) % channels != 0U) {
    return fail<AutoregressionForecast>(
        ErrorCode::DimensionMismatch,
        "coefficient rows do not encode whole lag blocks");
  }
  const Index order = (coefficient_rows - 1U) / channels;
  if (history.rows() != order || history.columns() != channels ||
      innovation_covariance.rows() != channels ||
      innovation_covariance.columns() != channels) {
    return fail<AutoregressionForecast>(
        ErrorCode::DimensionMismatch,
        "history or innovation covariance shape is inconsistent");
  }
  if (!finite(coefficients) || !finite(history) ||
      !finite(innovation_covariance)) {
    return fail<AutoregressionForecast>(ErrorCode::NonFiniteInput,
                                        "forecast inputs must be finite");
  }

  if (order != 0U && channels > std::numeric_limits<Index>::max() / order) {
    return fail<AutoregressionForecast>(ErrorCode::SizeOverflow,
                                        "companion extent overflow");
  }
  const Index state_size = order * channels;
  std::size_t horizon_channels = 0U;
  std::size_t horizon_covariance = 0U;
  std::size_t state_square = 0U;
  std::size_t state_vectors = 0U;
  std::size_t covariance_workspace = 0U;
  std::size_t scaled_workspace_bytes = 0U;
  std::size_t scalar_reserved_bytes = 0U;
  std::size_t reserved_elements = 0U;
  std::size_t reserved_bytes = 0U;
  std::size_t output_elements = 0U;
  if (!checkedMultiply(horizon, channels, horizon_channels) ||
      !checkedMultiply(horizon_channels, channels, horizon_covariance) ||
      !checkedAdd(horizon_channels, horizon_covariance, output_elements) ||
      !checkedMultiply(state_size, state_size, state_square) ||
      !checkedMultiply(channels, channels, covariance_workspace) ||
      !checkedMultiply(state_size, 2U, state_vectors) ||
      !checkedMultiply(state_square, 3U, reserved_elements) ||
      !checkedAdd(reserved_elements, state_vectors, reserved_elements) ||
      !checkedMultiply(covariance_workspace, 3U, covariance_workspace) ||
      !checkedAdd(reserved_elements, covariance_workspace, reserved_elements) ||
      !checkedAdd(reserved_elements, output_elements, reserved_elements) ||
      !productBytes(reserved_elements - state_square, scalar_reserved_bytes) ||
      !checkedMultiply(state_square, sizeof(ScaledValue),
                       scaled_workspace_bytes) ||
      !checkedAdd(scalar_reserved_bytes, scaled_workspace_bytes,
                  reserved_bytes) ||
      !checkedAdd(reserved_bytes,
                  4U * sizeof(Matrix) + sizeof(Tensor) + sizeof(TensorShape) +
                      sizeof(AutoregressionForecast) + 3U * sizeof(Extent) +
                      3U * sizeof(Matrix) + 2U * sizeof(std::vector<Scalar>) +
                      sizeof(std::vector<ScaledValue>),
                  reserved_bytes)) {
    return fail<AutoregressionForecast>(ErrorCode::SizeOverflow,
                                        "forecast storage extent overflow");
  }
  if (reserved_elements > limits.elements || reserved_bytes > limits.bytes) {
    return fail<AutoregressionForecast>(ErrorCode::ResourceLimit,
                                        "forecast storage exceeds limits");
  }
  const Limits certificate_limits{.elements =
                                      limits.elements - reserved_elements,
                                  .bytes = limits.bytes - reserved_bytes,
                                  .evaluations = limits.evaluations};

  const auto covariance_check =
      covariance::analyzeCovariance(innovation_covariance);
  if (!covariance_check) {
    return Result<AutoregressionForecast>::failure(
        covariance_check.status().code(),
        std::string(covariance_check.status().message()));
  }
  if (covariance_check.value().classification() ==
      covariance::CovarianceClassification::NotPositiveSemidefinite) {
    return fail<AutoregressionForecast>(
        ErrorCode::NotPositiveSemidefinite,
        "innovation covariance must be positive semidefinite");
  }

  Matrix companion(state_size, state_size, 0.0);
  for (Index output = 0U; output < channels; ++output) {
    for (Index input = 0U; input < state_size; ++input) {
      companion.at(output, input) = coefficients.at(1U + input, output);
    }
  }
  for (Index row = channels; row < state_size; ++row) {
    companion.at(row, row - channels) = 1.0;
  }
  bool stable = true;
  if (state_size != 0U) {
    const auto classification = detail::certifyStateStability(
        companion.view(), certificate_limits, policy.iteration.max_iterations);
    if (!classification) {
      return Result<AutoregressionForecast>::failure(
          classification.status().code(),
          std::string(classification.status().message()));
    }
    if (!classification.value()) {
      return fail<AutoregressionForecast>(
          ErrorCode::NoConvergence,
          "C100 could not classify autoregression stability");
    }
    stable = *classification.value();
  }

  const std::array<Extent, 3U> covariance_extents{horizon, channels, channels};
  const auto shape = TensorShape::create(covariance_extents);
  if (!shape) {
    return Result<AutoregressionForecast>::failure(
        shape.status().code(), std::string(shape.status().message()));
  }
  auto output_covariance =
      Tensor::create(shape.value(), 0.0, TensorLimits(limits.elements));
  if (!output_covariance) {
    return Result<AutoregressionForecast>::failure(
        output_covariance.status().code(),
        std::string(output_covariance.status().message()));
  }
  Matrix means(horizon, channels, 0.0);
  if (order == 0U) {
    for (Index step = 0U; step < horizon; ++step) {
      for (Index channel = 0U; channel < channels; ++channel) {
        means.at(step, channel) = coefficients.at(0U, channel);
        for (Index column = 0U; column < channels; ++column) {
          const std::array<Index, 3U> position{step, channel, column};
          output_covariance.value().at(position) =
              innovation_covariance.at(channel, column);
        }
      }
    }
    return Result<AutoregressionForecast>::success(
        {.mean = std::move(means),
         .marginal_covariance = std::move(output_covariance.value()),
         .stable_dynamics = stable});
  }

  std::vector<Scalar> state(state_size, 0.0);
  for (Index lag = 0U; lag < order; ++lag) {
    for (Index channel = 0U; channel < channels; ++channel) {
      state[lag * channels + channel] = history.at(order - lag - 1U, channel);
    }
  }
  Matrix state_covariance(state_size, state_size, 0.0);
  for (Index step = 0U; step < horizon; ++step) {
    std::vector<Scalar> next_state(state_size, 0.0);
    for (Index row = 0U; row < state_size; ++row) {
      const auto scaled = scaledSum(state_size + 1U, [&](Index term) {
        if (term == state_size) {
          return row < channels ? scaledScalar(coefficients.at(0U, row))
                                : ScaledTerm{};
        }
        return scaledProduct(companion.at(row, term), state[term]);
      });
      if (!scaled) {
        return fail<AutoregressionForecast>(ErrorCode::NonFiniteResult,
                                            "forecast state is not finite");
      }
      const auto represented = toScalar(*scaled);
      if (!represented) {
        return fail<AutoregressionForecast>(
            ErrorCode::NonFiniteResult, "forecast state is not representable");
      }
      next_state[row] = *represented;
    }
    std::vector<ScaledValue> propagated(state_square);
    for (Index row = 0U; row < state_size; ++row) {
      for (Index column = 0U; column < state_size; ++column) {
        const auto value = scaledSum(state_size, [&](Index inner) {
          return scaledProduct(companion.at(row, inner),
                               state_covariance.at(inner, column));
        });
        if (!value) {
          return fail<AutoregressionForecast>(
              ErrorCode::NonFiniteResult,
              "forecast covariance workspace could not be scaled");
        }
        propagated[static_cast<std::size_t>(row) * state_size + column] =
            *value;
      }
    }
    for (Index row = 0U; row < state_size; ++row) {
      for (Index covariance_column = 0U; covariance_column < state_size;
           ++covariance_column) {
        const auto value = scaledSum(state_size + 1U, [&](Index term) {
          if (term == state_size) {
            return row < channels && covariance_column < channels
                       ? scaledScalar(
                             innovation_covariance.at(row, covariance_column))
                       : ScaledTerm{};
          }
          const Index matrix_row = covariance_column;
          const Index matrix_column = term;
          return scaledProduct(
              propagated[static_cast<std::size_t>(row) * state_size + term],
              companion.at(matrix_row, matrix_column));
        });
        if (!value) {
          return fail<AutoregressionForecast>(
              ErrorCode::NonFiniteResult,
              "forecast covariance could not be scaled");
        }
        const auto represented = toScalar(*value);
        if (!represented) {
          return fail<AutoregressionForecast>(
              ErrorCode::NonFiniteResult,
              "forecast covariance is not representable");
        }
        state_covariance.at(row, covariance_column) = *represented;
      }
    }
    for (Index channel = 0U; channel < channels; ++channel) {
      means.at(step, channel) = next_state[channel];
      for (Index other = 0U; other < channels; ++other) {
        const std::array<Index, 3U> position{step, channel, other};
        output_covariance.value().at(position) =
            state_covariance.at(channel, other);
      }
    }
    state.swap(next_state);
  }
  return Result<AutoregressionForecast>::success(
      {.mean = std::move(means),
       .marginal_covariance = std::move(output_covariance.value()),
       .stable_dynamics = stable});
}

} // namespace vss::math::signal
