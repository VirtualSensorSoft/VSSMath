#include "signal/detail/StateCertificate.hpp"
#include "vss/math/Core.hpp"
#include "vss/math/Interpolation.hpp"
#include "vss/math/Limits.hpp"
#include "vss/math/covariance/PropagationResult.hpp"
#include "vss/math/linear/SolvePolicy.hpp"
#include "vss/math/signal/Filtering.hpp"
#include "vss/math/signal/Fourier.hpp"
#include "vss/math/signal/Series.hpp"
#include "vss/math/signal/Spectral.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <numbers>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>
#include <vss/math/Error.hpp>
#include <vss/math/Matrix.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/linear/RankAware.hpp>
#include <vss/math/linear/Structured.hpp>
#include <vss/math/signal/Timing.hpp>

namespace vss::math::signal {
namespace {

using Wide = long double;

template <class T> Result<T> fail(ErrorCode code, const char* message) {
  return Result<T>::failure(code, message);
}

bool finite(ConstVectorView values) {
  for (Index i = 0U; i < values.size(); ++i) {
    if (!std::isfinite(values.at(i))) {
      return false;
    }
  }
  return true;
}

bool addSize(Index& total, Index value) {
  if (value > std::numeric_limits<Index>::max() - total) {
    return false;
  }
  total += value;
  return true;
}

bool multiplySize(Index first, Index second, Index& value) {
  if (first != 0U && second > std::numeric_limits<Index>::max() / first) {
    return false;
  }
  value = first * second;
  return true;
}

bool checkedBytes(Index elements, Index width, Index& bytes) {
  return multiplySize(elements, width, bytes);
}

bool admit(Index elements, Index bytes, Limits limits) {
  return elements <= limits.elements && bytes <= limits.bytes;
}

bool validSolvePolicy(const SolvePolicy& policy) {
  const auto nonnegative = [](Scalar value) {
    return std::isfinite(value) && value >= 0.0;
  };
  const bool validRank = policy.rank == RankPolicy::reject ||
                         policy.rank == RankPolicy::supported_subspace ||
                         policy.rank == RankPolicy::minimum_norm;
  return validRank && nonnegative(policy.rank_abs) &&
         nonnegative(policy.rank_rel) && policy.rank_rel < 1.0 &&
         nonnegative(policy.reciprocal_condition_floor) &&
         policy.reciprocal_condition_floor <= 1.0 &&
         nonnegative(policy.iteration.abs) && nonnegative(policy.iteration.rel);
}

Result<VectorDifferential> interpolateFailure(ErrorCode code,
                                              const char* message) {
  return fail<VectorDifferential>(code, message);
}

} // namespace

Result<VectorDifferential>
interpolateTimeDifferential(const SeriesView& series,
                            ConstVectorView targetTimes,
                            const InterpolateSpec& policy, Limits limits) {
  const ConstVectorView times = series.times();
  const ConstMatrixView rows = series.rows();
  const auto valid = series.valid();
  if (times.size() != rows.rows() ||
      (!valid.empty() && valid.size() != times.size())) {
    return interpolateFailure(ErrorCode::DimensionMismatch,
                              "series axes and validity mask disagree");
  }
  if (!policy.maximum_gap.has_value() || !std::isfinite(*policy.maximum_gap) ||
      *policy.maximum_gap <= 0.0) {
    if (policy.maximum_gap.has_value()) {
      return interpolateFailure(ErrorCode::InvalidTolerance,
                                "maximum gap must be finite and positive");
    }
  }
  if (policy.extrapolation != Extrapolation::reject &&
      policy.extrapolation != Extrapolation::hold &&
      policy.extrapolation != Extrapolation::linear) {
    return interpolateFailure(ErrorCode::InvalidDomain,
                              "unknown interpolation extrapolation policy");
  }
  for (Index i = 0U; i < times.size(); ++i) {
    if (!std::isfinite(times.at(i))) {
      return interpolateFailure(ErrorCode::NonFiniteInput,
                                "source time is non-finite");
    }
    if (i > 0U && times.at(i) <= times.at(i - 1U)) {
      return interpolateFailure(ErrorCode::InvalidDomain,
                                "source times must strictly increase");
    }
    if (!valid.empty() && valid[i] > 1U) {
      return interpolateFailure(ErrorCode::InvalidDomain,
                                "validity mask must be binary");
    }
  }
  for (Index i = 0U; i < times.size(); ++i) {
    if (!valid.empty() && valid[i] == 0U) {
      continue;
    }
    for (Index channel = 0U; channel < rows.columns(); ++channel) {
      if (!std::isfinite(rows.at(i, channel))) {
        return interpolateFailure(ErrorCode::NonFiniteInput,
                                  "valid source value is non-finite");
      }
    }
  }
  if (!finite(targetTimes)) {
    return interpolateFailure(ErrorCode::NonFiniteInput,
                              "target time is non-finite");
  }
  const Index n = times.size();
  const Index d = rows.columns();
  const Index m = targetTimes.size();
  if (m > 0U && n == 0U) {
    return interpolateFailure(ErrorCode::InsufficientSamples,
                              "cannot interpolate an empty source series");
  }
  Index nd = 0U;
  Index md = 0U;
  Index columns = 0U;
  Index jacobianElements = 0U;
  Index valueElements = 0U;
  Index bytes = 0U;
  Index valueBytes = 0U;
  Index jacobianBytes = 0U;
  Index totalElements = 0U;
  if (!multiplySize(n, d, nd) || !multiplySize(m, d, md) ||
      !addSize(columns, nd) || !addSize(columns, n) || !addSize(columns, m) ||
      !multiplySize(md, columns, jacobianElements) ||
      !addSize(valueElements, md) ||
      !checkedBytes(valueElements, sizeof(Scalar), valueBytes) ||
      !checkedBytes(jacobianElements, sizeof(Scalar), jacobianBytes) ||
      !addSize(bytes, valueBytes) || !addSize(bytes, jacobianBytes) ||
      !addSize(totalElements, valueElements) ||
      !addSize(totalElements, jacobianElements) ||
      !admit(totalElements, bytes, limits)) {
    return interpolateFailure(ErrorCode::ResourceLimit,
                              "timing differential output exceeds limits");
  }
  Vector values(md);
  Matrix jacobian(md, columns);
  for (Index target = 0U; target < m; ++target) {
    const Scalar s = targetTimes.at(target);
    Index lower = 0U;
    Index upper = n;
    while (lower < upper) {
      const Index middle = lower + ((upper - lower) / 2U);
      if (times.at(middle) < s) {
        lower = middle + 1U;
      } else {
        upper = middle;
      }
    }
    if (lower < n && times.at(lower) == s) {
      return interpolateFailure(ErrorCode::InvalidDomain,
                                "ordinary derivative is undefined at a knot");
    }
    Index a = 0U;
    Index b = 0U;
    bool hold = false;
    if (n == 1U || s < times.at(0U) || s > times.at(n - 1U)) {
      if (policy.extrapolation == Extrapolation::reject) {
        return interpolateFailure(ErrorCode::InvalidDomain,
                                  "target has no interpolation bracket");
      }
      if (policy.extrapolation == Extrapolation::hold) {
        a = b = s < times.at(0U) ? 0U : n - 1U;
        hold = true;
      } else {
        if (n < 2U) {
          return interpolateFailure(ErrorCode::InsufficientSamples,
                                    "linear extrapolation needs two knots");
        }
        a = s < times.at(0U) ? 0U : n - 2U;
        b = a + 1U;
      }
    } else {
      if (upper == 0U || upper == n) {
        return interpolateFailure(ErrorCode::InvalidDomain,
                                  "target has no interpolation bracket");
      }
      a = upper - 1U;
      b = upper;
    }
    if (!valid.empty() && (valid[a] == 0U || valid[b] == 0U)) {
      return interpolateFailure(ErrorCode::InvalidDomain,
                                "selected interpolation endpoint is invalid");
    }
    const Wide ta = static_cast<Wide>(times.at(a));
    const Wide tb = static_cast<Wide>(times.at(b));
    const Wide h = tb - ta;
    if (!hold && (!(h > 0.0L) || !std::isfinite(h))) {
      return interpolateFailure(ErrorCode::InvalidDomain,
                                "selected source interval is invalid");
    }
    if (!hold && policy.maximum_gap.has_value() &&
        (h >= static_cast<Wide>(*policy.maximum_gap))) {
      return interpolateFailure(
          ErrorCode::InvalidDomain,
          "derivative bracket meets or exceeds gap cutoff");
    }
    const Wide q = hold ? 0.0L : (static_cast<Wide>(s) - ta) / h;
    for (Index channel = 0U; channel < d; ++channel) {
      const Index out = (target * d) + channel;
      const Wide ya = rows.at(a, channel);
      const Wide yb = rows.at(b, channel);
      const Wide slope = hold ? 0.0L : (yb - ya) / h;
      const Wide y = hold ? ya : ((1.0L - q) * ya) + (q * yb);
      if (!std::isfinite(y) ||
          std::abs(y) > std::numeric_limits<Scalar>::max() ||
          !std::isfinite(slope) ||
          std::abs(slope) > std::numeric_limits<Scalar>::max()) {
        return interpolateFailure(
            ErrorCode::NonFiniteResult,
            "interpolation value or derivative overflows");
      }
      values.at(out) = static_cast<Scalar>(y);
      if (hold) {
        jacobian.at(out, (a * d) + channel) = 1.0;
        continue;
      }
      const std::array<Wide, 5U> derivatives{1.0L - q, q, -(1.0L - q) * slope,
                                             -q * slope, slope};
      for (Wide const derivative : derivatives) {
        if (!std::isfinite(derivative) ||
            std::abs(derivative) > std::numeric_limits<Scalar>::max()) {
          return interpolateFailure(ErrorCode::NonFiniteResult,
                                    "timing Jacobian is not representable");
        }
      }
      jacobian.at(out, (a * d) + channel) =
          static_cast<Scalar>(derivatives[0U]);
      jacobian.at(out, (b * d) + channel) =
          static_cast<Scalar>(derivatives[1U]);
      jacobian.at(out, nd + a) = static_cast<Scalar>(derivatives[2U]);
      jacobian.at(out, nd + b) = static_cast<Scalar>(derivatives[3U]);
      jacobian.at(out, nd + n + target) = static_cast<Scalar>(derivatives[4U]);
    }
  }
  return Result<VectorDifferential>::success(
      VectorDifferential{.value = std::move(values),
                         .jacobian = std::move(jacobian),
                         .hessian = std::nullopt});
}

Result<Vector> tikhonovDeconvolve(const LinearMap& response,
                                  ConstVectorView observed,
                                  const LinearMap& penalty, Scalar lambda,
                                  SolvePolicy policy, Limits limits) {
  if (!std::isfinite(lambda)) {
    return fail<Vector>(ErrorCode::NonFiniteInput,
                        "regularization weight is non-finite");
  }
  if (lambda < 0.0) {
    return fail<Vector>(ErrorCode::InvalidDomain,
                        "regularization weight must be nonnegative");
  }
  if (observed.size() != response.rows) {
    return fail<Vector>(ErrorCode::DimensionMismatch,
                        "observation length does not match response range");
  }
  if (!finite(observed)) {
    return fail<Vector>(ErrorCode::NonFiniteInput,
                        "observations must be finite");
  }
  if (lambda > 0.0 && penalty.columns != response.columns) {
    return fail<Vector>(ErrorCode::DimensionMismatch,
                        "active penalty columns do not match response domain");
  }
  if (!validSolvePolicy(policy)) {
    return fail<Vector>(ErrorCode::InvalidTolerance,
                        "rank or conditioning policy is invalid");
  }
  const Index n = response.columns;
  const bool activePenalty = lambda > 0.0 && penalty.rows > 0U && n > 0U;
  const Index responseCalls = response.rows > 0U && n > 0U ? n : 0U;
  const Index penaltyCalls = activePenalty ? n : 0U;
  if (responseCalls > std::numeric_limits<Index>::max() - penaltyCalls) {
    return fail<Vector>(ErrorCode::SizeOverflow,
                        "linear-map callback count overflows");
  }
  const Index calls = responseCalls + penaltyCalls;
  if (static_cast<std::uint64_t>(calls) >
      std::min(limits.evaluations,
               static_cast<std::uint64_t>(policy.iteration.max_evaluations))) {
    return fail<Vector>(ErrorCode::ResourceLimit,
                        "linear-map callback evaluation cap is too small");
  }
  if (responseCalls > 0U && !response.apply) {
    return fail<Vector>(ErrorCode::CallbackFailure,
                        "active response map has no apply callback");
  }
  if (activePenalty && !penalty.apply) {
    return fail<Vector>(ErrorCode::CallbackFailure,
                        "active penalty map has no apply callback");
  }
  Index responseElements = 0U;
  Index responseBytes = 0U;
  Index const rhsElements = observed.size();
  Index rhsBytes = 0U;
  Index callWorkspaceElements = 0U;
  Index callWorkspaceBytes = 0U;
  Index minimumSolverElements = 0U;
  Index minimumSolverBytes = 0U;
  Index totalPreflightElements = 0U;
  Index totalPreflightBytes = 0U;
  const Index activePenaltyRows = activePenalty ? penalty.rows : 0U;
  Index augmentedRows = 0U;
  Index augmentedElements = 0U;
  Index conservativeFactorElements = 0U;
  Index squareWorkspace = 0U;
  Index solutionWorkspace = 0U;
  if (!multiplySize(response.rows, n, responseElements) ||
      !multiplySize(responseElements, sizeof(Scalar), responseBytes) ||
      !checkedBytes(rhsElements, sizeof(Scalar), rhsBytes) ||
      !addSize(callWorkspaceElements, n) ||
      !addSize(callWorkspaceElements, response.rows) ||
      !addSize(callWorkspaceElements, activePenaltyRows) ||
      !checkedBytes(callWorkspaceElements, sizeof(Scalar),
                    callWorkspaceBytes) ||
      !addSize(augmentedRows, response.rows) ||
      !addSize(augmentedRows, activePenaltyRows) ||
      !multiplySize(augmentedRows, n, augmentedElements) ||
      !multiplySize(augmentedElements, 3U, conservativeFactorElements) ||
      !multiplySize(n, 4U, solutionWorkspace) ||
      !multiplySize(n, n, squareWorkspace) ||
      !multiplySize(squareWorkspace, 4U, minimumSolverElements) ||
      !addSize(minimumSolverElements, conservativeFactorElements) ||
      !addSize(minimumSolverElements, augmentedRows) ||
      !addSize(minimumSolverElements, solutionWorkspace) ||
      !multiplySize(minimumSolverElements, sizeof(Scalar),
                    minimumSolverBytes) ||
      !addSize(totalPreflightElements, responseElements) ||
      !addSize(totalPreflightElements, rhsElements) ||
      !addSize(totalPreflightElements, callWorkspaceElements) ||
      !addSize(totalPreflightElements, minimumSolverElements) ||
      !addSize(totalPreflightBytes, responseBytes) ||
      !addSize(totalPreflightBytes, rhsBytes) ||
      !addSize(totalPreflightBytes, callWorkspaceBytes) ||
      !addSize(totalPreflightBytes, minimumSolverBytes) ||
      !admit(totalPreflightElements, totalPreflightBytes, limits)) {
    return fail<Vector>(ErrorCode::ResourceLimit,
                        "response solve and callback workspace exceed limits");
  }
  Matrix design(response.rows, n, 0.0);
  for (Index column = 0U; column < responseCalls; ++column) {
    Vector basis(n, 0.0);
    basis.at(column) = 1.0;
    Result<Vector> action = [&]() {
      try {
        return response.apply(basis.view());
      } catch (...) {
        return Result<Vector>::failure(ErrorCode::CallbackFailure,
                                       "response callback threw an exception");
      }
    }();
    if (!action) {
      return Result<Vector>::failure(action.status().code(),
                                     std::string(action.status().message()));
    }
    if (action.value().size() != response.rows) {
      return fail<Vector>(ErrorCode::DimensionMismatch,
                          "response callback returned the wrong extent");
    }
    for (Index row = 0U; row < response.rows; ++row) {
      const Scalar value = action.value().at(row);
      if (!std::isfinite(value)) {
        return fail<Vector>(ErrorCode::NonFiniteResult,
                            "response callback returned a non-finite value");
      }
      design.at(row, column) = value;
    }
  }
  if (n == 0U) {
    return Result<Vector>::success(Vector{});
  }
  Matrix rhs(observed.size(), 1U, 0.0);
  for (Index row = 0U; row < observed.size(); ++row) {
    rhs.at(row, 0U) = observed.at(row);
  }
  const Limits remainder{.elements =
                             limits.elements - responseElements - rhsElements,
                         .bytes = limits.bytes - responseBytes - rhsBytes,
                         .evaluations = limits.evaluations - responseCalls};
  SolvePolicy remainingPolicy = policy;
  remainingPolicy.iteration.max_evaluations -=
      std::min(remainingPolicy.iteration.max_evaluations,
               static_cast<Index>(responseCalls));
  Result<linear::LinearEstimate> estimate =
      lambda == 0.0
          ? linear::leastSquaresMinNorm(design.view(), rhs.view(),
                                        remainingPolicy, remainder)
          : linear::regularizedLeastSquares(design.view(), rhs.view(), penalty,
                                            lambda, remainingPolicy, remainder);
  if (!estimate) {
    return Result<Vector>::failure(estimate.status().code(),
                                   std::string(estimate.status().message()));
  }
  Vector result(n);
  for (Index index = 0U; index < n; ++index) {
    result.at(index) = estimate.value().parameters.at(index, 0U);
  }
  return Result<Vector>::success(std::move(result));
}

namespace {

struct WeightedObservation final {
  Wide time;
  Wide value;
  Wide weight;
};

Result<Wide> residualNorm(const std::vector<std::vector<Wide>>& design,
                          const std::vector<Wide>& observations,
                          Index columns) {
  const Index rows = observations.size();
  if (design.size() != rows) {
    return fail<Wide>(ErrorCode::DimensionMismatch,
                      "weighted design row count is inconsistent");
  }
  if (columns == 0U) {
    Wide sum = 0.0L;
    for (Wide const value : observations) {
      sum = std::hypot(sum, value);
    }
    return Result<Wide>::success(sum);
  }
  for (const auto& row : design) {
    if (row.size() != columns) {
      return fail<Wide>(ErrorCode::DimensionMismatch,
                        "weighted design has inconsistent column count");
    }
  }
  std::vector<std::vector<Wide>> a = design;
  std::vector<Wide> b = observations;
  for (Index column = 0U; column < columns; ++column) {
    Wide norm = 0.0L;
    for (Index row = 0U; row < rows; ++row) {
      norm = std::hypot(norm, a[row][column]);
    }
    if (norm == 0.0L || !std::isfinite(norm)) {
      return fail<Wide>(ErrorCode::RankDeficient,
                        "weighted Lomb-Scargle design has a zero column");
    }
    for (Index row = 0U; row < rows; ++row) {
      a[row][column] /= norm;
    }
  }
  Wide firstPivot = 0.0L;
  const Wide rankFactor = 64.0L * std::numeric_limits<Scalar>::epsilon() *
                          static_cast<Wide>(std::max(rows, columns));
  for (Index k = 0U; k < columns; ++k) {
    Index pivot = k;
    Wide largest = -1.0L;
    for (Index column = k; column < columns; ++column) {
      Wide norm = 0.0L;
      for (Index row = k; row < rows; ++row) {
        norm = std::hypot(norm, a[row][column]);
      }
      if (norm > largest) {
        largest = norm;
        pivot = column;
      }
    }
    if (pivot != k) {
      for (Index row = 0U; row < rows; ++row) {
        std::swap(a[row][pivot], a[row][k]);
      }
    }
    const Wide norm = largest;
    if (k == 0U) {
      firstPivot = norm;
    }
    if (!(norm > rankFactor * firstPivot) || !std::isfinite(norm)) {
      return fail<Wide>(ErrorCode::RankDeficient,
                        "weighted Lomb-Scargle design is rank deficient");
    }
    const Wide x0 = a[k][k];
    const Wide alpha = -std::copysign(norm, x0);
    const Wide v0 = x0 - alpha;
    Wide vSquared = v0 * v0;
    for (Index row = k + 1U; row < rows; ++row) {
      vSquared += a[row][k] * a[row][k];
    }
    if (!(vSquared > 0.0L) || !std::isfinite(vSquared)) {
      return fail<Wide>(ErrorCode::NoConvergence,
                        "weighted Householder reflector is not representable");
    }
    const Wide beta = 2.0L / vSquared;
    for (Index column = k + 1U; column < columns; ++column) {
      Wide dot = v0 * a[k][column];
      for (Index row = k + 1U; row < rows; ++row) {
        dot += a[row][k] * a[row][column];
      }
      const Wide multiplier = beta * dot;
      a[k][column] -= multiplier * v0;
      for (Index row = k + 1U; row < rows; ++row) {
        a[row][column] -= multiplier * a[row][k];
      }
    }
    Wide dot = v0 * b[k];
    for (Index row = k + 1U; row < rows; ++row) {
      dot += a[row][k] * b[row];
    }
    const Wide multiplier = beta * dot;
    b[k] -= multiplier * v0;
    for (Index row = k + 1U; row < rows; ++row) {
      b[row] -= multiplier * a[row][k];
    }
    a[k][k] = alpha;
    for (Index row = k + 1U; row < rows; ++row) {
      a[row][k] = 0.0L;
    }
  }
  Wide norm = 0.0L;
  for (Index row = columns; row < rows; ++row) {
    norm = std::hypot(norm, b[row]);
  }
  return Result<Wide>::success(norm);
}

void phaseSinCos(Wide cycles, Wide& cosine, Wide& sine) {
  const Wide quarterTurns = cycles * 4.0L;
  const Wide nearest = std::round(quarterTurns);
  if (quarterTurns == nearest) {
    const auto turn = static_cast<int>(std::fmod(std::abs(nearest), 4.0L));
    const bool negative = nearest < 0.0L;
    switch (turn) {
    case 0:
      cosine = 1.0L;
      sine = 0.0L;
      return;
    case 1:
      cosine = 0.0L;
      sine = negative ? -1.0L : 1.0L;
      return;
    case 2:
      cosine = -1.0L;
      sine = 0.0L;
      return;
    default:
      cosine = 0.0L;
      sine = negative ? 1.0L : -1.0L;
      return;
    }
  }
  const Wide reduced = std::remainder(cycles, 1.0L);
  const Wide angle = 2.0L * std::numbers::pi_v<Wide> * reduced;
  cosine = std::cos(angle);
  sine = std::sin(angle);
}

Wide exactFractionalProduct(Scalar left, Scalar right) {
  const auto leftBits = std::bit_cast<std::uint64_t>(left);
  const auto rightBits = std::bit_cast<std::uint64_t>(right);
  const bool negative = ((leftBits ^ rightBits) >> 63U) != 0U;
  const std::uint64_t leftExponent = (leftBits >> 52U) & 0x7ffU;
  const std::uint64_t rightExponent = (rightBits >> 52U) & 0x7ffU;
  std::uint64_t leftSignificand = leftBits & ((std::uint64_t{1U} << 52U) - 1U);
  std::uint64_t rightSignificand =
      rightBits & ((std::uint64_t{1U} << 52U) - 1U);
  const int leftScale =
      leftExponent == 0U ? -1074 : static_cast<int>(leftExponent) - 1075;
  const int rightScale =
      rightExponent == 0U ? -1074 : static_cast<int>(rightExponent) - 1075;
  if (leftExponent != 0U) {
    leftSignificand |= std::uint64_t{1U} << 52U;
  }
  if (rightExponent != 0U) {
    rightSignificand |= std::uint64_t{1U} << 52U;
  }
  if (leftSignificand == 0U || rightSignificand == 0U) {
    return 0.0L;
  }
  const std::uint64_t a0 = leftSignificand & 0xffffffffU;
  const std::uint64_t a1 = leftSignificand >> 32U;
  const std::uint64_t b0 = rightSignificand & 0xffffffffU;
  const std::uint64_t b1 = rightSignificand >> 32U;
  const std::uint64_t p0 = a0 * b0;
  const std::uint64_t p1 = a0 * b1;
  const std::uint64_t p2 = a1 * b0;
  const std::uint64_t p3 = a1 * b1;
  std::uint64_t low = p0;
  std::uint64_t high = p3 + (p1 >> 32U) + (p2 >> 32U);
  const std::uint64_t add1 = p1 << 32U;
  const std::uint64_t before1 = low;
  low += add1;
  high += low < before1 ? 1U : 0U;
  const std::uint64_t add2 = p2 << 32U;
  const std::uint64_t before2 = low;
  low += add2;
  high += low < before2 ? 1U : 0U;
  const int scale = leftScale + rightScale;
  if (scale >= 0) {
    return 0.0L;
  }
  const int denominatorBits = -scale;
  if (denominatorBits < 64) {
    low &= (std::uint64_t{1U} << denominatorBits) - 1U;
    high = 0U;
  } else if (denominatorBits == 64) {
    high = 0U;
  } else if (denominatorBits < 128) {
    const auto retainedHighBits = static_cast<unsigned>(denominatorBits - 64);
    high &= (std::uint64_t{1U} << retainedHighBits) - 1U;
  }
  const Wide significand =
      std::ldexp(static_cast<Wide>(high), 64) + static_cast<Wide>(low);
  const Wide fraction = std::ldexp(significand, -denominatorBits);
  return negative ? -fraction : fraction;
}

Wide reducedPhaseCycles(Scalar frequency, Scalar time, Scalar origin) {
  return std::remainder(exactFractionalProduct(frequency, time) -
                            exactFractionalProduct(frequency, origin),
                        1.0L);
}

} // namespace

Result<Spectrum> lombScargle(const SeriesView& series,
                             ConstVectorView frequencies,
                             const PeriodogramSpec& policy, Limits limits) {
  const auto times = series.times();
  const auto rows = series.rows();
  const auto mask = series.valid();
  if (rows.columns() != 1U || rows.rows() != times.size() ||
      (!mask.empty() && mask.size() != times.size())) {
    return fail<Spectrum>(ErrorCode::DimensionMismatch,
                          "Lomb-Scargle requires one channel per timestamp");
  }
  if (policy.detrend != Detrend::none && policy.detrend != Detrend::constant &&
      policy.detrend != Detrend::linear) {
    return fail<Spectrum>(ErrorCode::InvalidDomain,
                          "unknown Lomb-Scargle baseline policy");
  }
  if (policy.density) {
    return fail<Spectrum>(ErrorCode::InvalidDomain,
                          "irregular Lomb-Scargle has no density bandwidth");
  }
  const auto& weights = policy.weights;
  const bool rowWeighted = weights.rule == WeightRule::empirical ||
                           weights.rule == WeightRule::fixed_iid ||
                           weights.rule == WeightRule::precision ||
                           weights.rule == WeightRule::importance;
  const bool frequencyWeighted = weights.rule == WeightRule::frequency;
  if ((!rowWeighted && !frequencyWeighted &&
       weights.rule != WeightRule::unweighted) ||
      (rowWeighted && (!weights.rowWeights.has_value() ||
                       weights.componentWeights.has_value() ||
                       !weights.frequencyCounts.empty())) ||
      (frequencyWeighted && (weights.rowWeights.has_value() ||
                             weights.componentWeights.has_value() ||
                             weights.frequencyCounts.size() != times.size())) ||
      (weights.rule == WeightRule::unweighted &&
       (weights.rowWeights.has_value() ||
        weights.componentWeights.has_value() ||
        !weights.frequencyCounts.empty())) ||
      (weights.rowWeights.has_value() &&
       weights.rowWeights->size() != times.size()) ||
      weights.componentWeights.has_value()) {
    return fail<Spectrum>(ErrorCode::InvalidDomain,
                          "weight policy is incompatible with Lomb-Scargle");
  }
  const auto weightForRow = [rowWeighted, frequencyWeighted,
                             &weights](Index index) {
    if (rowWeighted) {
      return static_cast<Wide>(weights.rowWeights->at(index));
    }
    if (frequencyWeighted) {
      return static_cast<Wide>(weights.frequencyCounts[index]);
    }
    return 1.0L;
  };
  for (Index i = 0U; i < times.size(); ++i) {
    if (!std::isfinite(times.at(i))) {
      return fail<Spectrum>(ErrorCode::NonFiniteInput,
                            "Lomb-Scargle timestamps must be finite");
    }
    if (i > 0U && times.at(i) <= times.at(i - 1U)) {
      return fail<Spectrum>(ErrorCode::InvalidDomain,
                            "Lomb-Scargle timestamps must strictly increase");
    }
    if (!mask.empty() && mask[i] > 1U) {
      return fail<Spectrum>(ErrorCode::InvalidDomain,
                            "series validity mask must be binary");
    }
    if (rowWeighted && (!std::isfinite(weights.rowWeights->at(i)) ||
                        weights.rowWeights->at(i) < 0.0)) {
      return fail<Spectrum>(ErrorCode::InvalidDomain,
                            "row weights must be finite and nonnegative");
    }
  }
  if (!finite(frequencies)) {
    return fail<Spectrum>(ErrorCode::NonFiniteInput,
                          "requested frequencies must be finite");
  }
  for (Index i = 0U; i < frequencies.size(); ++i) {
    if (!(frequencies.at(i) > 0.0)) {
      return fail<Spectrum>(ErrorCode::InvalidDomain,
                            "requested frequencies must be positive");
    }
  }
  Wide maxWeight = 0.0L;
  Index retainedCount = 0U;
  for (Index i = 0U; i < times.size(); ++i) {
    if (!mask.empty() && mask[i] == 0U) {
      continue;
    }
    if (!std::isfinite(rows.at(i, 0U))) {
      return fail<Spectrum>(ErrorCode::NonFiniteInput,
                            "valid Lomb-Scargle observations must be finite");
    }
    Wide weight = 1.0L;
    if (rowWeighted) {
      weight = static_cast<Wide>(weights.rowWeights->at(i));
    } else if (frequencyWeighted) {
      weight = static_cast<Wide>(weights.frequencyCounts[i]);
    }
    maxWeight = std::max(maxWeight, weight);
    retainedCount += weight > 0.0L ? 1U : 0U;
  }
  Index baselineColumns = 0U;
  if (policy.detrend == Detrend::constant) {
    baselineColumns = 1U;
  } else if (policy.detrend == Detrend::linear) {
    baselineColumns = 2U;
  }
  const Index modelColumns = baselineColumns + 2U;
  if (!frequencies.empty() && retainedCount < modelColumns) {
    return fail<Spectrum>(ErrorCode::InsufficientSamples,
                          "too few positive-weight Lomb-Scargle observations");
  }
  Index retainedBytes = 0U;
  Index designBytes = 0U;
  Index outputBytes = 0U;
  Index outputElements = 0U;
  Index retainedElements = 0U;
  Index designElements = 0U;
  if (!multiplySize(retainedCount, sizeof(WeightedObservation),
                    retainedBytes) ||
      !multiplySize(retainedCount,
                    (15U * sizeof(Wide)) + (6U * sizeof(std::vector<Wide>)),
                    designBytes) ||
      !multiplySize(frequencies.size(), 2U * sizeof(Scalar), outputBytes) ||
      !multiplySize(frequencies.size(), 2U, outputElements) ||
      !multiplySize(retainedCount, 20U, designElements) ||
      !addSize(retainedElements, retainedCount) ||
      !addSize(retainedElements, retainedCount) ||
      !addSize(retainedElements, retainedCount) ||
      !addSize(retainedElements, designElements) ||
      !addSize(retainedElements, outputElements) ||
      retainedBytes > std::numeric_limits<Index>::max() - designBytes ||
      retainedBytes + designBytes >
          std::numeric_limits<Index>::max() - outputBytes ||
      !admit(retainedElements, retainedBytes + designBytes + outputBytes,
             limits)) {
    return fail<Spectrum>(ErrorCode::ResourceLimit,
                          "Lomb-Scargle output and workspace exceed limits");
  }
  Wide scaledMass = 0.0L;
  for (Index i = 0U; i < times.size(); ++i) {
    if (!mask.empty() && mask[i] == 0U) {
      continue;
    }
    const Wide weight = weightForRow(i);
    if (weight > 0.0L) {
      scaledMass += weight / maxWeight;
    }
  }
  std::vector<WeightedObservation> observations;
  observations.reserve(retainedCount);
  for (Index i = 0U; i < times.size(); ++i) {
    if (!mask.empty() && mask[i] == 0U) {
      continue;
    }
    const Wide weight = weightForRow(i);
    if (weight > 0.0L) {
      observations.push_back(
          WeightedObservation{.time = static_cast<Wide>(times.at(i)),
                              .value = static_cast<Wide>(rows.at(i, 0U)),
                              .weight = (weight / maxWeight) / scaledMass});
    }
  }
  Spectrum result{.frequencies = Vector(frequencies.size()),
                  .power = Vector(frequencies.size()),
                  .step = 0.0,
                  .gain = 1.0,
                  .bandwidth = std::nullopt,
                  .side = SpectrumSide::one};
  for (Index i = 0U; i < frequencies.size(); ++i) {
    result.frequencies.at(i) = frequencies.at(i);
  }
  if (frequencies.empty()) {
    return Result<Spectrum>::success(std::move(result));
  }
  const Wide origin = observations.front().time;
  const Wide span = observations.back().time - origin;
  const Wide center = origin + (span * 0.5L);
  const Wide timeScale = span == 0.0L ? 1.0L : span * 0.5L;
  std::vector<Wide> weightedValues(retainedCount);
  Wide observationNorm = 0.0L;
  for (Index row = 0U; row < retainedCount; ++row) {
    weightedValues[row] =
        std::sqrt(observations[row].weight) * observations[row].value;
    observationNorm = std::hypot(observationNorm, weightedValues[row]);
  }
  std::vector<std::vector<Wide>> baseline(retainedCount,
                                          std::vector<Wide>(baselineColumns));
  for (Index row = 0U; row < retainedCount; ++row) {
    const Wide rootWeight = std::sqrt(observations[row].weight);
    if (baselineColumns > 0U) {
      baseline[row][0U] = rootWeight;
    }
    if (baselineColumns > 1U) {
      baseline[row][1U] =
          rootWeight * ((observations[row].time - center) / timeScale);
    }
  }
  const auto baselineResult =
      residualNorm(baseline, weightedValues, baselineColumns);
  if (!baselineResult) {
    return fail<Spectrum>(baselineResult.status().code(),
                          "Lomb-Scargle baseline fit failed");
  }
  const Wide q0 = baselineResult.value() * baselineResult.value();
  for (Index index = 0U; index < frequencies.size(); ++index) {
    std::vector<std::vector<Wide>> design(retainedCount,
                                          std::vector<Wide>(modelColumns));
    for (Index row = 0U; row < retainedCount; ++row) {
      for (Index column = 0U; column < baselineColumns; ++column) {
        design[row][column] = baseline[row][column];
      }
      Wide cosine = 0.0L;
      Wide sine = 0.0L;
      const Wide cycles = reducedPhaseCycles(
          frequencies.at(index), static_cast<Scalar>(observations[row].time),
          static_cast<Scalar>(origin));
      phaseSinCos(cycles, cosine, sine);
      const Wide rootWeight = std::sqrt(observations[row].weight);
      design[row][baselineColumns] = rootWeight * cosine;
      design[row][baselineColumns + 1U] = rootWeight * sine;
    }
    const auto fitted = residualNorm(design, weightedValues, modelColumns);
    if (!fitted) {
      return fail<Spectrum>(fitted.status().code(),
                            "Lomb-Scargle harmonic fit failed");
    }
    const Wide qf = fitted.value() * fitted.value();
    Wide power = 0.0L;
    const Wide zeroThreshold =
        64.0L * std::numeric_limits<Scalar>::epsilon() *
        static_cast<Wide>(std::max(retainedCount, modelColumns)) *
        observationNorm;
    if (baselineResult.value() > zeroThreshold && q0 > 0.0L) {
      power = (q0 - qf) / q0;
    }
    const Wide allowance =
        128.0L * std::numeric_limits<Scalar>::epsilon() *
        static_cast<Wide>(std::max(retainedCount, modelColumns));
    if (power < 0.0L && power >= -allowance) {
      power = 0.0L;
    }
    if (power > 1.0L && power <= 1.0L + allowance) {
      power = 1.0L;
    }
    if (power < 0.0L || power > 1.0L || !std::isfinite(power)) {
      return fail<Spectrum>(ErrorCode::NoConvergence,
                            "Lomb-Scargle power is outside [0,1]");
    }
    result.power.at(index) = static_cast<Scalar>(power);
  }
  return Result<Spectrum>::success(std::move(result));
}

namespace {

using WideComplex = std::complex<Wide>;
struct CertifiedWideResponse final {
  WideComplex center;
  Wide errorL1;
};

struct WideInterval final {
  Wide lower;
  Wide upper;
};

WideInterval wideAdd(WideInterval a, WideInterval b) {
  if (a.lower == 0.0L && a.upper == 0.0L) {
    return b;
  }
  if (b.lower == 0.0L && b.upper == 0.0L) {
    return a;
  }
  if (a.lower == a.upper && b.lower == b.upper && a.lower == -b.lower) {
    return {.lower = 0.0L, .upper = 0.0L};
  }
  return {.lower = std::nextafter(a.lower + b.lower,
                                  -std::numeric_limits<Wide>::infinity()),
          .upper = std::nextafter(a.upper + b.upper,
                                  std::numeric_limits<Wide>::infinity())};
}

WideInterval wideNegate(WideInterval a) {
  return {.lower = -a.upper, .upper = -a.lower};
}

WideInterval wideSubtract(WideInterval a, WideInterval b) {
  if (a.lower == a.upper && b.lower == b.upper && a.lower == b.lower) {
    return {.lower = 0.0L, .upper = 0.0L};
  }
  return wideAdd(a, wideNegate(b));
}

WideInterval wideMultiply(WideInterval a, WideInterval b) {
  if ((a.lower == 0.0L && a.upper == 0.0L) ||
      (b.lower == 0.0L && b.upper == 0.0L)) {
    return {.lower = 0.0L, .upper = 0.0L};
  }
  if (a.lower == a.upper && (a.lower == 1.0L || a.lower == -1.0L)) {
    return a.lower == 1.0L ? b : wideNegate(b);
  }
  if (b.lower == b.upper && (b.lower == 1.0L || b.lower == -1.0L)) {
    return b.lower == 1.0L ? a : wideNegate(a);
  }
  const std::array<Wide, 4U> values{a.lower * b.lower, a.lower * b.upper,
                                    a.upper * b.lower, a.upper * b.upper};
  for (const Wide value : values) {
    if (!std::isfinite(value)) {
      return {.lower = std::numeric_limits<Wide>::quiet_NaN(),
              .upper = std::numeric_limits<Wide>::quiet_NaN()};
    }
  }
  const auto [low, high] = std::ranges::minmax_element(values);
  return {.lower = std::nextafter(*low, -std::numeric_limits<Wide>::infinity()),
          .upper =
              std::nextafter(*high, std::numeric_limits<Wide>::infinity())};
}

WideInterval wideSquare(WideInterval value) {
  const Wide a = value.lower * value.lower;
  const Wide b = value.upper * value.upper;
  if (!std::isfinite(a) || !std::isfinite(b)) {
    return {.lower = std::numeric_limits<Wide>::quiet_NaN(),
            .upper = std::numeric_limits<Wide>::quiet_NaN()};
  }
  const Wide lower =
      value.lower <= 0.0L && value.upper >= 0.0L ? 0.0L : std::min(a, b);
  return {.lower = lower == 0.0L
                       ? 0.0L
                       : std::nextafter(lower,
                                        -std::numeric_limits<Wide>::infinity()),
          .upper = std::nextafter(std::max(a, b),
                                  std::numeric_limits<Wide>::infinity())};
}

struct WideComplexInterval final {
  WideInterval re;
  WideInterval im;
};

WideComplexInterval wideComplexAdd(WideComplexInterval a,
                                   WideComplexInterval b) {
  return {.re = wideAdd(a.re, b.re), .im = wideAdd(a.im, b.im)};
}
WideComplexInterval wideComplexMultiply(WideComplexInterval a,
                                        WideComplexInterval b) {
  const auto rr = wideMultiply(a.re, b.re);
  const auto ii = wideMultiply(a.im, b.im);
  const auto ri = wideMultiply(a.re, b.im);
  const auto ir = wideMultiply(a.im, b.re);
  return {.re = wideSubtract(rr, ii), .im = wideAdd(ri, ir)};
}
WideComplexInterval wideComplexScale(WideComplexInterval value, Wide factor) {
  return {.re = wideMultiply(value.re, {.lower = factor, .upper = factor}),
          .im = wideMultiply(value.im, {.lower = factor, .upper = factor})};
}
WideInterval wideDividePositive(WideInterval value, WideInterval denominator);
std::optional<WideComplexInterval> wideComplexDivide(WideComplexInterval a,
                                                     WideComplexInterval b) {
  const auto norm = wideAdd(wideSquare(b.re), wideSquare(b.im));
  if (!(norm.lower > 0.0L) || !std::isfinite(norm.upper)) {
    return std::nullopt;
  }
  const WideComplexInterval conjugate{.re = b.re, .im = wideNegate(b.im)};
  const auto numerator = wideComplexMultiply(a, conjugate);
  const auto re = wideDividePositive(numerator.re, norm);
  const auto im = wideDividePositive(numerator.im, norm);
  return WideComplexInterval{.re = re, .im = im};
}

bool finite(WideComplexInterval value) {
  return std::isfinite(value.re.lower) && std::isfinite(value.re.upper) &&
         std::isfinite(value.im.lower) && std::isfinite(value.im.upper);
}

WideInterval wideDividePositive(WideInterval value, WideInterval denominator) {
  if (!(denominator.lower > 0.0L)) {
    return {.lower = std::numeric_limits<Wide>::quiet_NaN(),
            .upper = std::numeric_limits<Wide>::quiet_NaN()};
  }
  const WideInterval reciprocal{
      .lower = std::nextafter(1.0L / denominator.upper,
                              -std::numeric_limits<Wide>::infinity()),
      .upper = std::nextafter(1.0L / denominator.lower,
                              std::numeric_limits<Wide>::infinity())};
  return wideMultiply(value, reciprocal);
}

struct BoundedTrig final {
  Scalar cosine;
  Scalar cosineRadius;
  Scalar sine;
  Scalar sineRadius;
};

Result<BoundedTrig> boundedTrig(Scalar angle, Limits limits) {
  const auto enclosure = detail::certifiedPhaseTrig(angle, 1.0, limits);
  if (!enclosure) {
    return Result<BoundedTrig>::failure(
        enclosure.status().code(), std::string(enclosure.status().message()));
  }
  const auto toCenterRadius =
      [](Wide center, Wide radius) -> std::optional<std::pair<Scalar, Scalar>> {
    const auto point = static_cast<Scalar>(center);
    if (!std::isfinite(point)) {
      return std::nullopt;
    }
    const Wide centerConversion = std::abs(center - static_cast<Wide>(point));
    const Wide combinedRadius = radius + centerConversion;
    const Wide totalRadius =
        combinedRadius == 0.0L
            ? 0.0L
            : std::nextafter(combinedRadius,
                             std::numeric_limits<Wide>::infinity());
    auto scalarRadius = static_cast<Scalar>(totalRadius);
    if (!std::isfinite(scalarRadius)) {
      return std::nullopt;
    }
    if (static_cast<Wide>(scalarRadius) < totalRadius) {
      scalarRadius =
          std::nextafter(scalarRadius, std::numeric_limits<Scalar>::infinity());
    }
    if (scalarRadius != 0.0) {
      scalarRadius =
          std::nextafter(scalarRadius, std::numeric_limits<Scalar>::infinity());
    }
    return std::pair{point, scalarRadius};
  };
  const auto cosine =
      toCenterRadius(enclosure.value().cosine, enclosure.value().cosineRadius);
  const auto sine =
      toCenterRadius(enclosure.value().sine, enclosure.value().sineRadius);
  if (!cosine || !sine) {
    return Result<BoundedTrig>::failure(
        ErrorCode::NoConvergence,
        "certified phase enclosure cannot be represented in binary64");
  }
  return Result<BoundedTrig>::success({.cosine = cosine->first,
                                       .cosineRadius = cosine->second,
                                       .sine = sine->first,
                                       .sineRadius = sine->second});
}

Result<Matrix> inverseCandidate(ConstMatrixView source, Limits limits) {
  const Index n = source.rows();
  if (n != source.columns()) {
    return fail<Matrix>(ErrorCode::DimensionMismatch,
                        "inverse requires square matrix");
  }
  if (n != 0U && n > std::numeric_limits<Index>::max() / n) {
    return fail<Matrix>(ErrorCode::SizeOverflow, "inverse extent overflow");
  }
  const Index square = n * n;
  if (square > (std::numeric_limits<Index>::max() / sizeof(Scalar) - n) / 2U) {
    return fail<Matrix>(ErrorCode::SizeOverflow,
                        "inverse byte extent overflow");
  }
  const Index elements = (2U * square) + n;
  const Index bytes = elements * sizeof(Scalar);
  constexpr std::size_t metadata =
      (2U * sizeof(Matrix)) + sizeof(std::vector<Scalar>);
  if (elements > limits.elements || metadata > limits.bytes ||
      bytes > limits.bytes - metadata) {
    return fail<Matrix>(ErrorCode::ResourceLimit,
                        "inverse workspace exceeds limits");
  }
  try {
    Matrix work(n, n);
    Matrix inverse(n, n);
    std::vector<Scalar> rowScales(n, 0.0);
    for (Index i = 0U; i < n; ++i) {
      for (Index j = 0U; j < n; ++j) {
        work.at(i, j) = source.at(i, j);
        inverse.at(i, j) = i == j ? 1.0 : 0.0;
        if (!std::isfinite(work.at(i, j))) {
          return fail<Matrix>(ErrorCode::NonFiniteInput,
                              "inverse candidate matrix must be finite");
        }
        rowScales[i] = std::max(rowScales[i], std::abs(work.at(i, j)));
      }
    }
    for (Index k = 0U; k < n; ++k) {
      Index pivot = k;
      Scalar ratio =
          rowScales[k] > 0.0 ? std::abs(work.at(k, k)) / rowScales[k] : 0.0;
      Scalar magnitude = std::abs(work.at(k, k));
      for (Index i = k + 1U; i < n; ++i) {
        const Scalar candidateRatio =
            rowScales[i] > 0.0 ? std::abs(work.at(i, k)) / rowScales[i] : 0.0;
        if (candidateRatio > ratio) {
          pivot = i;
          magnitude = std::abs(work.at(i, k));
          ratio = candidateRatio;
        }
      }
      if (!(magnitude > 0.0) || !std::isfinite(magnitude)) {
        return fail<Matrix>(ErrorCode::Singular, "inverse pivot is unresolved");
      }
      if (pivot != k) {
        for (Index j = 0U; j < n; ++j) {
          std::swap(work.at(pivot, j), work.at(k, j));
          std::swap(inverse.at(pivot, j), inverse.at(k, j));
        }
        std::swap(rowScales[pivot], rowScales[k]);
      }
      const Scalar diagonal = work.at(k, k);
      for (Index j = 0U; j < n; ++j) {
        work.at(k, j) /= diagonal;
        inverse.at(k, j) /= diagonal;
      }
      for (Index i = 0U; i < n; ++i) {
        if (i == k) {
          continue;
        }
        const Scalar factor = work.at(i, k);
        for (Index j = 0U; j < n; ++j) {
          work.at(i, j) -= factor * work.at(k, j);
          inverse.at(i, j) -= factor * inverse.at(k, j);
        }
      }
    }
    return Result<Matrix>::success(std::move(inverse));
  } catch (const std::bad_alloc&) {
    return fail<Matrix>(ErrorCode::ResourceLimit,
                        "inverse candidate allocation was denied");
  }
}

using ExactLimbs = std::array<std::uint64_t, 34U>;

struct ExactSignedSum final {
  ExactLimbs positive{};
  ExactLimbs negative{};
};

void addExactWord(ExactLimbs& limbs, Index index, std::uint64_t word) {
  for (; index < limbs.size() && word != 0U; ++index) {
    const std::uint64_t before = limbs.at(index);
    limbs.at(index) += word;
    word = limbs.at(index) < before ? 1U : 0U;
  }
}

void addExactScalar(ExactSignedSum& sum, Scalar value, bool negate = false) {
  const auto bits = std::bit_cast<std::uint64_t>(value);
  const bool negative = (((bits >> 63U) != 0U) != negate);
  const std::uint64_t exponent = (bits >> 52U) & 0x7ffU;
  std::uint64_t significand = bits & ((std::uint64_t{1U} << 52U) - 1U);
  Index shift = 0U;
  if (exponent != 0U) {
    significand |= std::uint64_t{1U} << 52U;
    shift = static_cast<Index>(exponent - 1U);
  }
  if (significand == 0U) {
    return;
  }
  ExactLimbs& target = negative ? sum.negative : sum.positive;
  const Index limb = shift / 64U;
  const auto bit = static_cast<unsigned>(shift % 64U);
  addExactWord(target, limb, significand << bit);
  if (bit != 0U) {
    addExactWord(target, limb + 1U, significand >> (64U - bit));
  }
}

int compareExact(const ExactLimbs& left, const ExactLimbs& right) {
  for (Index i = left.size(); i-- > 0U;) {
    if (left.at(i) != right.at(i)) {
      return left.at(i) < right.at(i) ? -1 : 1;
    }
  }
  return 0;
}

int exactSign(Scalar first, Scalar second, Scalar third = 0.0,
              bool subtractSecond = false, bool subtractThird = false) {
  ExactSignedSum sum{};
  addExactScalar(sum, first);
  addExactScalar(sum, second, subtractSecond);
  addExactScalar(sum, third, subtractThird);
  return compareExact(sum.positive, sum.negative);
}

bool finite(const WideComplex& value) {
  return std::isfinite(value.real()) && std::isfinite(value.imag());
}

Wide outwardUp(Wide value) {
  return std::nextafter(value, std::numeric_limits<Wide>::infinity());
}

Result<std::optional<bool>>
certifiesStateStability(ConstMatrixView state, Limits limits,
                        Index sweepCap = std::numeric_limits<Index>::max()) {
  const auto blockResult =
      detail::classifyBlockUpperTriangularStability(state, limits);
  if (!blockResult) {
    return Result<std::optional<bool>>::failure(
        blockResult.status().code(),
        std::string(blockResult.status().message()));
  }
  if (blockResult.value()) {
    return Result<std::optional<bool>>::success(blockResult.value());
  }
  const Index dimension = state.rows();
  if (dimension == 0U) {
    return Result<std::optional<bool>>::success(true);
  }
  Wide maximumRowBound = 0.0L;
  for (Index row = 0U; row < dimension; ++row) {
    Wide rowBound = 0.0L;
    for (Index column = 0U; column < dimension; ++column) {
      const Scalar value = state.at(row, column);
      rowBound = outwardUp(rowBound + std::abs(static_cast<Wide>(value)));
    }
    maximumRowBound = std::max(maximumRowBound, rowBound);
  }
  if (maximumRowBound < 1.0L) {
    return Result<std::optional<bool>>::success(true);
  }
  const auto candidate = detail::makeSchurCandidate(state, limits, sweepCap);
  if (!candidate) {
    return Result<std::optional<bool>>::failure(
        candidate.status().code(),
        std::string("state Schur candidate construction failed: ") +
            std::string(candidate.status().message()));
  }
  const auto dimensionSize = static_cast<std::size_t>(dimension);
  if (dimensionSize > std::numeric_limits<std::size_t>::max() / dimensionSize) {
    return Result<std::optional<bool>>::failure(
        ErrorCode::SizeOverflow, "state inverse extent overflow");
  }
  const std::size_t candidateSquare = dimensionSize * dimensionSize;
  if (candidateSquare > std::numeric_limits<std::size_t>::max() / 2U ||
      2U * candidateSquare >
          (std::numeric_limits<std::size_t>::max() -
           (2U * sizeof(Matrix) + sizeof(detail::SchurCandidate))) /
              sizeof(Scalar)) {
    return Result<std::optional<bool>>::failure(
        ErrorCode::SizeOverflow, "state candidate storage overflow");
  }
  const std::size_t candidateElements = 2U * candidateSquare;
  const std::size_t candidateBytes = (candidateElements * sizeof(Scalar)) +
                                     (2U * sizeof(Matrix)) +
                                     sizeof(detail::SchurCandidate);
  if (candidateElements > limits.elements || candidateBytes > limits.bytes) {
    return Result<std::optional<bool>>::failure(
        ErrorCode::ResourceLimit, "state candidate storage exceeds limits");
  }
  const Limits inverseLimits{.elements = limits.elements - candidateElements,
                             .bytes = limits.bytes - candidateBytes,
                             .evaluations = limits.evaluations};
  const auto inverse =
      inverseCandidate(candidate.value().q.view(), inverseLimits);
  if (!inverse) {
    return Result<std::optional<bool>>::failure(
        inverse.status().code(),
        std::string("state Schur basis inverse candidate failed: ") +
            std::string(inverse.status().message()));
  }
  const auto proof = detail::verifySchurCandidate(
      state, candidate.value(), inverse.value().view(), limits);
  if (!proof) {
    return Result<std::optional<bool>>::failure(
        proof.status().code(),
        std::string("state Schur stability proof failed: ") +
            std::string(proof.status().message()));
  }
  if (proof.value().inside == dimension && proof.value().outside == 0U &&
      proof.value().boundary == 0U) {
    return Result<std::optional<bool>>::success(true);
  }
  if (proof.value().outside != 0U || proof.value().boundary != 0U) {
    return Result<std::optional<bool>>::success(false);
  }
  return Result<std::optional<bool>>::failure(
      ErrorCode::NoConvergence, "state Schur root count is incomplete");
}

Result<CertifiedWideResponse> solveState(ConstMatrixView state,
                                         ConstVectorView input,
                                         ConstVectorView output, Scalar direct,
                                         Scalar omega, Limits limits) {
  const Index dimension = state.rows();
  if (dimension > std::numeric_limits<Index>::max() / 2U) {
    return fail<CertifiedWideResponse>(
        ErrorCode::SizeOverflow,
        "state certificate real-block extent overflow");
  }
  if (std::fegetround() != FE_TONEAREST ||
      !std::numeric_limits<Wide>::is_iec559) {
    return fail<CertifiedWideResponse>(
        ErrorCode::NoConvergence,
        "state response requires IEEE round-to-nearest");
  }
  const auto trigResult = boundedTrig(omega, limits);
  if (!trigResult) {
    return Result<CertifiedWideResponse>::failure(
        trigResult.status().code(), std::string(trigResult.status().message()));
  }
  const BoundedTrig trig = trigResult.value();
  std::vector<WideComplex> matrix(static_cast<std::size_t>(dimension) *
                                  dimension);
  const auto at = [&](Index row, Index column) -> WideComplex& {
    return matrix[(static_cast<std::size_t>(row) * dimension) + column];
  };
  std::vector<WideComplex> rhs(dimension);
  const WideComplex z{static_cast<Wide>(trig.cosine),
                      static_cast<Wide>(trig.sine)};
  for (Index row = 0U; row < dimension; ++row) {
    rhs[row] = static_cast<Wide>(input.at(row));
    for (Index column = 0U; column < dimension; ++column) {
      at(row, column) = (row == column ? z : WideComplex{}) -
                        static_cast<Wide>(state.at(row, column));
    }
  }
  for (Index column = 0U; column < dimension; ++column) {
    Index pivot = column;
    Wide magnitude = std::abs(at(column, column));
    for (Index row = column + 1U; row < dimension; ++row) {
      const Wide candidate = std::abs(at(row, column));
      if (candidate > magnitude) {
        pivot = row;
        magnitude = candidate;
      }
    }
    if (magnitude == 0.0L) {
      return fail<CertifiedWideResponse>(
          ErrorCode::IllConditioned,
          "state-space resolvent candidate could not be pivoted");
    }
    if (pivot != column) {
      std::swap(matrix[pivot], matrix[column]);
      std::swap(rhs[pivot], rhs[column]);
    }
    for (Index row = column + 1U; row < dimension; ++row) {
      const WideComplex factor = at(row, column) / at(column, column);
      at(row, column) = {};
      for (Index j = column + 1U; j < dimension; ++j) {
        at(row, j) -= factor * at(column, j);
      }
      rhs[row] -= factor * rhs[column];
    }
  }
  std::vector<WideComplex> solution(dimension);
  for (Index offset = 0U; offset < dimension; ++offset) {
    const Index row = dimension - 1U - offset;
    WideComplex value = rhs[row];
    for (Index column = row + 1U; column < dimension; ++column) {
      value -= at(row, column) * solution[column];
    }
    if (at(row, row) == WideComplex{}) {
      return fail<CertifiedWideResponse>(
          ErrorCode::IllConditioned,
          "state-space resolvent candidate has an unresolved pivot");
    }
    solution[row] = value / at(row, row);
    if (!finite(solution[row])) {
      return fail<CertifiedWideResponse>(ErrorCode::IllConditioned,
                                         "state-space solve is not finite");
    }
  }
  const Index doubled = 2U * dimension;
  Matrix realBlock(doubled, doubled);
  Wide constructionRadiusWide = 0.0L;
  for (Index row = 0U; row < dimension; ++row) {
    for (Index column = 0U; column < dimension; ++column) {
      const Wide wideReal =
          (row == column ? static_cast<Wide>(trig.cosine) : 0.0L) -
          static_cast<Wide>(state.at(row, column));
      const Scalar real =
          (row == column ? trig.cosine : 0.0) - state.at(row, column);
      const Scalar imag = row == column ? trig.sine : 0.0;
      if (!std::isfinite(real) || !std::isfinite(imag)) {
        return fail<CertifiedWideResponse>(
            ErrorCode::IllConditioned,
            "state resolvent candidate center is not representable");
      }
      realBlock.at(row, column) = real;
      realBlock.at(row, dimension + column) = -imag;
      realBlock.at(dimension + row, column) = imag;
      realBlock.at(dimension + row, dimension + column) = real;
      const Wide realRounding = std::abs(wideReal - static_cast<Wide>(real));
      const Wide realUncertainty =
          row == column ? static_cast<Wide>(trig.cosineRadius) : 0.0L;
      const Wide imagUncertainty =
          row == column ? static_cast<Wide>(trig.sineRadius) : 0.0L;
      constructionRadiusWide =
          std::max(constructionRadiusWide,
                   outwardUp(outwardUp(realUncertainty + realRounding) +
                             imagUncertainty));
    }
  }
  auto constructionRadius = static_cast<Scalar>(constructionRadiusWide);
  if (static_cast<Wide>(constructionRadius) < constructionRadiusWide) {
    constructionRadius = std::nextafter(
        constructionRadius, std::numeric_limits<Scalar>::infinity());
  }
  if (!std::isfinite(constructionRadius)) {
    return fail<CertifiedWideResponse>(
        ErrorCode::NoConvergence,
        "state resolvent uncertainty cannot be represented");
  }
  auto inverse = inverseCandidate(realBlock.view(), limits);
  if (!inverse) {
    const ErrorCode code =
        inverse.status().code() == ErrorCode::ResourceLimit ||
                inverse.status().code() == ErrorCode::SizeOverflow
            ? inverse.status().code()
            : ErrorCode::IllConditioned;
    return fail<CertifiedWideResponse>(
        code, "state resolvent inverse candidate failed");
  }
  const auto inverseNorm = detail::verifiedInverseInfinityNorm(
      realBlock.view(), inverse.value().view(), limits, constructionRadius);
  if (!inverseNorm) {
    const ErrorCode code =
        inverseNorm.status().code() == ErrorCode::ResourceLimit
            ? ErrorCode::ResourceLimit
            : ErrorCode::IllConditioned;
    return fail<CertifiedWideResponse>(
        code, "state resolvent inverse could not be certified");
  }
  Vector candidate(doubled);
  Vector rightHandSide(doubled);
  for (Index row = 0U; row < dimension; ++row) {
    const auto real = static_cast<Scalar>(solution[row].real());
    const auto imag = static_cast<Scalar>(solution[row].imag());
    if (!std::isfinite(real) || !std::isfinite(imag)) {
      return fail<CertifiedWideResponse>(
          ErrorCode::IllConditioned,
          "state candidate solution is not representable");
    }
    candidate.at(row) = real;
    candidate.at(dimension + row) = imag;
    rightHandSide.at(row) = input.at(row);
  }
  const auto residualBound = detail::verifiedResidualInfinityNorm(
      realBlock.view(), candidate.view(), rightHandSide.view(),
      constructionRadius);
  if (!residualBound) {
    const ErrorCode code =
        residualBound.status().code() == ErrorCode::ResourceLimit
            ? ErrorCode::ResourceLimit
            : ErrorCode::IllConditioned;
    return fail<CertifiedWideResponse>(
        code, "state solve residual could not be enclosed");
  }
  const Wide solutionError =
      outwardUp(static_cast<Wide>(inverseNorm.value()) * residualBound.value());
  Wide outputNorm = 0.0L;
  for (Index row = 0U; row < dimension; ++row) {
    outputNorm =
        outwardUp(outputNorm + std::abs(static_cast<Wide>(output.at(row))));
  }
  WideInterval hReal{.lower = static_cast<Wide>(direct),
                     .upper = static_cast<Wide>(direct)};
  WideInterval hImag{.lower = 0.0L, .upper = 0.0L};
  for (Index row = 0U; row < dimension; ++row) {
    const Wide coefficient = static_cast<Wide>(output.at(row));
    hReal = wideAdd(
        hReal, wideMultiply({.lower = coefficient, .upper = coefficient},
                            {.lower = static_cast<Wide>(candidate.at(row)),
                             .upper = static_cast<Wide>(candidate.at(row))}));
    hImag = wideAdd(
        hImag,
        wideMultiply(
            {.lower = coefficient, .upper = coefficient},
            {.lower = static_cast<Wide>(candidate.at(dimension + row)),
             .upper = static_cast<Wide>(candidate.at(dimension + row))}));
  }
  if (!std::isfinite(hReal.lower) || !std::isfinite(hReal.upper) ||
      !std::isfinite(hImag.lower) || !std::isfinite(hImag.upper)) {
    return fail<CertifiedWideResponse>(
        ErrorCode::IllConditioned,
        "state response center could not be enclosed");
  }
  const Wide centerReal = std::midpoint(hReal.lower, hReal.upper);
  const Wide centerImag = std::midpoint(hImag.lower, hImag.upper);
  const Wide arithmeticError =
      outwardUp(outwardUp(std::max(std::abs(centerReal - hReal.lower),
                                   std::abs(hReal.upper - centerReal)) +
                          std::max(std::abs(centerImag - hImag.lower),
                                   std::abs(hImag.upper - centerImag))) +
                outwardUp(2.0L * outputNorm * solutionError));
  if (!std::isfinite(centerReal) || !std::isfinite(centerImag) ||
      !std::isfinite(arithmeticError)) {
    return fail<CertifiedWideResponse>(
        ErrorCode::IllConditioned,
        "state response forward-error enclosure is not finite");
  }
  return Result<CertifiedWideResponse>::success(
      {.center = {centerReal, centerImag}, .errorL1 = arithmeticError});
}

} // namespace

namespace detail {

Result<std::optional<bool>>
certifyStateStability(ConstMatrixView state, Limits limits, Extent sweepCap) {
  return certifiesStateStability(state, limits, sweepCap);
}

} // namespace detail

Result<FilterResponse> transferResponse(const LinearSystem& system,
                                        ConstVectorView frequencyRadians,
                                        Limits limits) {
  const bool hasState = system.state.has_value();
  if (hasState != system.input.has_value() ||
      hasState != system.output.has_value()) {
    return fail<FilterResponse>(
        ErrorCode::DimensionMismatch,
        "state-space A, B and C must be supplied together");
  }
  const bool stateSpace = hasState;
  Matrix emptyState;
  Vector emptyInput;
  Vector emptyOutput;
  ConstMatrixView state = emptyState.view();
  ConstVectorView input = emptyInput.view();
  ConstVectorView output = emptyOutput.view();
  if (stateSpace) {
    state = *system.state;
    input = *system.input;
    output = *system.output;
  }
  if (stateSpace && !system.sections.empty()) {
    return fail<FilterResponse>(
        ErrorCode::InvalidDomain,
        "select either SOS or state-space coefficients");
  }
  if (stateSpace &&
      (state.rows() != state.columns() || input.size() != state.rows() ||
       output.size() != state.rows())) {
    return fail<FilterResponse>(ErrorCode::DimensionMismatch,
                                "state-space coefficient extents disagree");
  }
  if (!std::isfinite(system.direct) || !std::isfinite(system.delay_samples) ||
      system.delay_samples < 0.0) {
    return fail<FilterResponse>(ErrorCode::InvalidDomain,
                                "direct gain or delay is inadmissible");
  }
  if (!finite(frequencyRadians)) {
    return fail<FilterResponse>(ErrorCode::NonFiniteInput,
                                "frequency grid contains non-finite values");
  }
  constexpr Scalar pi = std::numbers::pi_v<Scalar>;
  for (Index i = 0U; i < frequencyRadians.size(); ++i) {
    if (frequencyRadians.at(i) < -pi || frequencyRadians.at(i) > pi) {
      return fail<FilterResponse>(
          ErrorCode::InvalidDomain,
          "frequency is outside the signed principal band");
    }
  }
  Index const dimension = stateSpace ? state.rows() : system.sections.size();
  for (const SOS& section : system.sections) {
    if (!std::isfinite(section.b0) || !std::isfinite(section.b1) ||
        !std::isfinite(section.b2) || !std::isfinite(section.a1) ||
        !std::isfinite(section.a2)) {
      return fail<FilterResponse>(ErrorCode::NonFiniteInput,
                                  "SOS coefficients must be finite");
    }
    if (exactSign(1.0, section.a1, section.a2) <= 0 ||
        exactSign(1.0, section.a1, section.a2, true) <= 0 ||
        exactSign(1.0, section.a2, 0.0, true) <= 0) {
      return fail<FilterResponse>(
          ErrorCode::InvalidDomain,
          "SOS denominator is not strictly Schur stable");
    }
  }
  if (stateSpace) {
    for (Index row = 0U; row < dimension; ++row) {
      if (!std::isfinite(input.at(row)) || !std::isfinite(output.at(row))) {
        return fail<FilterResponse>(ErrorCode::NonFiniteInput,
                                    "state-space vectors must be finite");
      }
      for (Index column = 0U; column < dimension; ++column) {
        if (!std::isfinite(state.at(row, column))) {
          return fail<FilterResponse>(ErrorCode::NonFiniteInput,
                                      "state-space matrix must be finite");
        }
      }
    }
  } else if (system.direct != 0.0) {
    return fail<FilterResponse>(
        ErrorCode::InvalidDomain,
        "SOS cascade stores gain in section numerators");
  }
  Index outputElements = 0U;
  Index outputBytes = 0U;
  Index stateElements = 0U;
  Index stateBytes = 0U;
  Index stateWorkspaceElements = 0U;
  Index stateVectorElements = 0U;
  Index stateArrayBytes = 0U;
  Index stateContainerBytes = 0U;
  Index combinedElements = 0U;
  Index stateComplexMatrixBytes = 0U;
  Index stateComplexVectorBytes = 0U;
  Index stateScalarVectorBytes = 0U;
  const bool needsStateWorkspace = stateSpace && dimension != 0U;
  if (!multiplySize(frequencyRadians.size(), 5U, outputElements) ||
      !multiplySize(frequencyRadians.size(),
                    sizeof(Scalar) + (2U * sizeof(Complex)), outputBytes) ||
      !multiplySize(dimension, dimension, stateElements) ||
      // Peak inside solveState: one WideComplex resolvent matrix, its two
      // vectors, a 2d real block (4d² Scalars), the pivoted inverse's work and
      // output (8d² Scalars), row scales, plus the later 2d solution vectors.
      // The inverse workspace and retained output are counted at their actual
      // element widths rather than using a Scalar-only multiplier.
      !multiplySize(stateElements, 14U, stateWorkspaceElements) ||
      !multiplySize(dimension, 6U, stateVectorElements) ||
      !addSize(stateWorkspaceElements, stateVectorElements) ||
      !multiplySize(stateElements, 12U * sizeof(Scalar), stateArrayBytes) ||
      !multiplySize(stateElements, sizeof(WideComplex),
                    stateComplexMatrixBytes) ||
      !multiplySize(dimension, 2U * sizeof(WideComplex),
                    stateComplexVectorBytes) ||
      !multiplySize(dimension, 2U * sizeof(Scalar), stateScalarVectorBytes) ||
      !addSize(stateArrayBytes, stateComplexMatrixBytes) ||
      !addSize(stateArrayBytes, stateComplexVectorBytes) ||
      !addSize(stateArrayBytes, stateScalarVectorBytes) ||
      (needsStateWorkspace &&
       !addSize(stateContainerBytes, (3U * sizeof(std::vector<WideComplex>)) +
                                         (3U * sizeof(Matrix)) +
                                         (2U * sizeof(Vector)) +
                                         sizeof(std::vector<Scalar>))) ||
      !addSize(stateBytes, stateArrayBytes) ||
      !addSize(stateBytes, stateContainerBytes) ||
      !addSize(combinedElements, outputElements) ||
      !addSize(combinedElements, stateWorkspaceElements) ||
      combinedElements > limits.elements || outputBytes > limits.bytes ||
      stateBytes > limits.bytes - outputBytes) {
    return fail<FilterResponse>(
        ErrorCode::ResourceLimit,
        "response output and solve workspace exceed limits");
  }
  Index phaseOutputElements = 0U;
  Index phaseOutputBytes = 0U;
  if (!multiplySize(frequencyRadians.size(), 3U, phaseOutputElements) ||
      !multiplySize(frequencyRadians.size(), sizeof(Scalar) + sizeof(Complex),
                    phaseOutputBytes) ||
      !addSize(phaseOutputBytes,
               sizeof(Vector) + sizeof(std::vector<Complex>)) ||
      phaseOutputElements > limits.elements ||
      phaseOutputBytes > limits.bytes) {
    return fail<FilterResponse>(ErrorCode::ResourceLimit,
                                "phase output reserve exceeds limits");
  }
  const Limits phaseLimits{.elements = limits.elements - phaseOutputElements,
                           .bytes = limits.bytes - phaseOutputBytes,
                           .evaluations = limits.evaluations};
  if (stateSpace) {
    const auto stability = certifiesStateStability(state, limits);
    if (!stability) {
      return Result<FilterResponse>::failure(
          stability.status().code(), std::string(stability.status().message()));
    }
    const std::optional<bool> stabilityValue = stability.value();
    if (!stabilityValue) {
      return fail<FilterResponse>(
          ErrorCode::NoConvergence,
          "state-space stability could not be certified");
    }
    if (!*stabilityValue) {
      return fail<FilterResponse>(ErrorCode::InvalidDomain,
                                  "state-space system is unstable or marginal");
    }
  }
  Vector angular(frequencyRadians.size());
  std::vector<Complex> response(frequencyRadians.size());
  for (Index i = 0U; i < frequencyRadians.size(); ++i) {
    WideComplexInterval valueEnclosure{
        .re = {.lower = static_cast<Wide>(system.direct),
               .upper = static_cast<Wide>(system.direct)},
        .im = {.lower = 0.0L, .upper = 0.0L}};
    if (stateSpace) {
      bool zeroInput = true;
      bool zeroOutput = true;
      for (Index row = 0U; row < dimension; ++row) {
        zeroInput = zeroInput && input.at(row) == 0.0;
        zeroOutput = zeroOutput && output.at(row) == 0.0;
      }
      if (zeroInput || zeroOutput) {
        valueEnclosure.re = {.lower = static_cast<Wide>(system.direct),
                             .upper = static_cast<Wide>(system.direct)};
      } else {
        auto solved = solveState(state, input, output, system.direct,
                                 frequencyRadians.at(i), phaseLimits);
        if (!solved) {
          return fail<FilterResponse>(solved.status().code(),
                                      "state-space response solve failed");
        }
        const Wide error = solved.value().errorL1;
        const auto bound = [error](Wide center) {
          if (error == 0.0L) {
            return WideInterval{.lower = center, .upper = center};
          }
          return WideInterval{
              .lower = std::nextafter(center - error,
                                      -std::numeric_limits<Wide>::infinity()),
              .upper = std::nextafter(center + error,
                                      std::numeric_limits<Wide>::infinity())};
        };
        valueEnclosure = {.re = bound(solved.value().center.real()),
                          .im = bound(solved.value().center.imag())};
      }
    } else if (!system.sections.empty()) {
      const auto phase =
          detail::certifiedPhaseTrig(frequencyRadians.at(i), 1.0, phaseLimits);
      if (!phase) {
        return Result<FilterResponse>::failure(
            phase.status().code(), std::string(phase.status().message()));
      }
      const auto phaseInterval = [](Wide center, Wide radius) {
        if (radius == 0.0L) {
          return WideInterval{.lower = center, .upper = center};
        }
        return WideInterval{
            .lower = std::nextafter(center - radius,
                                    -std::numeric_limits<Wide>::infinity()),
            .upper = std::nextafter(center + radius,
                                    std::numeric_limits<Wide>::infinity())};
      };
      const WideComplexInterval inverseZ{
          .re = phaseInterval(phase.value().cosine, phase.value().cosineRadius),
          .im = wideNegate(
              phaseInterval(phase.value().sine, phase.value().sineRadius))};
      const WideComplexInterval inverseZ2 =
          wideComplexMultiply(inverseZ, inverseZ);
      valueEnclosure = {.re = {.lower = 1.0L, .upper = 1.0L},
                        .im = {.lower = 0.0L, .upper = 0.0L}};
      for (const SOS& section : system.sections) {
        const WideComplexInterval numerator = wideComplexAdd(
            wideComplexAdd(
                {.re = {.lower = static_cast<Wide>(section.b0),
                        .upper = static_cast<Wide>(section.b0)},
                 .im = {.lower = 0.0L, .upper = 0.0L}},
                wideComplexScale(inverseZ, static_cast<Wide>(section.b1))),
            wideComplexScale(inverseZ2, static_cast<Wide>(section.b2)));
        const WideComplexInterval denominator = wideComplexAdd(
            wideComplexAdd(
                {.re = {.lower = 1.0L, .upper = 1.0L},
                 .im = {.lower = 0.0L, .upper = 0.0L}},
                wideComplexScale(inverseZ, static_cast<Wide>(section.a1))),
            wideComplexScale(inverseZ2, static_cast<Wide>(section.a2)));
        const auto sectionValue = wideComplexDivide(numerator, denominator);
        if (!sectionValue) {
          return fail<FilterResponse>(
              ErrorCode::IllConditioned,
              "SOS denominator could not be separated from zero");
        }
        valueEnclosure = wideComplexMultiply(valueEnclosure, *sectionValue);
        if (!finite(valueEnclosure)) {
          return fail<FilterResponse>(ErrorCode::IllConditioned,
                                      "SOS response interval is not finite");
        }
      }
    } else {
      valueEnclosure = {.re = {.lower = 1.0L, .upper = 1.0L},
                        .im = {.lower = 0.0L, .upper = 0.0L}};
    }
    const auto delayPhase = detail::certifiedPhaseTrig(
        frequencyRadians.at(i), system.delay_samples, phaseLimits);
    if (!delayPhase) {
      return Result<FilterResponse>::failure(
          delayPhase.status().code(),
          std::string(delayPhase.status().message()));
    }
    const auto phaseInterval = [](Wide center, Wide radius) {
      if (radius == 0.0L) {
        return WideInterval{.lower = center, .upper = center};
      }
      return WideInterval{
          .lower = std::nextafter(center - radius,
                                  -std::numeric_limits<Wide>::infinity()),
          .upper = std::nextafter(center + radius,
                                  std::numeric_limits<Wide>::infinity())};
    };
    const WideComplexInterval delayFactor{
        .re = phaseInterval(delayPhase.value().cosine,
                            delayPhase.value().cosineRadius),
        .im = wideNegate(phaseInterval(delayPhase.value().sine,
                                       delayPhase.value().sineRadius))};
    valueEnclosure = wideComplexMultiply(valueEnclosure, delayFactor);
    if (!finite(valueEnclosure)) {
      return fail<FilterResponse>(ErrorCode::IllConditioned,
                                  "complex response enclosure is not finite");
    }
    const Wide centerReal =
        std::midpoint(valueEnclosure.re.lower, valueEnclosure.re.upper);
    const Wide centerImag =
        std::midpoint(valueEnclosure.im.lower, valueEnclosure.im.upper);
    const auto storedReal = static_cast<Scalar>(centerReal);
    const auto storedImag = static_cast<Scalar>(centerImag);
    if (!std::isfinite(storedReal) || !std::isfinite(storedImag)) {
      const Wide maxValue =
          static_cast<Wide>(std::numeric_limits<Scalar>::max());
      const bool definitelyOutside = valueEnclosure.re.lower > maxValue ||
                                     valueEnclosure.re.upper < -maxValue ||
                                     valueEnclosure.im.lower > maxValue ||
                                     valueEnclosure.im.upper < -maxValue;
      return fail<FilterResponse>(
          definitelyOutside ? ErrorCode::NonFiniteResult
                            : ErrorCode::IllConditioned,
          definitelyOutside
              ? "complex response is outside binary64 range"
              : "complex response cannot be certified in binary64");
    }
    const Wide error = outwardUp(
        std::max(
            std::abs(static_cast<Wide>(storedReal) - valueEnclosure.re.lower),
            std::abs(valueEnclosure.re.upper - static_cast<Wide>(storedReal))) +
        std::max(
            std::abs(static_cast<Wide>(storedImag) - valueEnclosure.im.lower),
            std::abs(valueEnclosure.im.upper - static_cast<Wide>(storedImag))));
    const Wide magnitudeLower =
        std::max(std::abs(static_cast<Wide>(storedReal)),
                 std::abs(static_cast<Wide>(storedImag)));
    const Wide relativeBase = std::max(0.0L, magnitudeLower - error);
    const Wide tolerance =
        std::nextafter(std::nextafter(1.0e-12L + (1.0e-10L * relativeBase),
                                      -std::numeric_limits<Wide>::infinity()),
                       -std::numeric_limits<Wide>::infinity());
    if (!(error <= tolerance)) {
      return fail<FilterResponse>(
          ErrorCode::IllConditioned,
          "complex response error exceeds the Euclidean accuracy contract");
    }
    angular.at(i) = frequencyRadians.at(i);
    response[i] = Complex{storedReal, storedImag};
  }
  auto ownedResponse = ComplexVector::copy(response, limits);
  if (!ownedResponse) {
    return fail<FilterResponse>(ownedResponse.status().code(),
                                "complex response output exceeds limits");
  }
  return Result<FilterResponse>::success(
      FilterResponse{.angular_frequency = std::move(angular),
                     .response = std::move(ownedResponse).value()});
}

} // namespace vss::math::signal
