#include "signal/detail/StateCertificate.hpp"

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
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <vss/math/Array.hpp>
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
      const Index middle = lower + (upper - lower) / 2U;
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
      const Index out = target * d + channel;
      const Wide ya = rows.at(a, channel);
      const Wide yb = rows.at(b, channel);
      const Wide slope = hold ? 0.0L : (yb - ya) / h;
      const Wide y = hold ? ya : (1.0L - q) * ya + q * yb;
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
        jacobian.at(out, a * d + channel) = 1.0;
        continue;
      }
      const std::array<Wide, 5U> derivatives{1.0L - q, q, -(1.0L - q) * slope,
                                             -q * slope, slope};
      for (Wide derivative : derivatives) {
        if (!std::isfinite(derivative) ||
            std::abs(derivative) > std::numeric_limits<Scalar>::max()) {
          return interpolateFailure(ErrorCode::NonFiniteResult,
                                    "timing Jacobian is not representable");
        }
      }
      jacobian.at(out, a * d + channel) = static_cast<Scalar>(derivatives[0U]);
      jacobian.at(out, b * d + channel) = static_cast<Scalar>(derivatives[1U]);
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
  Index rhsElements = observed.size();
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
    for (Wide value : observations) {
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
  const std::uint64_t leftBits = std::bit_cast<std::uint64_t>(left);
  const std::uint64_t rightBits = std::bit_cast<std::uint64_t>(right);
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
    const unsigned retainedHighBits =
        static_cast<unsigned>(denominatorBits - 64);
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
  const Index baselineColumns =
      policy.detrend == Detrend::none
          ? 0U
          : (policy.detrend == Detrend::constant ? 1U : 2U);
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
                    15U * sizeof(Wide) + 6U * sizeof(std::vector<Wide>),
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
    const Wide weight =
        rowWeighted
            ? static_cast<Wide>(weights.rowWeights->at(i))
            : (frequencyWeighted ? static_cast<Wide>(weights.frequencyCounts[i])
                                 : 1.0L);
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
    const Wide weight =
        rowWeighted
            ? static_cast<Wide>(weights.rowWeights->at(i))
            : (frequencyWeighted ? static_cast<Wide>(weights.frequencyCounts[i])
                                 : 1.0L);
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
  const Wide center = origin + span * 0.5L;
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

struct WideInterval final {
  Wide lower;
  Wide upper;
};

WideInterval wideAdd(WideInterval a, WideInterval b) {
  return {
      std::nextafter(a.lower + b.lower, -std::numeric_limits<Wide>::infinity()),
      std::nextafter(a.upper + b.upper, std::numeric_limits<Wide>::infinity())};
}

WideInterval wideMultiply(WideInterval a, WideInterval b) {
  const Wide values[]{a.lower * b.lower, a.lower * b.upper, a.upper * b.lower,
                      a.upper * b.upper};
  const auto [low, high] =
      std::minmax_element(std::begin(values), std::end(values));
  return {std::nextafter(*low, -std::numeric_limits<Wide>::infinity()),
          std::nextafter(*high, std::numeric_limits<Wide>::infinity())};
}

WideInterval wideDividePositive(WideInterval value, Wide denominator) {
  return {std::nextafter(value.lower / denominator,
                         -std::numeric_limits<Wide>::infinity()),
          std::nextafter(value.upper / denominator,
                         std::numeric_limits<Wide>::infinity())};
}

struct BoundedTrig final {
  Scalar cosine;
  Scalar cosineRadius;
  Scalar sine;
  Scalar sineRadius;
};

BoundedTrig boundedTrig(Scalar angle) {
  if (std::fegetround() != FE_TONEAREST ||
      !std::numeric_limits<Wide>::is_iec559) {
    throw std::runtime_error(
        "bounded trigonometry requires IEEE round-to-nearest");
  }
  if (angle == 0.0)
    return {1.0, 0.0, 0.0, 0.0};
  const WideInterval x{static_cast<Wide>(angle), static_cast<Wide>(angle)};
  const WideInterval x2 = wideMultiply(x, x);
  const WideInterval negX2{-x2.upper, -x2.lower};
  WideInterval st = x, ss = x, ct{1.0L, 1.0L}, cs = ct;
  for (std::size_t k = 1U; k <= 32U; ++k) {
    st = wideDividePositive(wideMultiply(st, negX2),
                            static_cast<Wide>((2U * k) * (2U * k + 1U)));
    ct = wideDividePositive(wideMultiply(ct, negX2),
                            static_cast<Wide>((2U * k - 1U) * (2U * k)));
    ss = wideAdd(ss, st);
    cs = wideAdd(cs, ct);
  }
  const WideInterval sn =
      wideDividePositive(wideMultiply(st, negX2), 66.0L * 67.0L);
  const WideInterval cn =
      wideDividePositive(wideMultiply(ct, negX2), 65.0L * 66.0L);
  const Wide se = 2.0L * std::max(std::abs(sn.lower), std::abs(sn.upper));
  const Wide ce = 2.0L * std::max(std::abs(cn.lower), std::abs(cn.upper));
  const Wide sl =
      std::nextafter(ss.lower - se, -std::numeric_limits<Wide>::infinity());
  const Wide su =
      std::nextafter(ss.upper + se, std::numeric_limits<Wide>::infinity());
  const Wide cl =
      std::nextafter(cs.lower - ce, -std::numeric_limits<Wide>::infinity());
  const Wide cu =
      std::nextafter(cs.upper + ce, std::numeric_limits<Wide>::infinity());
  const Scalar sc = static_cast<Scalar>((sl + su) / 2.0L);
  const Scalar cc = static_cast<Scalar>((cl + cu) / 2.0L);
  const Scalar sr = std::nextafter(
      static_cast<Scalar>(std::max(std::abs(static_cast<Wide>(sc) - sl),
                                   std::abs(su - static_cast<Wide>(sc)))),
      std::numeric_limits<Scalar>::infinity());
  const Scalar cr = std::nextafter(
      static_cast<Scalar>(std::max(std::abs(static_cast<Wide>(cc) - cl),
                                   std::abs(cu - static_cast<Wide>(cc)))),
      std::numeric_limits<Scalar>::infinity());
  return {cc, cr, sc, sr};
}

Result<Matrix> inverseCandidate(ConstMatrixView source, Limits limits) {
  const Index n = source.rows();
  if (n != source.columns())
    return fail<Matrix>(ErrorCode::DimensionMismatch,
                        "inverse requires square matrix");
  if (n != 0U && n > std::numeric_limits<Index>::max() / n)
    return fail<Matrix>(ErrorCode::SizeOverflow, "inverse extent overflow");
  const Index square = n * n;
  if (n > limits.elements || square > (limits.elements - n) / 2U ||
      square > std::numeric_limits<Index>::max() / (2U * sizeof(Scalar)) ||
      n > std::numeric_limits<Index>::max() / sizeof(Scalar) ||
      square * 2U * sizeof(Scalar) >
          limits.bytes -
              std::min<std::size_t>(limits.bytes, n * sizeof(Scalar)))
    return fail<Matrix>(ErrorCode::ResourceLimit,
                        "inverse workspace exceeds limits");
  try {
    Matrix work(n, n), inverse(n, n);
    std::vector<Scalar> rowScales(n, 0.0);
    for (Index i = 0U; i < n; ++i) {
      for (Index j = 0U; j < n; ++j) {
        work.at(i, j) = source.at(i, j);
        inverse.at(i, j) = i == j ? 1.0 : 0.0;
        if (!std::isfinite(work.at(i, j)))
          return fail<Matrix>(ErrorCode::NonFiniteInput,
                              "inverse candidate matrix must be finite");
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
      if (!(magnitude > 0.0) || !std::isfinite(magnitude))
        return fail<Matrix>(ErrorCode::Singular, "inverse pivot is unresolved");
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
        if (i == k)
          continue;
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
    const std::uint64_t before = limbs[index];
    limbs[index] += word;
    word = limbs[index] < before ? 1U : 0U;
  }
}

void addExactScalar(ExactSignedSum& sum, Scalar value, bool negate = false) {
  const std::uint64_t bits = std::bit_cast<std::uint64_t>(value);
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
  const unsigned bit = static_cast<unsigned>(shift % 64U);
  addExactWord(target, limb, significand << bit);
  if (bit != 0U) {
    addExactWord(target, limb + 1U, significand >> (64U - bit));
  }
}

int compareExact(const ExactLimbs& left, const ExactLimbs& right) {
  for (Index i = left.size(); i-- > 0U;) {
    if (left[i] != right[i]) {
      return left[i] < right[i] ? -1 : 1;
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

Result<std::optional<bool>> certifiesStateStability(ConstMatrixView state,
                                                    Limits limits) {
  if (const auto blockResult =
          detail::classifyBlockUpperTriangularStability(state)) {
    return Result<std::optional<bool>>::success(blockResult);
  }
  const auto powerResult = detail::certifyContractivePower(state, limits);
  if (!powerResult) {
    return Result<std::optional<bool>>::failure(
        powerResult.status().code(), "state stability workspace denied");
  }
  if (powerResult.value()) {
    return Result<std::optional<bool>>::success(true);
  }
  const Index dimension = state.rows();
  if (dimension == 0U) {
    return Result<std::optional<bool>>::success(true);
  }
  bool diagonal = true;
  Wide maximumRowBound = 0.0L;
  for (Index row = 0U; row < dimension; ++row) {
    Wide rowBound = 0.0L;
    for (Index column = 0U; column < dimension; ++column) {
      const Scalar value = state.at(row, column);
      if (row != column && value != 0.0) {
        diagonal = false;
      }
      rowBound = outwardUp(rowBound + std::abs(static_cast<Wide>(value)));
    }
    maximumRowBound = std::max(maximumRowBound, rowBound);
  }
  if (diagonal) {
    for (Index i = 0U; i < dimension; ++i) {
      if (!(std::abs(state.at(i, i)) < 1.0)) {
        return Result<std::optional<bool>>::success(false);
      }
    }
    return Result<std::optional<bool>>::success(true);
  }
  if (maximumRowBound < 1.0L) {
    return Result<std::optional<bool>>::success(true);
  }
  return Result<std::optional<bool>>::success(std::nullopt);
}

Result<WideComplex> solveState(ConstMatrixView state, ConstVectorView input,
                               ConstVectorView output, Scalar direct,
                               Scalar omega, Limits limits) {
  const Index dimension = state.rows();
  if (dimension > std::numeric_limits<Index>::max() / 2U) {
    return fail<WideComplex>(ErrorCode::SizeOverflow,
                             "state certificate real-block extent overflow");
  }
  if (std::fegetround() != FE_TONEAREST ||
      !std::numeric_limits<Wide>::is_iec559) {
    return fail<WideComplex>(ErrorCode::NoConvergence,
                             "state response requires IEEE round-to-nearest");
  }
  const BoundedTrig trig = boundedTrig(omega);
  std::vector<std::vector<WideComplex>> matrix(
      dimension, std::vector<WideComplex>(dimension));
  std::vector<WideComplex> rhs(dimension);
  const WideComplex z{static_cast<Wide>(trig.cosine),
                      static_cast<Wide>(trig.sine)};
  for (Index row = 0U; row < dimension; ++row) {
    rhs[row] = static_cast<Wide>(input.at(row));
    for (Index column = 0U; column < dimension; ++column) {
      matrix[row][column] = (row == column ? z : WideComplex{}) -
                            static_cast<Wide>(state.at(row, column));
    }
  }
  for (Index column = 0U; column < dimension; ++column) {
    Index pivot = column;
    Wide magnitude = std::abs(matrix[column][column]);
    for (Index row = column + 1U; row < dimension; ++row) {
      const Wide candidate = std::abs(matrix[row][column]);
      if (candidate > magnitude) {
        pivot = row;
        magnitude = candidate;
      }
    }
    if (magnitude == 0.0L) {
      return fail<WideComplex>(ErrorCode::Singular,
                               "state-space resolvent is singular");
    }
    if (pivot != column) {
      std::swap(matrix[pivot], matrix[column]);
      std::swap(rhs[pivot], rhs[column]);
    }
    for (Index row = column + 1U; row < dimension; ++row) {
      const WideComplex factor = matrix[row][column] / matrix[column][column];
      matrix[row][column] = {};
      for (Index j = column + 1U; j < dimension; ++j) {
        matrix[row][j] -= factor * matrix[column][j];
      }
      rhs[row] -= factor * rhs[column];
    }
  }
  std::vector<WideComplex> solution(dimension);
  for (Index offset = 0U; offset < dimension; ++offset) {
    const Index row = dimension - 1U - offset;
    WideComplex value = rhs[row];
    for (Index column = row + 1U; column < dimension; ++column) {
      value -= matrix[row][column] * solution[column];
    }
    if (matrix[row][row] == WideComplex{}) {
      return fail<WideComplex>(ErrorCode::Singular,
                               "state-space resolvent is singular");
    }
    solution[row] = value / matrix[row][row];
    if (!finite(solution[row])) {
      return fail<WideComplex>(ErrorCode::IllConditioned,
                               "state-space solve is not finite");
    }
  }
  Wide residual = 0.0L;
  Wide rhsNorm = 0.0L;
  Wide solutionNorm = 0.0L;
  Wide matrixNorm = 0.0L;
  for (Index row = 0U; row < dimension; ++row) {
    WideComplex value = -static_cast<Wide>(input.at(row));
    Wide rowNorm = 0.0L;
    for (Index column = 0U; column < dimension; ++column) {
      const WideComplex coefficient = (row == column ? z : WideComplex{}) -
                                      static_cast<Wide>(state.at(row, column));
      value += coefficient * solution[column];
      rowNorm += std::abs(coefficient);
    }
    residual = std::hypot(residual, std::abs(value));
    rhsNorm = std::max(rhsNorm, std::abs(static_cast<Wide>(input.at(row))));
    solutionNorm = std::max(solutionNorm, std::abs(solution[row]));
    matrixNorm = std::max(matrixNorm, rowNorm);
  }
  const Wide solveResidualAllowance =
      256.0L * std::numeric_limits<Wide>::epsilon() *
      (matrixNorm * solutionNorm + rhsNorm) *
      static_cast<Wide>(std::max<Index>(1U, dimension));
  if (!(residual <= solveResidualAllowance)) {
    return fail<WideComplex>(ErrorCode::IllConditioned,
                             "state-space solve residual is uncertified");
  }
  WideComplex response{static_cast<Wide>(direct), 0.0L};
  for (Index i = 0U; i < dimension; ++i) {
    response += static_cast<Wide>(output.at(i)) * solution[i];
  }
  if (!finite(response)) {
    return fail<WideComplex>(ErrorCode::NonFiniteResult,
                             "state-space response is not representable");
  }
  const Index doubled = 2U * dimension;
  Matrix realBlock(doubled, doubled);
  Scalar constructionRadius = std::max(trig.cosineRadius, trig.sineRadius);
  for (Index row = 0U; row < dimension; ++row) {
    for (Index column = 0U; column < dimension; ++column) {
      const Scalar real =
          (row == column ? trig.cosine : 0.0) - state.at(row, column);
      const Scalar imag = row == column ? trig.sine : 0.0;
      if (!std::isfinite(real) || !std::isfinite(imag)) {
        return fail<WideComplex>(ErrorCode::NonFiniteResult,
                                 "state resolvent center is not representable");
      }
      realBlock.at(row, column) = real;
      realBlock.at(row, dimension + column) = -imag;
      realBlock.at(dimension + row, column) = imag;
      realBlock.at(dimension + row, dimension + column) = real;
      constructionRadius =
          std::max(constructionRadius,
                   std::nextafter(std::abs(real),
                                  std::numeric_limits<Scalar>::infinity()) -
                       std::abs(real));
    }
  }
  auto inverse = inverseCandidate(realBlock.view(), limits);
  if (!inverse) {
    return fail<WideComplex>(inverse.status().code(),
                             "state resolvent inverse candidate failed");
  }
  const auto inverseNorm = detail::verifiedInverseInfinityNorm(
      realBlock.view(), inverse.value().view(), limits, constructionRadius);
  if (!inverseNorm) {
    return fail<WideComplex>(ErrorCode::IllConditioned,
                             "state resolvent inverse could not be certified");
  }
  Vector candidate(doubled);
  Vector rightHandSide(doubled);
  Wide coordinateNorm = 0.0L;
  for (Index row = 0U; row < dimension; ++row) {
    const Scalar real = static_cast<Scalar>(solution[row].real());
    const Scalar imag = static_cast<Scalar>(solution[row].imag());
    if (!std::isfinite(real) || !std::isfinite(imag)) {
      return fail<WideComplex>(ErrorCode::NonFiniteResult,
                               "state candidate solution is not representable");
    }
    candidate.at(row) = real;
    candidate.at(dimension + row) = imag;
    rightHandSide.at(row) = input.at(row);
    coordinateNorm =
        std::max(coordinateNorm, std::max(std::abs(static_cast<Wide>(real)),
                                          std::abs(static_cast<Wide>(imag))));
  }
  const auto residualBound = detail::verifiedResidualInfinityNorm(
      realBlock.view(), candidate.view(), rightHandSide.view(),
      constructionRadius);
  if (!residualBound) {
    return fail<WideComplex>(residualBound.status().code(),
                             "state solve residual could not be enclosed");
  }
  const Wide solutionError =
      outwardUp(static_cast<Wide>(inverseNorm.value()) * residualBound.value());
  Wide outputNorm = 0.0L;
  for (Index row = 0U; row < dimension; ++row) {
    outputNorm =
        outwardUp(outputNorm + std::abs(static_cast<Wide>(output.at(row))));
  }
  const Wide responseMagnitude =
      std::abs(response.real()) + std::abs(response.imag());
  const Wide arithmeticError =
      128.0L * static_cast<Wide>(std::numeric_limits<Scalar>::epsilon()) *
      static_cast<Wide>(std::max<Index>(1U, dimension)) *
      (std::abs(static_cast<Wide>(direct)) + outputNorm * coordinateNorm +
       responseMagnitude);
  const Wide responseError =
      outwardUp(2.0L * outputNorm * solutionError + arithmeticError);
  const Wide responseTolerance = 1.0e-12L + 1.0e-10L * responseMagnitude;
  if (!(responseError <= responseTolerance)) {
    return fail<WideComplex>(ErrorCode::IllConditioned,
                             "state response error exceeds its contract");
  }
  return Result<WideComplex>::success(response);
}

} // namespace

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
  Index dimension = stateSpace ? state.rows() : system.sections.size();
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
    const auto stability = certifiesStateStability(state, limits);
    if (!stability) {
      return fail<FilterResponse>(
          stability.status().code(),
          "state stability certificate resource failure");
    }
    if (!stability.value() || !*stability.value()) {
      if (stability.value() && !*stability.value()) {
        return fail<FilterResponse>(
            ErrorCode::InvalidDomain,
            "state-space system is unstable or marginal");
      }
      return fail<FilterResponse>(
          ErrorCode::NoConvergence,
          "state-space stability could not be certified");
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
  if (!multiplySize(frequencyRadians.size(), 5U, outputElements) ||
      !multiplySize(frequencyRadians.size(),
                    sizeof(Scalar) + 2U * sizeof(Complex), outputBytes) ||
      !multiplySize(dimension, dimension, stateElements) ||
      !multiplySize(stateElements, 14U, stateWorkspaceElements) ||
      !multiplySize(dimension, 8U, stateVectorElements) ||
      !addSize(stateWorkspaceElements, stateVectorElements) ||
      !multiplySize(stateWorkspaceElements, sizeof(Scalar), stateArrayBytes) ||
      !multiplySize(dimension, sizeof(std::vector<WideComplex>),
                    stateContainerBytes) ||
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
  Vector angular(frequencyRadians.size());
  std::vector<Complex> response(frequencyRadians.size());
  for (Index i = 0U; i < frequencyRadians.size(); ++i) {
    const Wide omega = static_cast<Wide>(frequencyRadians.at(i));
    WideComplex value{static_cast<Wide>(system.direct), 0.0L};
    if (stateSpace) {
      auto solved = solveState(state, input, output, system.direct,
                               frequencyRadians.at(i), limits);
      if (!solved) {
        return fail<FilterResponse>(solved.status().code(),
                                    "state-space response solve failed");
      }
      value = solved.value();
    } else if (!system.sections.empty()) {
      value = {1.0L, 0.0L};
      const WideComplex inverseZ{std::cos(omega), -std::sin(omega)};
      const WideComplex inverseZ2 = inverseZ * inverseZ;
      for (const SOS& section : system.sections) {
        const WideComplex numerator = static_cast<Wide>(section.b0) +
                                      static_cast<Wide>(section.b1) * inverseZ +
                                      static_cast<Wide>(section.b2) * inverseZ2;
        const WideComplex denominator =
            1.0L + static_cast<Wide>(section.a1) * inverseZ +
            static_cast<Wide>(section.a2) * inverseZ2;
        if (denominator == WideComplex{}) {
          return fail<FilterResponse>(
              ErrorCode::Singular,
              "SOS denominator vanishes at requested frequency");
        }
        value *= numerator / denominator;
        if (!finite(value)) {
          return fail<FilterResponse>(ErrorCode::NonFiniteResult,
                                      "SOS response is not representable");
        }
      }
    } else {
      value = {1.0L, 0.0L};
    }
    const Wide phase =
        std::remainder(omega * static_cast<Wide>(system.delay_samples),
                       2.0L * std::numbers::pi_v<Wide>);
    value *= WideComplex{std::cos(phase), -std::sin(phase)};
    if (!finite(value) ||
        std::abs(value.real()) > std::numeric_limits<Scalar>::max() ||
        std::abs(value.imag()) > std::numeric_limits<Scalar>::max()) {
      return fail<FilterResponse>(ErrorCode::NonFiniteResult,
                                  "complex response is outside binary64 range");
    }
    angular.at(i) = frequencyRadians.at(i);
    response[i] = Complex{static_cast<Scalar>(value.real()),
                          static_cast<Scalar>(value.imag())};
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
