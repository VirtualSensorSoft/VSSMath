#include "StateCertificate.hpp"

#include "ExactRational.hpp"

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <new>
#include <span>
#include <vector>
#include <vss/math/Error.hpp>

namespace vss::math::signal::detail {
namespace {

constexpr Scalar negativeInfinity = -std::numeric_limits<Scalar>::infinity();
constexpr Scalar positiveInfinity = std::numeric_limits<Scalar>::infinity();

Scalar addUp(Scalar left, Scalar right) noexcept {
  if (left == 0.0)
    return right;
  if (right == 0.0)
    return left;
  return std::nextafter(left + right, positiveInfinity);
}

Scalar addDown(Scalar left, Scalar right) noexcept {
  if (left == 0.0)
    return right;
  if (right == 0.0)
    return left;
  return std::nextafter(left + right, negativeInfinity);
}

Scalar subtractUp(Scalar left, Scalar right) noexcept {
  if (right == 0.0)
    return left;
  if (left == right)
    return 0.0;
  return std::nextafter(left - right, positiveInfinity);
}

Scalar subtractDown(Scalar left, Scalar right) noexcept {
  if (right == 0.0)
    return left;
  if (left == right)
    return 0.0;
  return std::nextafter(left - right, negativeInfinity);
}

bool cut(ConstMatrixView matrix, Extent boundary) noexcept {
  for (Extent row = boundary; row < matrix.rows(); ++row) {
    for (Extent column = 0U; column < boundary; ++column) {
      if (matrix.at(row, column) != 0.0)
        return false;
    }
  }
  return true;
}

struct Enclosure final {
  Scalar lower;
  Scalar upper;
};

Enclosure product(Enclosure left, Scalar right) noexcept {
  if (right == 0.0)
    return {0.0, 0.0};
  const Scalar a = left.lower * right;
  const Scalar b = left.upper * right;
  return {std::nextafter(std::min(a, b), negativeInfinity),
          std::nextafter(std::max(a, b), positiveInfinity)};
}

Enclosure sum(Enclosure left, Enclosure right) noexcept {
  return {addDown(left.lower, right.lower), addUp(left.upper, right.upper)};
}

Enclosure multiply(Enclosure left, Scalar right) noexcept {
  if (right == 0.0)
    return {0.0, 0.0};
  const Scalar a = left.lower * right;
  const Scalar b = left.upper * right;
  return {std::nextafter(std::min(a, b), negativeInfinity),
          std::nextafter(std::max(a, b), positiveInfinity)};
}

Enclosure coefficient(Scalar value, Scalar radius) noexcept {
  if (radius == 0.0)
    return {value, value};
  return {subtractDown(value, radius), addUp(value, radius)};
}

Scalar magnitude(Enclosure value) noexcept {
  return std::max(std::abs(value.lower), std::abs(value.upper));
}

std::optional<bool> classifyOne(ConstMatrixView matrix,
                                Extent offset) noexcept {
  return std::abs(matrix.at(offset, offset)) < 1.0;
}

std::optional<bool> classifyTwo(ConstMatrixView matrix, Extent offset) {
  try {
    CertificateBudget budget(32768U, 8192U, 1U);
    const ExactRational a =
        ExactRational::fromBinary64(budget, matrix.at(offset, offset));
    const ExactRational b =
        ExactRational::fromBinary64(budget, matrix.at(offset, offset + 1U));
    const ExactRational c =
        ExactRational::fromBinary64(budget, matrix.at(offset + 1U, offset));
    const ExactRational d = ExactRational::fromBinary64(
        budget, matrix.at(offset + 1U, offset + 1U));
    const ExactRational one(budget, 1);
    const ExactRational zero(budget, 0);
    ExactRational trace(a);
    trace.add(d);
    ExactRational determinant(a);
    determinant.multiply(d);
    ExactRational cross(b);
    cross.multiply(c);
    determinant.subtract(cross);
    ExactRational first(one);
    first.subtract(trace);
    first.add(determinant);
    ExactRational second(one);
    second.add(trace);
    second.add(determinant);
    ExactRational third(one);
    third.subtract(determinant);
    return first.compare(zero) > 0 && second.compare(zero) > 0 &&
           third.compare(zero) > 0;
  } catch (...) {
    return std::nullopt;
  }
}

Result<bool> exactSimilarityResidualIsZero(ConstMatrixView original,
                                           ConstMatrixView candidateQ,
                                           ConstMatrixView candidateT,
                                           Limits limits) {
  try {
    CertificateBudget budget(limits.bytes, limits.elements, 1U);
    for (Extent row = 0U; row < original.rows(); ++row) {
      for (Extent column = 0U; column < original.columns(); ++column) {
        ExactRational left(budget, 0);
        ExactRational right(budget, 0);
        for (Extent inner = 0U; inner < original.columns(); ++inner) {
          auto leftTerm =
              ExactRational::fromBinary64(budget, original.at(row, inner));
          leftTerm.multiply(ExactRational::fromBinary64(
              budget, candidateQ.at(inner, column)));
          left.add(leftTerm);

          auto rightTerm =
              ExactRational::fromBinary64(budget, candidateQ.at(row, inner));
          rightTerm.multiply(ExactRational::fromBinary64(
              budget, candidateT.at(inner, column)));
          right.add(rightTerm);
        }
        left.subtract(right);
        if (!left.isZero())
          return Result<bool>::success(false);
      }
    }
  } catch (const BudgetExceeded&) {
    return Result<bool>::failure(ErrorCode::ResourceLimit,
                                 "exact similarity check exceeded its budget");
  } catch (const std::bad_alloc&) {
    return Result<bool>::failure(ErrorCode::ResourceLimit,
                                 "exact similarity storage was denied");
  }
  return Result<bool>::success(true);
}

using Wide = long double;

bool finiteWideMatrix(const Wide* matrix, Extent dimension) noexcept {
  const std::size_t square = static_cast<std::size_t>(dimension) * dimension;
  for (std::size_t i = 0U; i < square; ++i) {
    if (!std::isfinite(matrix[i]))
      return false;
  }
  return true;
}

bool applyHouseholder(Wide* matrix, Extent dimension, Extent first,
                      std::span<const Wide> reflector, bool left,
                      Wide* work) noexcept {
  const Extent length = reflector.size();
  if (left) {
    for (Extent column = 0U; column < dimension; ++column) {
      Wide dot = 0.0L;
      for (Extent i = 0U; i < length; ++i) {
        dot += reflector[i] * matrix[(first + i) * dimension + column];
      }
      work[column] = 2.0L * dot;
    }
    for (Extent i = 0U; i < length; ++i) {
      for (Extent column = 0U; column < dimension; ++column) {
        matrix[(first + i) * dimension + column] -= reflector[i] * work[column];
      }
    }
  } else {
    for (Extent row = 0U; row < dimension; ++row) {
      Wide dot = 0.0L;
      for (Extent i = 0U; i < length; ++i) {
        dot += matrix[row * dimension + first + i] * reflector[i];
      }
      work[row] = 2.0L * dot;
    }
    for (Extent row = 0U; row < dimension; ++row) {
      for (Extent i = 0U; i < length; ++i) {
        matrix[row * dimension + first + i] -= work[row] * reflector[i];
      }
    }
  }
  return finiteWideMatrix(matrix, dimension);
}

} // namespace

Result<SchurCandidate> makeSchurCandidate(ConstMatrixView matrix, Limits limits,
                                          Extent sweepCap) {
#if defined(__FAST_MATH__)
  return Result<SchurCandidate>::failure(
      ErrorCode::NoConvergence,
      "Schur candidate requires IEEE arithmetic without fast-math");
#endif
  const Extent n = matrix.rows();
  if (n != matrix.columns()) {
    return Result<SchurCandidate>::failure(ErrorCode::DimensionMismatch,
                                           "Schur candidate requires square A");
  }
  Wide maximum = 0.0L;
  for (Extent row = 0U; row < n; ++row) {
    for (Extent column = 0U; column < n; ++column) {
      const Scalar value = matrix.at(row, column);
      if (!std::isfinite(value)) {
        return Result<SchurCandidate>::failure(ErrorCode::NonFiniteInput,
                                               "Schur input must be finite");
      }
      maximum = std::max(maximum, std::abs(static_cast<Wide>(value)));
    }
  }
  if (n == 0U) {
    return Result<SchurCandidate>::success(
        SchurCandidate{Matrix{}, Matrix{}, 0, 0U});
  }
  if (!std::numeric_limits<Wide>::is_iec559 ||
      std::numeric_limits<Wide>::radix != 2 ||
      std::numeric_limits<Wide>::digits < std::numeric_limits<Scalar>::digits ||
      std::numeric_limits<Wide>::max_exponent <
          std::numeric_limits<Scalar>::max_exponent ||
      std::fegetround() != FE_TONEAREST) {
    return Result<SchurCandidate>::failure(
        ErrorCode::NoConvergence, "Schur candidate requires compatible binary "
                                  "round-to-nearest arithmetic");
  }
  volatile Wide minimumNormal = std::numeric_limits<Wide>::min();
  volatile Wide minimumHalf = minimumNormal * 0.5L;
  if (!(minimumHalf > 0.0L) ||
      std::numeric_limits<Wide>::denorm_min() == 0.0L) {
    return Result<SchurCandidate>::failure(
        ErrorCode::NoConvergence, "Schur candidate requires gradual underflow");
  }
  if (n > std::numeric_limits<std::size_t>::max() / n) {
    return Result<SchurCandidate>::failure(ErrorCode::SizeOverflow,
                                           "Schur candidate extent overflow");
  }
  const std::size_t square = static_cast<std::size_t>(n) * n;
  if (n > std::numeric_limits<std::size_t>::max() / 32U) {
    return Result<SchurCandidate>::failure(ErrorCode::SizeOverflow,
                                           "Schur work-vector extent overflow");
  }
  const std::size_t workVectorSlots = 32U * n;
  if (square >
      (std::numeric_limits<std::size_t>::max() - workVectorSlots) / 18U) {
    return Result<SchurCandidate>::failure(ErrorCode::SizeOverflow,
                                           "Schur workspace extent overflow");
  }
  const std::size_t workspaceSlots = 18U * square + workVectorSlots;
  if (square >
      (std::numeric_limits<std::size_t>::max() - workspaceSlots) / 2U) {
    return Result<SchurCandidate>::failure(ErrorCode::SizeOverflow,
                                           "Schur output extent overflow");
  }
  const std::size_t allSlots = workspaceSlots + 2U * square;
  if (allSlots > limits.elements ||
      workspaceSlots > std::numeric_limits<std::size_t>::max() / sizeof(Wide) ||
      2U * square > std::numeric_limits<std::size_t>::max() / sizeof(Scalar)) {
    return Result<SchurCandidate>::failure(ErrorCode::ResourceLimit,
                                           "Schur workspace exceeds limits");
  }
  const std::size_t metadataBytes = sizeof(std::unique_ptr<Wide[]>) +
                                    2U * sizeof(Matrix) +
                                    sizeof(SchurCandidate);
  const std::size_t workspaceBytes = workspaceSlots * sizeof(Wide);
  const std::size_t outputBytes = 2U * square * sizeof(Scalar);
  if (metadataBytes > limits.bytes ||
      workspaceBytes > limits.bytes - metadataBytes ||
      outputBytes > limits.bytes - metadataBytes - workspaceBytes) {
    return Result<SchurCandidate>::failure(
        ErrorCode::ResourceLimit, "Schur workspace exceeds byte limit");
  }
  if (n > (std::numeric_limits<Extent>::max() - 1U) / 128U) {
    return Result<SchurCandidate>::failure(ErrorCode::SizeOverflow,
                                           "Schur sweep cap overflow");
  }
  const Extent productionCap = 128U * std::max<Extent>(1U, n);
  const Extent cap = std::min(sweepCap, productionCap);

  try {
    std::unique_ptr<Wide[]> arena(new (std::nothrow) Wide[workspaceSlots]{});
    if (!arena) {
      return Result<SchurCandidate>::failure(
          ErrorCode::ResourceLimit, "Schur workspace allocation denied");
    }
    Wide* h = arena.get();
    Wide* q = h + square;
    Wide* reflector = q + square;
    Wide* work = reflector + 3U * n;
    for (Extent i = 0U; i < n; ++i) {
      q[i * n + i] = 1.0L;
    }
    int scaleExponent = 0;
    if (maximum != 0.0L) {
      const int exponent = std::ilogb(maximum);
      if (exponent == FP_ILOGB0 || exponent == FP_ILOGBNAN ||
          exponent == std::numeric_limits<int>::max()) {
        return Result<SchurCandidate>::failure(
            ErrorCode::NoConvergence, "Schur input scale is not representable");
      }
      scaleExponent = exponent + 1;
    }
    for (Extent row = 0U; row < n; ++row) {
      for (Extent column = 0U; column < n; ++column) {
        const Scalar original = matrix.at(row, column);
        const Wide scaled =
            std::ldexp(static_cast<Wide>(original), -scaleExponent);
        if (!std::isfinite(scaled) || (original != 0.0 && scaled == 0.0L)) {
          return Result<SchurCandidate>::failure(
              ErrorCode::NoConvergence, "Schur scaling lost an input entry");
        }
        h[row * n + column] = scaled;
      }
    }

    for (Extent column = 0U; column + 2U < n; ++column) {
      const Extent first = column + 1U;
      const Extent length = n - first;
      Wide vectorScale = 0.0L;
      for (Extent i = 0U; i < length; ++i) {
        reflector[i] = h[(first + i) * n + column];
        vectorScale = std::max(vectorScale, std::abs(reflector[i]));
      }
      if (vectorScale == 0.0L)
        continue;
      Wide norm = 0.0L;
      for (Extent i = 0U; i < length; ++i) {
        reflector[i] /= vectorScale;
        norm = std::hypot(norm, reflector[i]);
      }
      const Wide alpha = -std::copysign(norm, reflector[0]);
      reflector[0] -= alpha;
      Wide vectorNorm = 0.0L;
      for (Extent i = 0U; i < length; ++i)
        vectorNorm = std::hypot(vectorNorm, reflector[i]);
      if (!(vectorNorm > 0.0L) || !std::isfinite(vectorNorm)) {
        return Result<SchurCandidate>::failure(ErrorCode::NoConvergence,
                                               "Hessenberg reflector failed");
      }
      for (Extent i = 0U; i < length; ++i)
        reflector[i] /= vectorNorm;
      const std::span<const Wide> v(reflector, length);
      if (!applyHouseholder(h, n, first, v, true, work) ||
          !applyHouseholder(h, n, first, v, false, work) ||
          !applyHouseholder(q, n, first, v, false, work)) {
        return Result<SchurCandidate>::failure(
            ErrorCode::NoConvergence, "Hessenberg reduction overflowed");
      }
      for (Extent row = first + 1U; row < n; ++row)
        h[row * n + column] = 0.0L;
    }

    Extent sweeps = 0U;
    Extent stagnation = 0U;
    for (;;) {
      bool deflated = false;
      const Wide epsilon = std::numeric_limits<Wide>::epsilon();
      const Wide safeMinimum = std::numeric_limits<Wide>::min();
      for (Extent row = 1U; row < n; ++row) {
        const Wide threshold = 32.0L * epsilon *
                                   (std::abs(h[(row - 1U) * n + row - 1U]) +
                                    std::abs(h[row * n + row])) +
                               safeMinimum;
        if (std::abs(h[row * n + row - 1U]) <= threshold &&
            h[row * n + row - 1U] != 0.0L) {
          h[row * n + row - 1U] = 0.0L;
          deflated = true;
        }
      }
      if (deflated)
        stagnation = 0U;

      Extent lower = 0U;
      Extent upper = 0U;
      bool found = false;
      Extent row = n - 1U;
      while (row > 0U) {
        if (h[row * n + row - 1U] == 0.0L) {
          --row;
          continue;
        }
        const Extent end = row;
        Extent begin = row - 1U;
        while (begin > 0U && h[begin * n + begin - 1U] != 0.0L)
          --begin;
        if (end - begin >= 2U) {
          lower = begin;
          upper = end;
          found = true;
          break;
        }
        row = begin;
      }
      if (!found)
        break;
      if (sweeps >= cap) {
        return Result<SchurCandidate>::failure(
            ErrorCode::NoConvergence,
            "Francis iteration reached its sweep cap");
      }

      Wide localScale = 0.0L;
      for (Extent r = upper - 2U; r <= upper; ++r) {
        for (Extent c = upper - 2U; c <= upper; ++c)
          localScale = std::max(localScale, std::abs(h[r * n + c]));
      }
      if (!(localScale > 0.0L) || !std::isfinite(localScale)) {
        return Result<SchurCandidate>::failure(
            ErrorCode::NoConvergence, "Francis shift scale is invalid");
      }
      Wide a = (h[(upper - 1U) * n + upper - 1U] + h[upper * n + upper]) /
               localScale;
      Wide b = (h[(upper - 1U) * n + upper - 1U] * h[upper * n + upper] -
                h[(upper - 1U) * n + upper] * h[upper * n + upper - 1U]) /
               (localScale * localScale);
      if (stagnation >= 10U) {
        const Wide previous =
            upper >= 2U ? std::abs(h[(upper - 1U) * n + upper - 2U]) : 0.0L;
        const Wide mu = h[upper * n + upper] +
                        (stagnation % 20U == 0U ? -0.75L : 0.75L) *
                            (std::abs(h[upper * n + upper - 1U]) + previous);
        const Wide scaledMu = mu / localScale;
        a = 2.0L * scaledMu;
        b = scaledMu * scaledMu;
      }
      const Wide h00 = h[lower * n + lower] / localScale;
      const Wide h01 = h[lower * n + lower + 1U] / localScale;
      const Wide h10 = h[(lower + 1U) * n + lower] / localScale;
      const Wide h11 = h[(lower + 1U) * n + lower + 1U] / localScale;
      reflector[0] = h00 * h00 + h01 * h10 - a * h00 + b;
      reflector[1] = h10 * (h00 + h11 - a);
      reflector[2] = h10 * (h[(lower + 2U) * n + lower + 1U] / localScale);

      for (Extent k = lower; k < upper; ++k) {
        const Extent first = k;
        const Extent length = std::min<Extent>(3U, upper - k + 1U);
        if (k != lower) {
          for (Extent i = 0U; i < length; ++i)
            reflector[i] = h[(k + i) * n + k - 1U];
        }
        Wide norm = 0.0L;
        for (Extent i = 0U; i < length; ++i)
          norm = std::hypot(norm, reflector[i]);
        if (norm == 0.0L)
          continue;
        const Wide alpha = -std::copysign(norm, reflector[0]);
        reflector[0] -= alpha;
        Wide vectorNorm = 0.0L;
        for (Extent i = 0U; i < length; ++i)
          vectorNorm = std::hypot(vectorNorm, reflector[i]);
        if (!(vectorNorm > 0.0L) || !std::isfinite(vectorNorm)) {
          return Result<SchurCandidate>::failure(ErrorCode::NoConvergence,
                                                 "Francis reflector failed");
        }
        for (Extent i = 0U; i < length; ++i)
          reflector[i] /= vectorNorm;
        const std::span<const Wide> v(reflector, length);
        if (!applyHouseholder(h, n, first, v, true, work) ||
            !applyHouseholder(h, n, first, v, false, work) ||
            !applyHouseholder(q, n, first, v, false, work)) {
          return Result<SchurCandidate>::failure(
              ErrorCode::NoConvergence, "Francis bulge chase overflowed");
        }
        if (k != lower && k + 2U <= upper) {
          for (Extent i = k + 2U; i <= upper; ++i)
            h[i * n + k - 1U] = 0.0L;
        }
      }
      ++sweeps;
      if (deflated)
        stagnation = 0U;
      else
        ++stagnation;
      if (!finiteWideMatrix(h, n) || !finiteWideMatrix(q, n)) {
        return Result<SchurCandidate>::failure(
            ErrorCode::NoConvergence, "Francis candidate became nonfinite");
      }
    }

    Matrix candidateQ(n, n);
    Matrix candidateT(n, n);
    for (Extent row = 0U; row < n; ++row) {
      for (Extent column = 0U; column < n; ++column) {
        const Wide qValue = q[row * n + column];
        const Wide tValue = h[row * n + column];
        const Scalar qPoint = static_cast<Scalar>(qValue);
        const Scalar tPoint = static_cast<Scalar>(tValue);
        if (!std::isfinite(qPoint) || !std::isfinite(tPoint) ||
            (qValue != 0.0L && qPoint == 0.0) ||
            (tValue != 0.0L && tPoint == 0.0)) {
          return Result<SchurCandidate>::failure(
              ErrorCode::NoConvergence,
              "Schur candidate cannot be frozen to binary64");
        }
        candidateQ.at(row, column) = qPoint;
        candidateT.at(row, column) = tPoint;
      }
    }
    return Result<SchurCandidate>::success(SchurCandidate{
        std::move(candidateQ), std::move(candidateT), scaleExponent, sweeps});
  } catch (const std::bad_alloc&) {
    return Result<SchurCandidate>::failure(ErrorCode::ResourceLimit,
                                           "Schur workspace allocation denied");
  }
}

std::optional<bool>
classifyBlockUpperTriangularStability(ConstMatrixView matrix) {
  if (matrix.rows() != matrix.columns())
    return std::nullopt;
  const Extent n = matrix.rows();
  for (Extent row = 0U; row < n; ++row) {
    for (Extent column = 0U; column < n; ++column) {
      if (!std::isfinite(matrix.at(row, column)))
        return std::nullopt;
    }
  }
  Extent begin = 0U;
  while (begin < n) {
    const Extent oneEnd = begin + 1U;
    const bool oneCut = cut(matrix, oneEnd);
    if (oneCut) {
      const auto stable = classifyOne(matrix, begin);
      if (!stable || !*stable)
        return stable;
      begin = oneEnd;
      continue;
    }
    if (n - begin < 2U || !cut(matrix, begin + 2U))
      return std::nullopt;
    const auto stable = classifyTwo(matrix, begin);
    if (!stable || !*stable)
      return stable;
    begin += 2U;
  }
  return true;
}

Result<bool> certifyContractivePower(ConstMatrixView matrix, Limits limits) {
  const Extent n = matrix.rows();
  if (n != matrix.columns()) {
    return Result<bool>::failure(ErrorCode::DimensionMismatch,
                                 "state matrix must be square");
  }
  if (!std::numeric_limits<Scalar>::is_iec559 ||
      std::fegetround() != FE_TONEAREST) {
    return Result<bool>::failure(
        ErrorCode::NoConvergence,
        "verified arithmetic requires IEEE round-to-nearest");
  }
  if (n == 0U)
    return Result<bool>::success(true);
  if (n > std::numeric_limits<std::size_t>::max() / n) {
    return Result<bool>::failure(ErrorCode::SizeOverflow,
                                 "state certificate extent overflow");
  }
  const std::size_t square = static_cast<std::size_t>(n) * n;
  constexpr std::size_t scalarsPerEntry = 4U;
  constexpr std::size_t containerBytes = 2U * sizeof(std::vector<Enclosure>);
  if (square > limits.elements / scalarsPerEntry ||
      square > std::numeric_limits<std::size_t>::max() /
                   (scalarsPerEntry * sizeof(Scalar)) ||
      square * scalarsPerEntry * sizeof(Scalar) >
          limits.bytes - std::min(limits.bytes, containerBytes)) {
    return Result<bool>::failure(ErrorCode::ResourceLimit,
                                 "state certificate workspace exceeds limits");
  }
  try {
    std::vector<Enclosure> power(square);
    std::vector<Enclosure> next(square);
    for (Extent row = 0U; row < n; ++row) {
      for (Extent column = 0U; column < n; ++column) {
        const Scalar value = matrix.at(row, column);
        if (!std::isfinite(value)) {
          return Result<bool>::failure(ErrorCode::NonFiniteInput,
                                       "state matrix must be finite");
        }
        power[static_cast<std::size_t>(row) * n + column] = {value, value};
      }
    }
    for (std::size_t iteration = 0U; iteration < 128U; ++iteration) {
      Scalar norm = 0.0;
      for (Extent row = 0U; row < n; ++row) {
        Scalar rowNorm = 0.0;
        for (Extent column = 0U; column < n; ++column) {
          Enclosure value{0.0, 0.0};
          for (Extent inner = 0U; inner < n; ++inner) {
            const auto term =
                product(power[static_cast<std::size_t>(row) * n + inner],
                        matrix.at(inner, column));
            value = sum(value, term);
          }
          if (!std::isfinite(value.lower) || !std::isfinite(value.upper)) {
            return Result<bool>::success(false);
          }
          next[static_cast<std::size_t>(row) * n + column] = value;
          rowNorm = addUp(
              rowNorm, std::max(std::abs(value.lower), std::abs(value.upper)));
        }
        norm = std::max(norm, rowNorm);
      }
      if (norm < 1.0)
        return Result<bool>::success(true);
      power.swap(next);
    }
  } catch (const std::bad_alloc&) {
    return Result<bool>::failure(ErrorCode::ResourceLimit,
                                 "state certificate allocation was denied");
  }
  return Result<bool>::success(false);
}

Result<Scalar> verifiedInverseInfinityNorm(ConstMatrixView matrix,
                                           ConstMatrixView candidateInverse,
                                           Limits limits, Scalar inputRadius) {
  const Extent n = matrix.rows();
  if (n != matrix.columns() || candidateInverse.rows() != n ||
      candidateInverse.columns() != n) {
    return Result<Scalar>::failure(
        ErrorCode::DimensionMismatch,
        "inverse certificate requires equal square matrices");
  }
  if (n != 0U && n > std::numeric_limits<std::size_t>::max() / n) {
    return Result<Scalar>::failure(ErrorCode::SizeOverflow,
                                   "inverse certificate extent overflow");
  }
  if (!std::numeric_limits<Scalar>::is_iec559 ||
      std::fegetround() != FE_TONEAREST) {
    return Result<Scalar>::failure(
        ErrorCode::NoConvergence,
        "verified arithmetic requires IEEE round-to-nearest");
  }
  if (!std::isfinite(inputRadius) || inputRadius < 0.0) {
    return Result<Scalar>::failure(
        ErrorCode::InvalidDomain,
        "inverse input radius must be finite and nonnegative");
  }
  const std::size_t square = static_cast<std::size_t>(n) * n;
  if (square > limits.elements ||
      square >
          std::numeric_limits<std::size_t>::max() / (3U * sizeof(Scalar)) ||
      square * 3U * sizeof(Scalar) > limits.bytes) {
    return Result<Scalar>::failure(
        ErrorCode::ResourceLimit,
        "inverse certificate exceeds its resource limits");
  }

  Scalar inverseNorm = 0.0;
  Scalar residualNorm = 0.0;
  for (Extent row = 0U; row < n; ++row) {
    Scalar inverseRow = 0.0;
    Scalar residualRow = 0.0;
    for (Extent column = 0U; column < n; ++column) {
      Scalar productLower = 0.0;
      Scalar productUpper = 0.0;
      for (Extent inner = 0U; inner < n; ++inner) {
        const Scalar a = matrix.at(row, inner);
        const Scalar x = candidateInverse.at(inner, column);
        if (!std::isfinite(a) || !std::isfinite(x)) {
          return Result<Scalar>::failure(
              ErrorCode::NonFiniteInput,
              "inverse certificate inputs must be finite");
        }
        const Enclosure term = multiply(coefficient(a, inputRadius), x);
        productLower = addDown(productLower, term.lower);
        productUpper = addUp(productUpper, term.upper);
      }
      const Scalar identity = row == column ? 1.0 : 0.0;
      const Scalar residualLower = subtractDown(identity, productUpper);
      const Scalar residualUpper = subtractUp(identity, productLower);
      if (!std::isfinite(residualLower) || !std::isfinite(residualUpper)) {
        return Result<Scalar>::failure(ErrorCode::NonFiniteResult,
                                       "inverse residual is not finite");
      }
      residualRow = addUp(residualRow, std::max(std::abs(residualLower),
                                                std::abs(residualUpper)));
      inverseRow =
          addUp(inverseRow, std::abs(candidateInverse.at(row, column)));
    }
    residualNorm = std::max(residualNorm, residualRow);
    inverseNorm = std::max(inverseNorm, inverseRow);
  }
  if (!(residualNorm < 1.0)) {
    return Result<Scalar>::failure(
        ErrorCode::NoConvergence,
        "candidate inverse defect is not contractive");
  }
  const Scalar denominator = subtractDown(1.0, residualNorm);
  if (!(denominator > 0.0)) {
    return Result<Scalar>::failure(ErrorCode::NoConvergence,
                                   "candidate inverse bound is unresolved");
  }
  const Scalar bound =
      std::nextafter(inverseNorm / denominator, positiveInfinity);
  if (!std::isfinite(bound)) {
    return Result<Scalar>::failure(ErrorCode::NonFiniteResult,
                                   "verified inverse bound is not finite");
  }
  return Result<Scalar>::success(bound);
}

Result<Scalar> verifiedResidualInfinityNorm(ConstMatrixView matrix,
                                            ConstVectorView candidate,
                                            ConstVectorView rightHandSide,
                                            Scalar inputRadius) {
  const Extent n = matrix.rows();
  if (n != matrix.columns() || candidate.size() != n ||
      rightHandSide.size() != n) {
    return Result<Scalar>::failure(ErrorCode::DimensionMismatch,
                                   "residual certificate extents disagree");
  }
  if (!std::numeric_limits<Scalar>::is_iec559 ||
      std::fegetround() != FE_TONEAREST) {
    return Result<Scalar>::failure(
        ErrorCode::NoConvergence,
        "verified arithmetic requires IEEE round-to-nearest");
  }
  if (!std::isfinite(inputRadius) || inputRadius < 0.0) {
    return Result<Scalar>::failure(
        ErrorCode::InvalidDomain,
        "residual input radius must be finite and nonnegative");
  }
  Scalar norm = 0.0;
  for (Extent row = 0U; row < n; ++row) {
    Scalar lower = 0.0;
    Scalar upper = 0.0;
    const Scalar rhs = rightHandSide.at(row);
    if (!std::isfinite(rhs)) {
      return Result<Scalar>::failure(ErrorCode::NonFiniteInput,
                                     "residual right-hand side must be finite");
    }
    for (Extent column = 0U; column < n; ++column) {
      const Scalar a = matrix.at(row, column);
      const Scalar x = candidate.at(column);
      if (!std::isfinite(a) || !std::isfinite(x)) {
        return Result<Scalar>::failure(ErrorCode::NonFiniteInput,
                                       "residual inputs must be finite");
      }
      const Enclosure term = multiply(coefficient(a, inputRadius), x);
      lower = addDown(lower, term.lower);
      upper = addUp(upper, term.upper);
    }
    const Enclosure residual{subtractDown(lower, rhs), subtractUp(upper, rhs)};
    if (!std::isfinite(residual.lower) || !std::isfinite(residual.upper)) {
      return Result<Scalar>::failure(ErrorCode::NonFiniteResult,
                                     "residual enclosure is not finite");
    }
    norm = std::max(norm, magnitude(residual));
  }
  return Result<Scalar>::success(norm);
}

Result<Scalar>
verifiedSimilarityErrorInfinityNorm(ConstMatrixView original,
                                    ConstMatrixView candidateQ,
                                    ConstMatrixView candidateInverseQ,
                                    ConstMatrixView candidateT, Limits limits) {
  const Extent n = original.rows();
  if (n != original.columns() || candidateQ.rows() != n ||
      candidateQ.columns() != n || candidateInverseQ.rows() != n ||
      candidateInverseQ.columns() != n || candidateT.rows() != n ||
      candidateT.columns() != n) {
    return Result<Scalar>::failure(
        ErrorCode::DimensionMismatch,
        "similarity certificate requires equal square matrices");
  }
  for (Extent row = 0U; row < n; ++row) {
    for (Extent column = 0U; column < n; ++column) {
      if (!std::isfinite(original.at(row, column)) ||
          !std::isfinite(candidateQ.at(row, column)) ||
          !std::isfinite(candidateInverseQ.at(row, column)) ||
          !std::isfinite(candidateT.at(row, column))) {
        return Result<Scalar>::failure(
            ErrorCode::NonFiniteInput,
            "similarity certificate matrices must be finite");
      }
    }
  }

  const auto inverseNorm =
      verifiedInverseInfinityNorm(candidateQ, candidateInverseQ, limits);
  if (!inverseNorm) {
    return Result<Scalar>::failure(inverseNorm.status().code(),
                                   "similarity basis inverse was not verified");
  }

  const auto exactZero =
      exactSimilarityResidualIsZero(original, candidateQ, candidateT, limits);
  if (!exactZero) {
    return Result<Scalar>::failure(exactZero.status().code(),
                                   "exact similarity check was not completed");
  }
  if (exactZero.value())
    return Result<Scalar>::success(0.0);

  Scalar residualNorm = 0.0;
  for (Extent row = 0U; row < n; ++row) {
    Scalar rowNorm = 0.0;
    for (Extent column = 0U; column < n; ++column) {
      Enclosure left{0.0, 0.0};
      Enclosure right{0.0, 0.0};
      for (Extent inner = 0U; inner < n; ++inner) {
        left = sum(left,
                   multiply({original.at(row, inner), original.at(row, inner)},
                            candidateQ.at(inner, column)));
        right =
            sum(right,
                multiply({candidateQ.at(row, inner), candidateQ.at(row, inner)},
                         candidateT.at(inner, column)));
      }
      const Enclosure residual{subtractDown(left.lower, right.upper),
                               subtractUp(left.upper, right.lower)};
      if (!std::isfinite(residual.lower) || !std::isfinite(residual.upper)) {
        return Result<Scalar>::failure(
            ErrorCode::NonFiniteResult,
            "similarity residual enclosure is not finite");
      }
      rowNorm = addUp(rowNorm, magnitude(residual));
    }
    residualNorm = std::max(residualNorm, rowNorm);
  }

  const Scalar error =
      std::nextafter(inverseNorm.value() * residualNorm, positiveInfinity);
  if (!std::isfinite(error)) {
    return Result<Scalar>::failure(ErrorCode::NonFiniteResult,
                                   "similarity error bound is not finite");
  }
  return Result<Scalar>::success(error);
}

} // namespace vss::math::signal::detail
