#include "StateCertificate.hpp"

#include "ExactInteger.hpp"
#include "ExactRational.hpp"
#include "vss/math/Core.hpp"
#include "vss/math/Limits.hpp"
#include "vss/math/MatrixView.hpp"
#include "vss/math/Result.hpp"
#include "vss/math/VectorView.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <new>
#include <numeric>
#include <optional>
#include <span>
#include <utility>
#include <vector>
#include <vss/math/Error.hpp>

namespace vss::math::signal::detail {
namespace {

constexpr Scalar negativeInfinity = -std::numeric_limits<Scalar>::infinity();
constexpr Scalar positiveInfinity = std::numeric_limits<Scalar>::infinity();

Scalar addUp(Scalar left, Scalar right) noexcept {
  if (left == 0.0) {
    return right;
  }
  if (right == 0.0) {
    return left;
  }
  return std::nextafter(left + right, positiveInfinity);
}

Scalar addDown(Scalar left, Scalar right) noexcept {
  if (left == 0.0) {
    return right;
  }
  if (right == 0.0) {
    return left;
  }
  return std::nextafter(left + right, negativeInfinity);
}

Scalar subtractUp(Scalar left, Scalar right) noexcept {
  if (right == 0.0) {
    return left;
  }
  if (left == right) {
    return 0.0;
  }
  return std::nextafter(left - right, positiveInfinity);
}

Scalar subtractDown(Scalar left, Scalar right) noexcept {
  if (right == 0.0) {
    return left;
  }
  if (left == right) {
    return 0.0;
  }
  return std::nextafter(left - right, negativeInfinity);
}

bool cut(ConstMatrixView matrix, Extent boundary) {
  for (Extent row = boundary; row < matrix.rows(); ++row) {
    for (Extent column = 0U; column < boundary; ++column) {
      if (matrix.at(row, column) != 0.0) {
        return false;
      }
    }
  }
  return true;
}

struct Enclosure final {
  Scalar lower;
  Scalar upper;
};

Enclosure product(Enclosure left, Scalar right) noexcept {
  if (right == 0.0) {
    return {.lower = 0.0, .upper = 0.0};
  }
  const Scalar a = left.lower * right;
  const Scalar b = left.upper * right;
  return {.lower = std::nextafter(std::min(a, b), negativeInfinity),
          .upper = std::nextafter(std::max(a, b), positiveInfinity)};
}

Enclosure sum(Enclosure left, Enclosure right) noexcept {
  return {.lower = addDown(left.lower, right.lower),
          .upper = addUp(left.upper, right.upper)};
}

Enclosure multiply(Enclosure left, Scalar right) noexcept {
  if (right == 0.0) {
    return {.lower = 0.0, .upper = 0.0};
  }
  const Scalar a = left.lower * right;
  const Scalar b = left.upper * right;
  return {.lower = std::nextafter(std::min(a, b), negativeInfinity),
          .upper = std::nextafter(std::max(a, b), positiveInfinity)};
}

Enclosure coefficient(Scalar value, Scalar radius) noexcept {
  if (radius == 0.0) {
    return {.lower = value, .upper = value};
  }
  return {.lower = subtractDown(value, radius), .upper = addUp(value, radius)};
}

Scalar magnitude(Enclosure value) noexcept {
  return std::max(std::abs(value.lower), std::abs(value.upper));
}

std::optional<bool> classifyOne(ConstMatrixView matrix,
                                Extent offset) noexcept {
  return std::abs(matrix.at(offset, offset)) < 1.0;
}

Result<std::optional<bool>> classifyTwo(ConstMatrixView matrix, Extent offset,
                                        Limits limits) {
  try {
    CertificateBudget budget(limits.bytes, limits.elements, 1U);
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
    return Result<std::optional<bool>>::success(first.compare(zero) > 0 &&
                                                second.compare(zero) > 0 &&
                                                third.compare(zero) > 0);
  } catch (const BudgetExceeded&) {
    return Result<std::optional<bool>>::failure(
        ErrorCode::ResourceLimit, "exact Schur block budget exhausted");
  } catch (const std::bad_alloc&) {
    return Result<std::optional<bool>>::failure(
        ErrorCode::ResourceLimit, "exact Schur block allocation denied");
  } catch (const std::exception&) {
    return Result<std::optional<bool>>::failure(
        ErrorCode::NoConvergence, "exact Schur block classification failed");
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
        if (!left.isZero()) {
          return Result<bool>::success(false);
        }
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

bool finiteWideMatrix(std::span<const Wide> matrix, Extent dimension) noexcept {
  const std::size_t square = static_cast<std::size_t>(dimension) * dimension;
  if (matrix.size() != square) {
    return false;
  }
  for (std::size_t i = 0U; i < square; ++i) {
    if (!std::isfinite(matrix[i])) {
      return false;
    }
  }
  return true;
}

bool applyHouseholder(std::span<Wide> matrix, Extent dimension, Extent first,
                      std::span<const Wide> reflector, bool left,
                      std::span<Wide> work) noexcept {
  const Extent length = reflector.size();
  if (left) {
    for (Extent column = 0U; column < dimension; ++column) {
      Wide dot = 0.0L;
      for (Extent i = 0U; i < length; ++i) {
        dot += reflector[i] * matrix[((first + i) * dimension) + column];
      }
      work[column] = 2.0L * dot;
    }
    for (Extent i = 0U; i < length; ++i) {
      for (Extent column = 0U; column < dimension; ++column) {
        matrix[((first + i) * dimension) + column] -=
            reflector[i] * work[column];
      }
    }
  } else {
    for (Extent row = 0U; row < dimension; ++row) {
      Wide dot = 0.0L;
      for (Extent i = 0U; i < length; ++i) {
        dot += matrix[(row * dimension) + first + i] * reflector[i];
      }
      work[row] = 2.0L * dot;
    }
    for (Extent row = 0U; row < dimension; ++row) {
      for (Extent i = 0U; i < length; ++i) {
        matrix[(row * dimension) + first + i] -= work[row] * reflector[i];
      }
    }
  }
  return finiteWideMatrix(matrix, dimension);
}

} // namespace

Result<SchurCandidate> makeSchurCandidate(ConstMatrixView matrix, Limits limits,
                                          Extent sweepCap) {
#ifdef __FAST_MATH__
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
    return Result<SchurCandidate>::success(SchurCandidate{
        .q = Matrix{}, .t = Matrix{}, .scaleExponent = 0, .sweeps = 0U});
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
  volatile Wide const minimumNormal = std::numeric_limits<Wide>::min();
  volatile Wide const minimumHalf = minimumNormal * 0.5L;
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
  const std::size_t workspaceSlots = (18U * square) + workVectorSlots;
  if (square >
      (std::numeric_limits<std::size_t>::max() - workspaceSlots) / 2U) {
    return Result<SchurCandidate>::failure(ErrorCode::SizeOverflow,
                                           "Schur output extent overflow");
  }
  const std::size_t allSlots = workspaceSlots + (2U * square);
  if (allSlots > limits.elements ||
      workspaceSlots > std::numeric_limits<std::size_t>::max() / sizeof(Wide) ||
      2U * square > std::numeric_limits<std::size_t>::max() / sizeof(Scalar)) {
    return Result<SchurCandidate>::failure(ErrorCode::ResourceLimit,
                                           "Schur workspace exceeds limits");
  }
  const std::size_t metadataBytes = sizeof(std::vector<Wide>) +
                                    (2U * sizeof(Matrix)) +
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
    std::vector<Wide> arena(workspaceSlots, 0.0L);
    const std::size_t allocatedSlots = arena.capacity();
    if (allocatedSlots > limits.elements - (2U * square)) {
      return Result<SchurCandidate>::failure(
          ErrorCode::ResourceLimit, "Schur workspace exceeds element limit");
    }
    if (allocatedSlots >
        std::numeric_limits<std::size_t>::max() / sizeof(Wide)) {
      return Result<SchurCandidate>::failure(
          ErrorCode::SizeOverflow, "Schur allocation extent overflow");
    }
    const std::size_t allocatedBytes = allocatedSlots * sizeof(Wide);
    if (allocatedBytes > limits.bytes - metadataBytes ||
        outputBytes > limits.bytes - metadataBytes - allocatedBytes) {
      return Result<SchurCandidate>::failure(
          ErrorCode::ResourceLimit, "Schur allocation exceeds byte limit");
    }
    const std::span<Wide> workspace(arena);
    const std::span<Wide> h = workspace.first(square);
    const std::span<Wide> q = workspace.subspan(square, square);
    const std::span<Wide> reflector = workspace.subspan(2U * square, n);
    // Householder reduction can use n-1 reflector entries; the Francis
    // bulge chase uses at most three. Keep its full n-entry slice disjoint
    // from the n-entry applyHouseholder work vector.
    const std::span<Wide> work = workspace.subspan((2U * square) + n, n);
    for (Extent i = 0U; i < n; ++i) {
      q[(i * n) + i] = 1.0L;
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
        h[(row * n) + column] = scaled;
      }
    }

    for (Extent column = 0U; column + 2U < n; ++column) {
      const Extent first = column + 1U;
      const Extent length = n - first;
      Wide vectorScale = 0.0L;
      for (Extent i = 0U; i < length; ++i) {
        reflector[i] = h[((first + i) * n) + column];
        vectorScale = std::max(vectorScale, std::abs(reflector[i]));
      }
      if (vectorScale == 0.0L) {
        continue;
      }
      Wide norm = 0.0L;
      for (Extent i = 0U; i < length; ++i) {
        reflector[i] /= vectorScale;
        norm = std::hypot(norm, reflector[i]);
      }
      const Wide alpha = -std::copysign(norm, reflector[0]);
      reflector[0] -= alpha;
      Wide vectorNorm = 0.0L;
      for (Extent i = 0U; i < length; ++i) {
        vectorNorm = std::hypot(vectorNorm, reflector[i]);
      }
      if (!(vectorNorm > 0.0L) || !std::isfinite(vectorNorm)) {
        return Result<SchurCandidate>::failure(ErrorCode::NoConvergence,
                                               "Hessenberg reflector failed");
      }
      for (Extent i = 0U; i < length; ++i) {
        reflector[i] /= vectorNorm;
      }
      const std::span<const Wide> v = reflector.first(length);
      if (!applyHouseholder(h, n, first, v, true, work) ||
          !applyHouseholder(h, n, first, v, false, work) ||
          !applyHouseholder(q, n, first, v, false, work)) {
        return Result<SchurCandidate>::failure(
            ErrorCode::NoConvergence, "Hessenberg reduction overflowed");
      }
      for (Extent row = first + 1U; row < n; ++row) {
        h[(row * n) + column] = 0.0L;
      }
    }

    Extent sweeps = 0U;
    Extent stagnation = 0U;
    for (;;) {
      bool deflated = false;
      const Wide epsilon = std::numeric_limits<Wide>::epsilon();
      const Wide safeMinimum = std::numeric_limits<Wide>::min();
      for (Extent row = 1U; row < n; ++row) {
        const Wide threshold = (32.0L * epsilon *
                                (std::abs(h[((row - 1U) * n) + row - 1U]) +
                                 std::abs(h[(row * n) + row]))) +
                               safeMinimum;
        if (std::abs(h[(row * n) + row - 1U]) <= threshold &&
            h[(row * n) + row - 1U] != 0.0L) {
          h[(row * n) + row - 1U] = 0.0L;
          deflated = true;
        }
      }
      if (deflated) {
        stagnation = 0U;
      }

      Extent lower = 0U;
      Extent upper = 0U;
      bool found = false;
      Extent row = n - 1U;
      while (row > 0U) {
        if (h[(row * n) + row - 1U] == 0.0L) {
          --row;
          continue;
        }
        const Extent end = row;
        Extent begin = row - 1U;
        while (begin > 0U && h[(begin * n) + begin - 1U] != 0.0L) {
          --begin;
        }
        if (end - begin >= 2U) {
          lower = begin;
          upper = end;
          found = true;
          break;
        }
        row = begin;
      }
      if (!found) {
        break;
      }
      if (sweeps >= cap) {
        return Result<SchurCandidate>::failure(
            ErrorCode::NoConvergence,
            "Francis iteration reached its sweep cap");
      }

      Wide localScale = 0.0L;
      for (Extent r = upper - 2U; r <= upper; ++r) {
        for (Extent c = upper - 2U; c <= upper; ++c) {
          localScale = std::max(localScale, std::abs(h[(r * n) + c]));
        }
      }
      if (!(localScale > 0.0L) || !std::isfinite(localScale)) {
        return Result<SchurCandidate>::failure(
            ErrorCode::NoConvergence, "Francis shift scale is invalid");
      }
      Wide a = (h[((upper - 1U) * n) + upper - 1U] + h[(upper * n) + upper]) /
               localScale;
      Wide b = (h[((upper - 1U) * n) + upper - 1U] * h[(upper * n) + upper] -
                h[((upper - 1U) * n) + upper] * h[(upper * n) + upper - 1U]) /
               (localScale * localScale);
      if (stagnation >= 10U) {
        const Wide previous =
            upper >= 2U ? std::abs(h[((upper - 1U) * n) + upper - 2U]) : 0.0L;
        const Wide mu = h[(upper * n) + upper] +
                        ((stagnation % 20U == 0U ? -0.75L : 0.75L) *
                         (std::abs(h[(upper * n) + upper - 1U]) + previous));
        const Wide scaledMu = mu / localScale;
        a = 2.0L * scaledMu;
        b = scaledMu * scaledMu;
      }
      const Wide h00 = h[(lower * n) + lower] / localScale;
      const Wide h01 = h[(lower * n) + lower + 1U] / localScale;
      const Wide h10 = h[((lower + 1U) * n) + lower] / localScale;
      const Wide h11 = h[((lower + 1U) * n) + lower + 1U] / localScale;
      reflector[0] = (h00 * h00) + (h01 * h10) - (a * h00) + b;
      reflector[1] = h10 * (h00 + h11 - a);
      reflector[2] = h10 * (h[((lower + 2U) * n) + lower + 1U] / localScale);

      for (Extent k = lower; k < upper; ++k) {
        const Extent first = k;
        const Extent length = std::min<Extent>(3U, upper - k + 1U);
        if (k != lower) {
          for (Extent i = 0U; i < length; ++i) {
            reflector[i] = h[((k + i) * n) + k - 1U];
          }
        }
        Wide norm = 0.0L;
        for (Extent i = 0U; i < length; ++i) {
          norm = std::hypot(norm, reflector[i]);
        }
        if (norm == 0.0L) {
          continue;
        }
        const Wide alpha = -std::copysign(norm, reflector[0]);
        reflector[0] -= alpha;
        Wide vectorNorm = 0.0L;
        for (Extent i = 0U; i < length; ++i) {
          vectorNorm = std::hypot(vectorNorm, reflector[i]);
        }
        if (!(vectorNorm > 0.0L) || !std::isfinite(vectorNorm)) {
          return Result<SchurCandidate>::failure(ErrorCode::NoConvergence,
                                                 "Francis reflector failed");
        }
        for (Extent i = 0U; i < length; ++i) {
          reflector[i] /= vectorNorm;
        }
        const std::span<const Wide> v = reflector.first(length);
        if (!applyHouseholder(h, n, first, v, true, work) ||
            !applyHouseholder(h, n, first, v, false, work) ||
            !applyHouseholder(q, n, first, v, false, work)) {
          return Result<SchurCandidate>::failure(
              ErrorCode::NoConvergence, "Francis bulge chase overflowed");
        }
        if (k != lower) {
          for (Extent i = k + 1U; i <= upper; ++i) {
            h[(i * n) + k - 1U] = 0.0L;
          }
        }
      }
      ++sweeps;
      if (deflated) {
        stagnation = 0U;
      } else {
        ++stagnation;
      }
      if (!finiteWideMatrix(h, n) || !finiteWideMatrix(q, n)) {
        return Result<SchurCandidate>::failure(
            ErrorCode::NoConvergence, "Francis candidate became nonfinite");
      }
    }

    Matrix candidateQ(n, n);
    Matrix candidateT(n, n);
    for (Extent row = 0U; row < n; ++row) {
      for (Extent column = 0U; column < n; ++column) {
        const Wide qValue = q[(row * n) + column];
        const Wide tValue = h[(row * n) + column];
        const auto qPoint = static_cast<Scalar>(qValue);
        const auto tPoint = static_cast<Scalar>(tValue);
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
    return Result<SchurCandidate>::success(
        SchurCandidate{.q = std::move(candidateQ),
                       .t = std::move(candidateT),
                       .scaleExponent = scaleExponent,
                       .sweeps = sweeps});
  } catch (const std::bad_alloc&) {
    return Result<SchurCandidate>::failure(ErrorCode::ResourceLimit,
                                           "Schur workspace allocation denied");
  }
}

namespace {

using ProofWide = long double;
struct ProofInterval final {
  ProofWide lo;
  ProofWide hi;
};
struct ProofComplexInterval final {
  ProofInterval re;
  ProofInterval im;
};
using ProofComplex = std::complex<ProofWide>;

ProofWide proofDown(ProofWide value) noexcept {
  return std::nextafter(value, negativeInfinity);
}
ProofWide proofUp(ProofWide value) noexcept {
  return std::nextafter(value, positiveInfinity);
}
ProofInterval proofPoint(ProofWide value) noexcept {
  return {.lo = value, .hi = value};
}
ProofInterval proofAdd(ProofInterval a, ProofInterval b) noexcept {
  if (a.lo == 0.0L && a.hi == 0.0L) {
    return b;
  }
  if (b.lo == 0.0L && b.hi == 0.0L) {
    return a;
  }
  return {.lo = proofDown(a.lo + b.lo), .hi = proofUp(a.hi + b.hi)};
}
ProofInterval proofNegate(ProofInterval a) noexcept {
  return {.lo = -a.hi, .hi = -a.lo};
}
ProofInterval proofSubtract(ProofInterval a, ProofInterval b) noexcept {
  if (a.lo == a.hi && b.lo == b.hi && a.lo == b.lo) {
    return {.lo = 0.0L, .hi = 0.0L};
  }
  return proofAdd(a, proofNegate(b));
}
std::optional<ProofInterval> proofMultiply(ProofInterval a,
                                           ProofInterval b) noexcept {
  const std::array<ProofWide, 4U> p{a.lo * b.lo, a.lo * b.hi, a.hi * b.lo,
                                    a.hi * b.hi};
  for (const ProofWide value : p) {
    if (!std::isfinite(value)) {
      return std::nullopt;
    }
  }
  const auto [low, high] = std::ranges::minmax_element(p);
  return ProofInterval{.lo = proofDown(*low), .hi = proofUp(*high)};
}
std::optional<ProofInterval> proofDivide(ProofInterval a,
                                         ProofInterval b) noexcept {
  if (b.hi >= 0.0L && b.lo <= 0.0L) {
    return std::nullopt;
  }
  const ProofInterval reciprocal{.lo = proofDown(1.0L / b.hi),
                                 .hi = proofUp(1.0L / b.lo)};
  return proofMultiply(a, reciprocal);
}
ProofWide proofAbsUpper(ProofInterval a) noexcept {
  return std::max(std::abs(a.lo), std::abs(a.hi));
}
ProofComplexInterval proofAdd(ProofComplexInterval a,
                              ProofComplexInterval b) noexcept {
  return {.re = proofAdd(a.re, b.re), .im = proofAdd(a.im, b.im)};
}
ProofComplexInterval proofSubtract(ProofComplexInterval a,
                                   ProofComplexInterval b) noexcept {
  return {.re = proofSubtract(a.re, b.re), .im = proofSubtract(a.im, b.im)};
}
std::optional<ProofComplexInterval>
proofMultiply(ProofComplexInterval a, ProofComplexInterval b) noexcept {
  const auto rr = proofMultiply(a.re, b.re);
  const auto ii = proofMultiply(a.im, b.im);
  const auto ri = proofMultiply(a.re, b.im);
  const auto ir = proofMultiply(a.im, b.re);
  if (!rr || !ii || !ri || !ir) {
    return std::nullopt;
  }
  return ProofComplexInterval{.re = proofSubtract(*rr, *ii),
                              .im = proofAdd(*ri, *ir)};
}
ProofWide proofComplexNorm(ProofComplexInterval a) noexcept {
  return proofUp(proofAbsUpper(a.re) + proofAbsUpper(a.im));
}

ExactRational exactPowerOfTwo(CertificateBudget& budget, int exponent) {
  ExactInteger numerator(budget, 1);
  ExactInteger denominator(budget, 1);
  if (exponent >= 0) {
    numerator.shiftLeft(static_cast<std::size_t>(exponent));
  } else {
    denominator.shiftLeft(static_cast<std::size_t>(-exponent));
  }
  return ExactRational(budget, std::move(numerator), std::move(denominator));
}

int signOf(const ExactRational& value, const ExactRational& zero) {
  return value.compare(zero);
}

int realRootMinusRadiusSign(CertificateBudget& budget,
                            const ExactRational& trace,
                            const ExactRational& discriminant,
                            const ExactRational& radius, bool larger,
                            const ExactRational& zero) {
  ExactRational y(radius);
  y.multiply(ExactRational(budget, 2));
  y.subtract(trace);
  const int ySign = signOf(ExactRational(y), zero);
  const int dSign = signOf(ExactRational(discriminant), zero);
  if (larger) {
    if (ySign < 0) {
      return 1;
    }
    if (ySign == 0) {
      return dSign;
    }
    ExactRational dMinusY2(discriminant);
    ExactRational y2(y);
    y2.multiply(y);
    dMinusY2.subtract(y2);
    return signOf(dMinusY2, zero);
  }
  if (ySign > 0) {
    return -1;
  }
  if (ySign == 0) {
    return -dSign;
  }
  ExactRational y2(y);
  y2.multiply(y);
  y2.subtract(discriminant);
  return signOf(y2, zero);
}

struct RootCounts final {
  Extent inside{};
  Extent outside{};
  Extent boundary{};
};

void classifyRealRoot(RootCounts& counts, int aboveNegativeRadius,
                      int belowPositiveRadius) noexcept {
  if (aboveNegativeRadius == 0 || belowPositiveRadius == 0) {
    ++counts.boundary;
  } else if (aboveNegativeRadius > 0 && belowPositiveRadius < 0) {
    ++counts.inside;
  } else {
    ++counts.outside;
  }
}

Result<RootCounts> classifySchurBlocks(ConstMatrixView t, int scaleExponent,
                                       Limits limits) {
  try {
    CertificateBudget budget(limits.bytes, limits.elements, 1U);
    const ExactRational zero(budget, 0);
    const ExactRational radius = exactPowerOfTwo(budget, -scaleExponent);
    const ExactRational radiusSquared = [&] {
      ExactRational value(radius);
      value.multiply(radius);
      return value;
    }();
    RootCounts counts;
    const Extent n = t.rows();
    for (Extent row = 0U; row < n; ++row) {
      for (Extent column = 0U; column + 1U < row; ++column) {
        if (t.at(row, column) != 0.0) {
          return Result<RootCounts>::failure(
              ErrorCode::NoConvergence,
              "stored Schur candidate is not quasi-triangular");
        }
      }
    }
    for (Extent i = 0U; i < n;) {
      if (i + 1U == n || t.at(i + 1U, i) == 0.0) {
        ExactRational root = ExactRational::fromBinary64(budget, t.at(i, i));
        if (root.compare(zero) < 0) {
          root.negate();
        }
        const int cmp = root.compare(radius);
        if (cmp < 0) {
          ++counts.inside;
        } else if (cmp > 0) {
          ++counts.outside;
        } else {
          ++counts.boundary;
        }
        ++i;
        continue;
      }
      const auto a = ExactRational::fromBinary64(budget, t.at(i, i));
      const auto b = ExactRational::fromBinary64(budget, t.at(i, i + 1U));
      const auto c = ExactRational::fromBinary64(budget, t.at(i + 1U, i));
      const auto d = ExactRational::fromBinary64(budget, t.at(i + 1U, i + 1U));
      ExactRational trace(a);
      trace.add(d);
      ExactRational determinant(a);
      determinant.multiply(d);
      ExactRational cross(b);
      cross.multiply(c);
      determinant.subtract(cross);
      ExactRational discriminant(trace);
      discriminant.multiply(trace);
      ExactRational fourDelta(determinant);
      fourDelta.multiply(ExactRational(budget, 4));
      discriminant.subtract(fourDelta);
      if (discriminant.compare(zero) < 0) {
        const int cmp = determinant.compare(radiusSquared);
        if (cmp < 0) {
          counts.inside += 2U;
        } else if (cmp > 0) {
          counts.outside += 2U;
        } else {
          counts.boundary += 2U;
        }
      } else {
        ExactRational negativeRadius(radius);
        negativeRadius.negate();
        for (const bool larger : {false, true}) {
          const int aboveNegative = realRootMinusRadiusSign(
              budget, trace, discriminant, negativeRadius, larger, zero);
          const int belowPositive = realRootMinusRadiusSign(
              budget, trace, discriminant, radius, larger, zero);
          classifyRealRoot(counts, aboveNegative, belowPositive);
        }
      }
      i += 2U;
    }
    return Result<RootCounts>::success(counts);
  } catch (const BudgetExceeded&) {
    return Result<RootCounts>::failure(ErrorCode::ResourceLimit,
                                       "Schur block count exceeded its budget");
  } catch (const std::bad_alloc&) {
    return Result<RootCounts>::failure(ErrorCode::ResourceLimit,
                                       "Schur block count allocation denied");
  }
}

std::optional<ProofInterval> proofSquare(ProofInterval value) noexcept {
  const ProofWide a = value.lo * value.lo;
  const ProofWide b = value.hi * value.hi;
  if (!std::isfinite(a) || !std::isfinite(b)) {
    return std::nullopt;
  }
  const ProofWide low =
      value.lo <= 0.0L && value.hi >= 0.0L ? 0.0L : std::min(a, b);
  return ProofInterval{.lo = low == 0.0L ? 0.0L : proofDown(low),
                       .hi = proofUp(std::max(a, b))};
}

std::optional<ProofComplexInterval>
rationalChartPoint(ProofWide t, int chartSign, ProofWide radius) {
  const auto square = proofSquare(proofPoint(t));
  if (!square) {
    return std::nullopt;
  }
  const ProofInterval denominator = proofAdd(proofPoint(1.0L), *square);
  const auto x =
      proofDivide(proofSubtract(proofPoint(1.0L), *square), denominator);
  const auto twiceT = proofMultiply(proofPoint(2.0L), proofPoint(t));
  const auto y = twiceT ? proofDivide(*twiceT, denominator) : std::nullopt;
  if (!x || !y) {
    return std::nullopt;
  }
  ProofInterval re = *x;
  ProofInterval im = *y;
  if (chartSign < 0) {
    re = proofNegate(re);
    im = proofNegate(im);
  }
  const auto scaledRe = proofMultiply(re, proofPoint(radius));
  const auto scaledIm = proofMultiply(im, proofPoint(radius));
  if (!scaledRe || !scaledIm) {
    return std::nullopt;
  }
  return ProofComplexInterval{.re = *scaledRe, .im = *scaledIm};
}

std::optional<ProofWide>
verifiedComplexInverseNorm(std::span<const ProofComplexInterval> matrix,
                           std::span<const ProofComplex> inverse,
                           Extent dimension) {
  ProofWide inverseNorm = 0.0L;
  ProofWide defectNorm = 0.0L;
  for (Extent row = 0U; row < dimension; ++row) {
    ProofWide inverseRow = 0.0L;
    ProofWide defectRow = 0.0L;
    for (Extent column = 0U; column < dimension; ++column) {
      const auto x =
          inverse[(static_cast<std::size_t>(row) * dimension) + column];
      if (!std::isfinite(x.real()) || !std::isfinite(x.imag())) {
        return std::nullopt;
      }
      inverseRow = proofUp(proofUp(inverseRow + std::abs(x.real())) +
                           std::abs(x.imag()));
      ProofComplexInterval productValue{.re = proofPoint(0.0L),
                                        .im = proofPoint(0.0L)};
      for (Extent inner = 0U; inner < dimension; ++inner) {
        const auto term = proofMultiply(
            matrix[(static_cast<std::size_t>(row) * dimension) + inner],
            {.re = proofPoint(
                 inverse[(static_cast<std::size_t>(inner) * dimension) + column]
                     .real()),
             .im = proofPoint(
                 inverse[(static_cast<std::size_t>(inner) * dimension) + column]
                     .imag())});
        if (!term) {
          return std::nullopt;
        }
        productValue = proofAdd(productValue, *term);
      }
      const ProofComplexInterval identity{
          .re = proofPoint(row == column ? 1.0L : 0.0L),
          .im = proofPoint(0.0L)};
      const ProofWide defect =
          proofComplexNorm(proofSubtract(identity, productValue));
      if (!std::isfinite(defect)) {
        return std::nullopt;
      }
      defectRow = proofUp(defectRow + defect);
    }
    inverseNorm = std::max(inverseNorm, inverseRow);
    defectNorm = std::max(defectNorm, defectRow);
  }
  if (!(defectNorm < 1.0L)) {
    return std::nullopt;
  }
  const ProofWide denominator = proofDown(1.0L - defectNorm);
  if (!(denominator > 0.0L)) {
    return std::nullopt;
  }
  const ProofWide bound = proofUp(inverseNorm / denominator);
  return std::isfinite(bound) ? std::optional<ProofWide>(bound) : std::nullopt;
}

std::optional<std::vector<ProofComplex>>
invertComplexPoint(std::span<const ProofComplex> matrix, Extent dimension) {
  std::vector<ProofComplex> work(matrix.begin(), matrix.end());
  std::vector<ProofComplex> inverse(static_cast<std::size_t>(dimension) *
                                    dimension);
  for (Extent i = 0U; i < dimension; ++i) {
    inverse[(static_cast<std::size_t>(i) * dimension) + i] = 1.0L;
  }
  for (Extent column = 0U; column < dimension; ++column) {
    Extent pivot = column;
    ProofWide magnitude =
        std::abs(work[(static_cast<std::size_t>(column) * dimension) + column]);
    for (Extent row = column + 1U; row < dimension; ++row) {
      const ProofWide candidate =
          std::abs(work[(static_cast<std::size_t>(row) * dimension) + column]);
      if (candidate > magnitude) {
        pivot = row;
        magnitude = candidate;
      }
    }
    if (!(magnitude > 0.0L) || !std::isfinite(magnitude)) {
      return std::nullopt;
    }
    if (pivot != column) {
      for (Extent j = 0U; j < dimension; ++j) {
        std::swap(work[(static_cast<std::size_t>(pivot) * dimension) + j],
                  work[(static_cast<std::size_t>(column) * dimension) + j]);
        std::swap(inverse[(static_cast<std::size_t>(pivot) * dimension) + j],
                  inverse[(static_cast<std::size_t>(column) * dimension) + j]);
      }
    }
    const ProofComplex diagonal =
        work[(static_cast<std::size_t>(column) * dimension) + column];
    for (Extent j = 0U; j < dimension; ++j) {
      work[(static_cast<std::size_t>(column) * dimension) + j] /= diagonal;
      inverse[(static_cast<std::size_t>(column) * dimension) + j] /= diagonal;
    }
    for (Extent row = 0U; row < dimension; ++row) {
      if (row == column) {
        continue;
      }
      const ProofComplex factor =
          work[(static_cast<std::size_t>(row) * dimension) + column];
      for (Extent j = 0U; j < dimension; ++j) {
        work[(static_cast<std::size_t>(row) * dimension) + j] -=
            factor * work[(static_cast<std::size_t>(column) * dimension) + j];
        inverse[(static_cast<std::size_t>(row) * dimension) + j] -=
            factor *
            inverse[(static_cast<std::size_t>(column) * dimension) + j];
      }
    }
  }
  for (const auto value : inverse) {
    if (!std::isfinite(value.real()) || !std::isfinite(value.imag())) {
      return std::nullopt;
    }
  }
  return inverse;
}

Result<Extent> proveCircleSeparation(ConstMatrixView t, ProofWide radius,
                                     ProofWide similarityError, Limits limits,
                                     Extent bisectionCap) {
  struct Node final {
    ProofWide a;
    ProofWide b;
    int sign;
  };
  const Extent cap = std::min<Extent>(8192U, bisectionCap);
  constexpr std::size_t maxStack = 8194U;
  const auto dimension = static_cast<std::size_t>(t.rows());
  if (dimension != 0U &&
      dimension > std::numeric_limits<std::size_t>::max() / dimension) {
    return Result<Extent>::failure(ErrorCode::SizeOverflow,
                                   "circle extent overflow");
  }
  const std::size_t square = dimension * dimension;
  constexpr std::size_t complexArrays = 3U;
  constexpr std::size_t vectorMetadata =
      sizeof(std::vector<Node>) + sizeof(std::vector<ProofComplexInterval>) +
      (complexArrays * sizeof(std::vector<ProofComplex>));
  if (maxStack > std::numeric_limits<std::size_t>::max() / sizeof(Node) ||
      square > std::numeric_limits<std::size_t>::max() /
                   (sizeof(ProofComplexInterval) +
                    complexArrays * sizeof(ProofComplex)) ||
      square > std::numeric_limits<std::size_t>::max() / (complexArrays + 1U)) {
    return Result<Extent>::failure(ErrorCode::ResourceLimit,
                                   "circle proof workspace exceeds limits");
  }
  const std::size_t stackBytes = maxStack * sizeof(Node);
  const std::size_t matrixBytes =
      square *
      (sizeof(ProofComplexInterval) + complexArrays * sizeof(ProofComplex));
  const std::size_t matrixElements = square * (complexArrays + 1U);
  if (stackBytes > limits.bytes || vectorMetadata > limits.bytes - stackBytes ||
      matrixBytes > limits.bytes - stackBytes - vectorMetadata ||
      maxStack > limits.elements ||
      matrixElements > limits.elements - maxStack) {
    return Result<Extent>::failure(ErrorCode::ResourceLimit,
                                   "circle proof workspace exceeds limits");
  }
  try {
    std::vector<Node> stack;
    stack.reserve(maxStack);
    stack.push_back({-1.0L, 1.0L, -1});
    stack.push_back({-1.0L, 1.0L, 1});
    std::vector<ProofComplexInterval> enclosure(square);
    std::vector<ProofComplex> pointMatrix(square);
    Extent bisections = 0U;
    while (!stack.empty()) {
      const Node node = stack.back();
      stack.pop_back();
      const ProofWide midpoint = std::midpoint(node.a, node.b);
      bool accepted = false;
      if (midpoint > node.a && midpoint < node.b) {
        const auto z = rationalChartPoint(midpoint, node.sign, radius);
        if (z) {
          const ProofComplexInterval zValue = *z;
          bool finiteMatrix = true;
          for (Extent row = 0U; row < t.rows(); ++row) {
            for (Extent column = 0U; column < t.columns(); ++column) {
              ProofComplexInterval const entry{
                  .re = row == column
                            ? proofSubtract(zValue.re,
                                            proofPoint(t.at(row, column)))
                            : proofNegate(proofPoint(t.at(row, column))),
                  .im = row == column ? zValue.im : proofPoint(0.0L)};
              if (!std::isfinite(entry.re.lo) || !std::isfinite(entry.re.hi) ||
                  !std::isfinite(entry.im.lo) || !std::isfinite(entry.im.hi)) {
                finiteMatrix = false;
                break;
              }
              const std::size_t index =
                  (static_cast<std::size_t>(row) * t.rows()) + column;
              enclosure[index] = entry;
              const ProofWide zr = std::midpoint(entry.re.lo, entry.re.hi);
              const ProofWide zi = std::midpoint(entry.im.lo, entry.im.hi);
              pointMatrix[index] = {zr, zi};
            }
            if (!finiteMatrix) {
              break;
            }
          }
          if (finiteMatrix) {
            const auto inverse = invertComplexPoint(pointMatrix, t.rows());
            if (inverse) {
              const auto m =
                  verifiedComplexInverseNorm(enclosure, *inverse, t.rows());
              if (m) {
                const ProofWide width = proofUp(node.b - node.a);
                const ProofWide arcRadius = proofUp(2.0L * width * radius);
                const ProofWide v = proofUp(*m * arcRadius);
                if (std::isfinite(v) && v < 1.0L) {
                  const ProofWide denominator = proofDown(1.0L - v);
                  const ProofWide arcInverse = proofUp(*m / denominator);
                  accepted = std::isfinite(arcInverse) &&
                             proofUp(arcInverse * similarityError) < 1.0L;
                }
              }
            }
          }
        }
      }
      if (accepted) {
        continue;
      }
      if (bisections >= cap) {
        return Result<Extent>::failure(ErrorCode::NoConvergence,
                                       "unit-circle subdivision cap reached");
      }
      if (midpoint <= node.a || midpoint >= node.b) {
        return Result<Extent>::failure(ErrorCode::NoConvergence,
                                       "unit-circle midpoint cannot be split");
      }
      if (stack.size() + 2U > maxStack) {
        return Result<Extent>::failure(
            ErrorCode::ResourceLimit,
            "unit-circle DFS stack exceeded its reservation");
      }
      ++bisections;
      stack.push_back({midpoint, node.b, node.sign});
      stack.push_back({node.a, midpoint, node.sign});
    }
    return Result<Extent>::success(bisections);
  } catch (const std::bad_alloc&) {
    return Result<Extent>::failure(ErrorCode::ResourceLimit,
                                   "unit-circle proof allocation denied");
  }
}

} // namespace

Result<StateProof> verifySchurCandidate(ConstMatrixView original,
                                        const SchurCandidate& candidate,
                                        ConstMatrixView candidateInverseQ,
                                        Limits limits, Extent bisectionCap) {
  const Extent n = original.rows();
  if (n != original.columns() || candidate.q.rows() != n ||
      candidate.q.columns() != n || candidate.t.rows() != n ||
      candidate.t.columns() != n || candidateInverseQ.rows() != n ||
      candidateInverseQ.columns() != n) {
    return Result<StateProof>::failure(
        ErrorCode::DimensionMismatch,
        "Schur verification requires equal square matrices");
  }
  if (n == 0U) {
    return Result<StateProof>::success(StateProof{.inside = 0U,
                                                  .outside = 0U,
                                                  .boundary = 0U,
                                                  .similarityError = 0.0,
                                                  .bisections = 0U});
  }
  if (n > std::numeric_limits<std::size_t>::max() / n) {
    return Result<StateProof>::failure(ErrorCode::SizeOverflow,
                                       "Schur verification extent overflow");
  }
  const std::size_t square = static_cast<std::size_t>(n) * n;
  constexpr std::size_t retainedMatrices = 4U;
  constexpr std::size_t matrixMetadata =
      (2U * sizeof(Matrix)) + sizeof(SchurCandidate);
  if (square > std::numeric_limits<std::size_t>::max() / retainedMatrices ||
      retainedMatrices * square >
          (std::numeric_limits<std::size_t>::max() - matrixMetadata) /
              sizeof(Scalar)) {
    return Result<StateProof>::failure(ErrorCode::SizeOverflow,
                                       "Schur verification workspace overflow");
  }
  const std::size_t retainedElements = retainedMatrices * square;
  const std::size_t retainedBytes =
      (retainedElements * sizeof(Scalar)) + matrixMetadata;
  if (retainedElements > limits.elements || retainedBytes > limits.bytes) {
    return Result<StateProof>::failure(
        ErrorCode::ResourceLimit,
        "Schur candidate and original-matrix workspace exceed limits");
  }
  const Limits proofLimits{.elements = limits.elements - retainedElements,
                           .bytes = limits.bytes - retainedBytes,
                           .evaluations = limits.evaluations};
  try {
    Matrix scaled(n, n);
    Wide inputRadius = 0.0L;
    for (Extent row = 0U; row < n; ++row) {
      for (Extent column = 0U; column < n; ++column) {
        const Scalar value = original.at(row, column);
        if (!std::isfinite(value)) {
          return Result<StateProof>::failure(ErrorCode::NonFiniteInput,
                                             "Schur input must be finite");
        }
        const Wide scaledValue =
            std::ldexp(static_cast<Wide>(value), -candidate.scaleExponent);
        const auto stored = static_cast<Scalar>(scaledValue);
        if (!std::isfinite(stored) || (value != 0.0 && stored == 0.0)) {
          return Result<StateProof>::failure(
              ErrorCode::NoConvergence,
              "scaled original matrix cannot be represented for verification");
        }
        scaled.at(row, column) = stored;
        const Wide scaleDifference =
            std::abs(scaledValue - static_cast<Wide>(stored));
        const Wide scaleDifferenceUpper =
            scaleDifference == 0.0L
                ? 0.0L
                : std::nextafter(scaleDifference, positiveInfinity);
        inputRadius = std::max(inputRadius, scaleDifferenceUpper);
      }
    }
    auto scalarInputRadius = static_cast<Scalar>(inputRadius);
    if (static_cast<Wide>(scalarInputRadius) < inputRadius) {
      scalarInputRadius = std::nextafter(scalarInputRadius, positiveInfinity);
    }
    if (!std::isfinite(scalarInputRadius)) {
      return Result<StateProof>::failure(
          ErrorCode::NoConvergence,
          "scaled-input uncertainty cannot be represented");
    }
    const auto error = verifiedSimilarityErrorInfinityNorm(
        scaled.view(), candidate.q.view(), candidateInverseQ,
        candidate.t.view(), proofLimits, scalarInputRadius);
    if (!error) {
      return Result<StateProof>::failure(
          error.status().code(), "Schur similarity verification failed");
    }
    const auto roots = classifySchurBlocks(
        candidate.t.view(), candidate.scaleExponent, proofLimits);
    if (!roots) {
      return Result<StateProof>::failure(
          roots.status().code(),
          std::string("Schur block classification failed: ") +
              std::string(roots.status().message()));
    }
    Extent bisections = 0U;
    if (error.value() != 0.0) {
      if (roots.value().boundary != 0U) {
        return Result<StateProof>::failure(
            ErrorCode::NoConvergence,
            "perturbed Schur candidate has a boundary root");
      }
      const Wide radius = std::ldexp(1.0L, -candidate.scaleExponent);
      if (!(radius > 0.0L) || !std::isfinite(radius)) {
        return Result<StateProof>::failure(
            ErrorCode::NoConvergence, "stability radius is not representable");
      }
      const auto separation = proveCircleSeparation(
          candidate.t.view(), radius, static_cast<Wide>(error.value()),
          proofLimits, bisectionCap);
      if (!separation) {
        return Result<StateProof>::failure(separation.status().code(),
                                           "unit-circle separation failed");
      }
      bisections = separation.value();
    }
    return Result<StateProof>::success(
        StateProof{.inside = roots.value().inside,
                   .outside = roots.value().outside,
                   .boundary = roots.value().boundary,
                   .similarityError = error.value(),
                   .bisections = bisections});
  } catch (const std::bad_alloc&) {
    return Result<StateProof>::failure(ErrorCode::ResourceLimit,
                                       "Schur verification allocation denied");
  }
}

Result<std::optional<bool>>
classifyBlockUpperTriangularStability(ConstMatrixView matrix, Limits limits) {
  if (matrix.rows() != matrix.columns()) {
    return Result<std::optional<bool>>::success(std::nullopt);
  }
  const Extent n = matrix.rows();
  for (Extent row = 0U; row < n; ++row) {
    for (Extent column = 0U; column < n; ++column) {
      if (!std::isfinite(matrix.at(row, column))) {
        return Result<std::optional<bool>>::success(std::nullopt);
      }
    }
  }
  Extent begin = 0U;
  while (begin < n) {
    const Extent oneEnd = begin + 1U;
    const bool oneCut = cut(matrix, oneEnd);
    if (oneCut) {
      const auto stable = classifyOne(matrix, begin);
      if (!stable || !*stable) {
        return Result<std::optional<bool>>::success(stable);
      }
      begin = oneEnd;
      continue;
    }
    if (n - begin < 2U || !cut(matrix, begin + 2U)) {
      return Result<std::optional<bool>>::success(std::nullopt);
    }
    auto stableResult = classifyTwo(matrix, begin, limits);
    if (!stableResult) {
      return stableResult;
    }
    const auto stable = stableResult.value();
    if (!stable || !*stable) {
      return Result<std::optional<bool>>::success(stable);
    }
    begin += 2U;
  }
  return Result<std::optional<bool>>::success(true);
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
  if (n == 0U) {
    return Result<bool>::success(true);
  }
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
        power[(static_cast<std::size_t>(row) * n) + column] = {.lower = value,
                                                               .upper = value};
      }
    }
    for (std::size_t iteration = 0U; iteration < 128U; ++iteration) {
      Scalar norm = 0.0;
      for (Extent row = 0U; row < n; ++row) {
        Scalar rowNorm = 0.0;
        for (Extent column = 0U; column < n; ++column) {
          Enclosure value{.lower = 0.0, .upper = 0.0};
          for (Extent inner = 0U; inner < n; ++inner) {
            const auto term =
                product(power[(static_cast<std::size_t>(row) * n) + inner],
                        matrix.at(inner, column));
            value = sum(value, term);
          }
          if (!std::isfinite(value.lower) || !std::isfinite(value.upper)) {
            return Result<bool>::success(false);
          }
          next[(static_cast<std::size_t>(row) * n) + column] = value;
          rowNorm = addUp(
              rowNorm, std::max(std::abs(value.lower), std::abs(value.upper)));
        }
        norm = std::max(norm, rowNorm);
      }
      if (norm < 1.0) {
        return Result<bool>::success(true);
      }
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
  (void)limits; // The streamed inverse-defect proof allocates no workspace.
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
    const Enclosure residual{.lower = subtractDown(lower, rhs),
                             .upper = subtractUp(upper, rhs)};
    if (!std::isfinite(residual.lower) || !std::isfinite(residual.upper)) {
      return Result<Scalar>::failure(ErrorCode::NonFiniteResult,
                                     "residual enclosure is not finite");
    }
    norm = std::max(norm, magnitude(residual));
  }
  return Result<Scalar>::success(norm);
}

Result<Scalar> verifiedSimilarityErrorInfinityNorm(
    ConstMatrixView original, ConstMatrixView candidateQ,
    ConstMatrixView candidateInverseQ, ConstMatrixView candidateT,
    Limits limits, Scalar originalEntryRadius) {
  const Extent n = original.rows();
  if (n != original.columns() || candidateQ.rows() != n ||
      candidateQ.columns() != n || candidateInverseQ.rows() != n ||
      candidateInverseQ.columns() != n || candidateT.rows() != n ||
      candidateT.columns() != n) {
    return Result<Scalar>::failure(
        ErrorCode::DimensionMismatch,
        "similarity certificate requires equal square matrices");
  }
  if (!std::isfinite(originalEntryRadius) || originalEntryRadius < 0.0) {
    return Result<Scalar>::failure(
        ErrorCode::InvalidDomain,
        "original matrix radius must be finite and nonnegative");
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

  if (originalEntryRadius == 0.0) {
    const auto exactZero =
        exactSimilarityResidualIsZero(original, candidateQ, candidateT, limits);
    if (!exactZero) {
      return Result<Scalar>::failure(
          exactZero.status().code(),
          "exact similarity check was not completed");
    }
    if (exactZero.value()) {
      return Result<Scalar>::success(0.0);
    }
  }

  Scalar residualNorm = 0.0;
  for (Extent row = 0U; row < n; ++row) {
    Scalar rowNorm = 0.0;
    for (Extent column = 0U; column < n; ++column) {
      Enclosure left{.lower = 0.0, .upper = 0.0};
      Enclosure right{.lower = 0.0, .upper = 0.0};
      for (Extent inner = 0U; inner < n; ++inner) {
        const Scalar entry = original.at(row, inner);
        const Enclosure originalEnclosure{
            .lower = subtractDown(entry, originalEntryRadius),
            .upper = addUp(entry, originalEntryRadius)};
        left = sum(left,
                   multiply(originalEnclosure, candidateQ.at(inner, column)));
        right = sum(right, multiply({.lower = candidateQ.at(row, inner),
                                     .upper = candidateQ.at(row, inner)},
                                    candidateT.at(inner, column)));
      }
      const Enclosure residual{.lower = subtractDown(left.lower, right.upper),
                               .upper = subtractUp(left.upper, right.lower)};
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

namespace {
using PhaseWide = long double;
struct PhaseInterval final {
  PhaseWide lower;
  PhaseWide upper;
};

ExactInteger fixedArctangent(CertificateBudget& budget, std::uint32_t divisor,
                             std::size_t precision, std::size_t& terms) {
  ExactInteger term(budget, 1);
  term.shiftLeft(precision);
  (void)term.divideSmall(divisor);
  ExactInteger sum(budget, 0);
  for (std::size_t k = 0U; k < 6000U; ++k) {
    if (term.isZero()) {
      terms = k;
      return sum;
    }
    if ((k & 1U) == 0U) {
      sum.add(term);
    } else {
      sum.subtract(term);
    }
    term.multiplySmall(static_cast<std::uint32_t>((2U * k) + 1U));
    (void)term.divideSmall(divisor * divisor);
    (void)term.divideSmall(static_cast<std::uint32_t>((2U * k) + 3U));
  }
  throw RefinementLimit{};
}

ExactInteger exactBinary64Product(CertificateBudget& budget, Scalar left,
                                  Scalar right, std::size_t fractionalBits) {
  const auto parts = [](Scalar value) {
    const auto bits = std::bit_cast<std::uint64_t>(value);
    const std::uint64_t exponent = (bits >> 52U) & 0x7ffU;
    std::uint64_t significand = bits & ((std::uint64_t{1U} << 52U) - 1U);
    const int scale =
        exponent == 0U ? -1074 : static_cast<int>(exponent) - 1075;
    if (exponent != 0U) {
      significand |= std::uint64_t{1U} << 52U;
    }
    return std::pair{significand, scale};
  };
  const auto [a, ae] = parts(left);
  const auto [b, be] = parts(right);
  const int shift = ae + be + static_cast<int>(fractionalBits);
  if (shift < 0) {
    throw RefinementLimit{};
  }
  ExactInteger product(budget, static_cast<std::int64_t>(a));
  product.multiply(ExactInteger(budget, static_cast<std::int64_t>(b)));
  product.shiftLeft(static_cast<std::size_t>(shift));
  if (std::signbit(left) != std::signbit(right)) {
    product.negate();
  }
  return product;
}

PhaseInterval phaseAdd(PhaseInterval a, PhaseInterval b) {
  const PhaseWide lo = a.lower + b.lower;
  const PhaseWide hi = a.upper + b.upper;
  if (!std::isfinite(lo) || !std::isfinite(hi)) {
    const auto nan = std::numeric_limits<PhaseWide>::quiet_NaN();
    return {.lower = nan, .upper = nan};
  }
  return {.lower = std::nextafter(lo, -INFINITY),
          .upper = std::nextafter(hi, INFINITY)};
}

PhaseInterval phaseMultiply(PhaseInterval a, PhaseInterval b) {
  const std::array<PhaseWide, 4U> p{a.lower * b.lower, a.lower * b.upper,
                                    a.upper * b.lower, a.upper * b.upper};
  for (const PhaseWide x : p) {
    if (!std::isfinite(x)) {
      const auto nan = std::numeric_limits<PhaseWide>::quiet_NaN();
      return {.lower = nan, .upper = nan};
    }
  }
  const auto [lo, hi] = std::ranges::minmax_element(p);
  return {.lower = std::nextafter(*lo, -INFINITY),
          .upper = std::nextafter(*hi, INFINITY)};
}

PhaseInterval phaseDividePositive(PhaseInterval x, PhaseWide d) {
  if (!(d > 0.0L) || !std::isfinite(d)) {
    const auto nan = std::numeric_limits<PhaseWide>::quiet_NaN();
    return {.lower = nan, .upper = nan};
  }
  const PhaseWide lo = x.lower / d;
  const PhaseWide hi = x.upper / d;
  if (!std::isfinite(lo) || !std::isfinite(hi)) {
    const auto nan = std::numeric_limits<PhaseWide>::quiet_NaN();
    return {.lower = nan, .upper = nan};
  }
  return {.lower = std::nextafter(lo, -INFINITY),
          .upper = std::nextafter(hi, INFINITY)};
}

std::optional<std::pair<PhaseInterval, PhaseInterval>>
phaseTaylor(PhaseInterval x) {
  const PhaseInterval x2 = phaseMultiply(x, x);
  const PhaseInterval nx2{.lower = -x2.upper, .upper = -x2.lower};
  PhaseInterval st = x;
  PhaseInterval s = x;
  PhaseInterval ct{.lower = 1.0L, .upper = 1.0L};
  PhaseInterval c = ct;
  for (std::size_t k = 1U; k <= 64U; ++k) {
    st = phaseDividePositive(phaseMultiply(st, nx2),
                             static_cast<PhaseWide>((2U * k) * (2U * k + 1U)));
    ct = phaseDividePositive(phaseMultiply(ct, nx2),
                             static_cast<PhaseWide>((2U * k - 1U) * (2U * k)));
    s = phaseAdd(s, st);
    c = phaseAdd(c, ct);
  }
  const auto sn = phaseDividePositive(phaseMultiply(st, nx2), 130.0L * 131.0L);
  const auto cn = phaseDividePositive(phaseMultiply(ct, nx2), 129.0L * 130.0L);
  if (!std::isfinite(sn.lower) || !std::isfinite(sn.upper) ||
      !std::isfinite(cn.lower) || !std::isfinite(cn.upper)) {
    return std::nullopt;
  }
  const PhaseWide se = 2.0L * std::max(std::abs(sn.lower), std::abs(sn.upper));
  const PhaseWide ce = 2.0L * std::max(std::abs(cn.lower), std::abs(cn.upper));
  s = {.lower = std::nextafter(s.lower - se, -INFINITY),
       .upper = std::nextafter(s.upper + se, INFINITY)};
  c = {.lower = std::nextafter(c.lower - ce, -INFINITY),
       .upper = std::nextafter(c.upper + ce, INFINITY)};
  return std::pair{c, s};
}
} // namespace

Result<PhaseTrigEnclosure> certifiedPhaseTrig(Scalar omega, Scalar delay,
                                              Limits limits) {
  if (!std::isfinite(omega) || !std::isfinite(delay) || delay < 0.0) {
    return Result<PhaseTrigEnclosure>::failure(
        ErrorCode::InvalidDomain,
        "phase inputs must be finite and delay nonnegative");
  }
  if (omega == 0.0 || delay == 0.0) {
    return Result<PhaseTrigEnclosure>::success({.cosine = 1.0L,
                                                .cosineRadius = 0.0L,
                                                .sine = 0.0L,
                                                .sineRadius = 0.0L});
  }
  if (!std::numeric_limits<PhaseWide>::is_iec559 ||
      std::numeric_limits<PhaseWide>::radix != 2 ||
      std::numeric_limits<PhaseWide>::digits <
          std::numeric_limits<Scalar>::digits ||
      std::numeric_limits<PhaseWide>::max_exponent <
          std::numeric_limits<Scalar>::max_exponent ||
      std::fegetround() != FE_TONEAREST) {
    return Result<PhaseTrigEnclosure>::failure(
        ErrorCode::NoConvergence,
        "certified phase requires binary round-to-nearest");
  }
  constexpr std::size_t precision = 2432U;
  try {
    CertificateBudget budget(limits.bytes, limits.elements, 1U);
    std::size_t n5 = 0U;
    std::size_t n239 = 0U;
    ExactInteger pi(budget, 16);
    pi.multiply(fixedArctangent(budget, 5U, precision, n5));
    ExactInteger correction(budget, 4);
    correction.multiply(fixedArctangent(budget, 239U, precision, n239));
    pi.subtract(correction);
    const std::size_t errorUnits =
        (16U * (3U * n5 + 1U)) + (4U * (3U * n239 + 1U));
    ExactInteger piLo(pi);
    ExactInteger piHi(pi);
    piLo.subtract(ExactInteger(budget, static_cast<std::int64_t>(errorUnits)));
    piHi.add(ExactInteger(budget, static_cast<std::int64_t>(errorUnits)));
    if (piLo.sign() <= 0 || piHi.compare(piLo) <= 0) {
      return Result<PhaseTrigEnclosure>::failure(
          ErrorCode::IllConditioned, "Machin-pi enclosure is invalid");
    }
    ExactInteger phase = exactBinary64Product(budget, omega, delay, precision);
    const bool negative = phase.sign() < 0;
    if (negative) {
      phase.negate();
    }
    ExactInteger twoLo(piLo);
    ExactInteger twoHi(piHi);
    twoLo.multiplySmall(2U);
    twoHi.multiplySmall(2U);
    ExactInteger numLo(phase);
    ExactInteger numHi(phase);
    numLo.add(piLo);
    numHi.add(piHi);
    const ExactInteger qLo = numLo.quotient(twoHi);
    const ExactInteger qHi = numHi.quotient(twoLo);
    ExactInteger qWidth(qHi);
    qWidth.subtract(qLo);
    if (qWidth.compare(ExactInteger(budget, 1)) > 0) {
      return Result<PhaseTrigEnclosure>::failure(
          ErrorCode::IllConditioned, "phase quotient is not uniquely bounded");
    }
    PhaseWide cLo = 1.0L;
    PhaseWide cHi = -1.0L;
    PhaseWide sLo = 1.0L;
    PhaseWide sHi = -1.0L;
    const auto evaluate = [&](const ExactInteger& q) {
      ExactInteger qLoMultiple(twoLo);
      ExactInteger qHiMultiple(twoHi);
      qLoMultiple.multiply(q);
      qHiMultiple.multiply(q);
      ExactInteger rLo(phase);
      ExactInteger rHi(phase);
      rLo.subtract(qHiMultiple);
      rHi.subtract(qLoMultiple);
      const auto lo = rLo.scaledToWideInterval(precision);
      const auto hi = rHi.scaledToWideInterval(precision);
      PhaseInterval reduced{.lower = lo.first, .upper = hi.second};
      if (negative) {
        reduced = {.lower = -reduced.upper, .upper = -reduced.lower};
      }
      const auto trig = phaseTaylor(reduced);
      if (!trig) {
        return false;
      }
      cLo = std::min(cLo, trig->first.lower);
      cHi = std::max(cHi, trig->first.upper);
      sLo = std::min(sLo, trig->second.lower);
      sHi = std::max(sHi, trig->second.upper);
      return true;
    };
    if (!evaluate(qLo) ||
        (qWidth.compare(ExactInteger(budget, 0)) != 0 && !evaluate(qHi))) {
      return Result<PhaseTrigEnclosure>::failure(
          ErrorCode::IllConditioned, "phase Taylor enclosure failed");
    }
    const PhaseWide c = std::midpoint(cLo, cHi);
    const PhaseWide s = std::midpoint(sLo, sHi);
    const PhaseWide cr = std::nextafter(std::max(c - cLo, cHi - c), INFINITY);
    const PhaseWide sr = std::nextafter(std::max(s - sLo, sHi - s), INFINITY);
    if (!std::isfinite(c) || !std::isfinite(s) || !std::isfinite(cr) ||
        !std::isfinite(sr)) {
      return Result<PhaseTrigEnclosure>::failure(
          ErrorCode::IllConditioned, "phase enclosure is not representable");
    }
    return Result<PhaseTrigEnclosure>::success(
        {.cosine = c, .cosineRadius = cr, .sine = s, .sineRadius = sr});
  } catch (const BudgetExceeded&) {
    return Result<PhaseTrigEnclosure>::failure(
        ErrorCode::ResourceLimit, "phase exact-integer budget exhausted");
  } catch (const std::bad_alloc&) {
    return Result<PhaseTrigEnclosure>::failure(ErrorCode::ResourceLimit,
                                               "phase allocation denied");
  } catch (const std::exception&) {
    return Result<PhaseTrigEnclosure>::failure(
        ErrorCode::IllConditioned, "phase reduction could not be bounded");
  }
}

} // namespace vss::math::signal::detail
