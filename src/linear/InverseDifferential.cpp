#include "DenseWorkspace.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <utility>
#include <vector>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/MatrixView.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/covariance/Covariance.hpp>
#include <vss/math/linear/Decomposition.hpp>
#include <vss/math/linear/InverseDifferential.hpp>

namespace vss::math::linear {
namespace {
using Wide = long double;
using Output = FixedRankInverseDifferential;

Result<Output> fail(ErrorCode code, const char* message) {
  return Result<Output>::failure(code, message);
}

bool finite(ConstMatrixView a) {
  for (Index i = 0; i < a.rows(); ++i) {
    for (Index j = 0; j < a.columns(); ++j) {
      if (!std::isfinite(a.at(i, j))) {
        return false;
      }
    }
  }
  return true;
}

bool product(Index a, Index b, Index& out) {
  if ((b != 0U) && a > std::numeric_limits<Index>::max() / b) {
    return false;
  }
  out = a * b;
  return true;
}

bool sum(Index a, Index b, Index& out) {
  if (a > std::numeric_limits<Index>::max() - b) {
    return false;
  }
  out = a + b;
  return true;
}

bool fitsScalar(Wide x) {
  return detail::representable(x) && (x == 0 || static_cast<Scalar>(x) != 0);
}

// Conservative peak reservation includes covariance eigensolver and SVD work.
bool fits(Index m, Index n, Index q, Limits limits) {
  Index mn{};
  Index nn{};
  Index qq{};
  Index nq{};
  Index mm{};
  Index total = 0;
  Index bytes{};
  if (!product(m, n, mn) || !product(n, n, nn) || !product(q, q, qq) ||
      !product(n, q, nq) || !product(m, m, mm)) {
    return false;
  }
  for (const auto& item : {std::pair{mn, Index{8}}, std::pair{nn, Index{8}},
                           std::pair{qq, Index{12}}, std::pair{nq, Index{4}},
                           std::pair{mm, Index{4}}, std::pair{q, Index{8}}}) {
    Index part = 0;
    if (!product(item.first, item.second, part) || !sum(total, part, total)) {
      return false;
    }
  }
  Index outputs{};
  return sum(n, nq, outputs) && sum(outputs, nn, outputs) &&
         outputs <= limits.elements && product(total, sizeof(Wide), bytes) &&
         bytes <= limits.bytes &&
         bytes <=
             static_cast<Index>(std::numeric_limits<std::ptrdiff_t>::max());
}

// Outward rounding for positive enclosure quantities in wide arithmetic.
Wide up(Wide x) {
  return std::nextafter(x, std::numeric_limits<Wide>::infinity());
}
Wide down(Wide x) {
  return std::nextafter(x, -std::numeric_limits<Wide>::infinity());
}
} // namespace

Result<Output> fixedRankInverseDifferential(const FixedRankInverseRequest& in,
                                            Limits limits) {
  if (!detail::validNumericalPolicy(in.solve) ||
      !std::isfinite(in.absolute_cutoff) || in.absolute_cutoff < 0 ||
      !std::isfinite(in.response_perturbation_radius) ||
      in.response_perturbation_radius < 0) {
    return fail(ErrorCode::InvalidTolerance,
                "Invalid inverse differential tolerance");
  }
  const Index m = in.response.rows();
  const Index n = in.response.columns();
  Index mn{};
  Index q{};
  if ((m == 0U) || (n == 0U)) {
    return fail(ErrorCode::InvalidDomain, "Response must be nonempty");
  }
  if (!product(m, n, mn) || !sum(mn, m, q)) {
    return fail(ErrorCode::SizeOverflow, "Joint extent overflow");
  }
  if (in.observed.size() != m || in.joint_covariance.rows() != q ||
      in.joint_covariance.columns() != q) {
    return fail(ErrorCode::DimensionMismatch,
                "Inconsistent inverse differential dimensions");
  }
  if (!fits(m, n, q, limits)) {
    return fail(ErrorCode::ResourceLimit,
                "Inverse differential workspace limit");
  }
  if (!finite(in.response) || !finite(in.joint_covariance)) {
    return fail(ErrorCode::NonFiniteInput,
                "Nonfinite inverse differential input");
  }
  for (Index i = 0; i < m; ++i) {
    if (!std::isfinite(in.observed.at(i))) {
      return fail(ErrorCode::NonFiniteInput, "Nonfinite observation");
    }
  }

  covariance::CovarianceValidationOptions validation{};
  validation.eigen.rankTolerance = {.absolute = in.solve.rank_abs,
                                    .relative = in.solve.rank_rel};
  validation.eigen.maximumSweeps =
      std::max(Index{1}, in.solve.iteration.max_iterations);
  // Validate covariance even when the selected subspace is empty.
  auto checked = covariance::propagateCovariance(
      Matrix(1, q, 0).view(), in.joint_covariance, validation);
  if (!checked) {
    return Result<Output>::failure(checked.status().code(),
                                   std::string(checked.status().message()));
  }

  Scalar maximum = 0;
  for (Index i = 0; i < m; ++i) {
    for (Index j = 0; j < n; ++j) {
      maximum = std::max(maximum, std::abs(in.response.at(i, j)));
    }
  }
  int exponent = 0;
  if (maximum != 0) {
    std::frexp(maximum, &exponent);
  }
  Matrix scaled(m, n, 0);
  for (Index i = 0; i < m; ++i) {
    for (Index j = 0; j < n; ++j) {
      const Wide v =
          std::scalbn(static_cast<Wide>(in.response.at(i, j)), -exponent);
      if (!fitsScalar(v)) {
        return fail(ErrorCode::IllConditioned,
                    "Response scaling is not representable");
      }
      scaled.at(i, j) = static_cast<Scalar>(v);
    }
  }
  const Wide cutoff =
      std::scalbn(static_cast<Wide>(in.absolute_cutoff), -exponent);
  const Wide radius = std::scalbn(
      static_cast<Wide>(in.response_perturbation_radius), -exponent);
  if (!std::isfinite(cutoff) || !std::isfinite(radius)) {
    return fail(ErrorCode::IllConditioned,
                "Cutoff scaling is not representable");
  }
  auto policy = in.solve;
  // Rank classification belongs to the certified absolute cutoff below.
  policy.rank_abs = std::numeric_limits<Scalar>::max();
  policy.rank_rel = 0;
  const Limits workspaceLimits{.elements = limits.bytes / sizeof(Scalar),
                               .bytes = limits.bytes,
                               .evaluations = 0};
  auto decomposition = factorSVD(scaled.view(), policy, workspaceLimits);
  if (!decomposition) {
    return Result<Output>::failure(
        decomposition.status().code(),
        std::string(decomposition.status().message()));
  }
  const auto& svd = decomposition.value();
  const Index k = std::min(m, n);
  // Bound the Gram defects and reconstruction residual of the returned
  // factors before using Weyl bounds to certify the cutoff.
  Wide etaU = 0;
  Wide etaV = 0;
  Wide residual = 0;
  const Wide eps = std::numeric_limits<Wide>::epsilon();
  for (Index i = 0; i < k; ++i) {
    Wide ru = 0;
    Wide rv = 0;
    for (Index j = 0; j < k; ++j) {
      Wide u = 0;
      Wide v = 0;
      Wide au = 0;
      Wide av = 0;
      for (Index a = 0; a < m; ++a) {
        const Wide t = static_cast<Wide>(svd.left.at(a, i)) * svd.left.at(a, j);
        u += t;
        au += std::abs(t);
      }
      for (Index a = 0; a < n; ++a) {
        const Wide t = static_cast<Wide>(svd.right_transpose.at(i, a)) *
                       svd.right_transpose.at(j, a);
        v += t;
        av += std::abs(t);
      }
      const Wide identity = i == j ? 1 : 0;
      ru = up(ru +
              up(std::abs(u - identity) + up((m + 2) * eps * (au + identity))));
      rv = up(rv +
              up(std::abs(v - identity) + up((n + 2) * eps * (av + identity))));
    }
    etaU = std::max(etaU, ru);
    etaV = std::max(etaV, rv);
  }
  for (Index a = 0; a < m; ++a) {
    for (Index b = 0; b < n; ++b) {
      Wide value = 0;
      Wide absolute = 0;
      for (Index i = 0; i < k; ++i) {
        const Wide term = static_cast<Wide>(svd.left.at(a, i)) *
                          svd.singular.at(i) * svd.right_transpose.at(i, b);
        value += term;
        absolute += std::abs(term);
      }
      const Wide error =
          up(std::abs(value - scaled.at(a, b)) +
             up((k + 4) * eps * (absolute + std::abs(scaled.at(a, b)))));
      residual = up(std::hypot(residual, error));
    }
  }
  if (etaU >= 1 || etaV >= 1) {
    return fail(ErrorCode::IllConditioned, "SVD orthogonality unresolved");
  }
  const Wide lowerFactor =
      down(std::sqrt(down(down(1 - etaU) * down(1 - etaV))));
  const Wide upperFactor = up(std::sqrt(up(up(1 + etaU) * up(1 + etaV))));
  Index rank = 0;
  Wide gap = std::numeric_limits<Wide>::infinity();
  for (Index i = 0; i < k; ++i) {
    const Wide s = svd.singular.at(i);
    const Wide lo = std::max(Wide{0}, down(down(s * lowerFactor) - residual));
    const Wide hi = up(up(s * upperFactor) + residual);
    if (s > cutoff) {
      ++rank;
      gap = std::min(gap, down(down(lo - cutoff) - radius));
    } else {
      gap = std::min(gap, down(down(cutoff - hi) - radius));
    }
  }
  if (!(gap > 0)) {
    return fail(ErrorCode::InvalidDomain, "Cutoff selection is not certified");
  }
  const Wide originalGap = std::scalbn(gap, exponent);
  if (!fitsScalar(originalGap)) {
    return fail(ErrorCode::IllConditioned,
                "Certified gap is not representable");
  }
  auto gapScalar = static_cast<Scalar>(originalGap);
  if (static_cast<Wide>(gapScalar) > originalGap) {
    gapScalar = std::nextafter(gapScalar, Scalar{0});
  }
  if (!(gapScalar > 0)) {
    return fail(ErrorCode::IllConditioned, "Certified gap underflow");
  }

  Output out{Vector(n, 0), Matrix(n, q, 0), Matrix(n, n, 0), rank, gapScalar};
  if (rank == 0U) {
    return Result<Output>::success(std::move(out));
  }
  // Complete the thin right basis for structural null directions of wide A.
  Matrix basis(n, n, 0);
  std::vector<Wide> av(m * n, 0);
  std::vector<Wide> lambda(n, 0);
  std::vector<Wide> y(n, 0);
  for (Index i = 0; i < k; ++i) {
    const Wide s = svd.singular.at(i);
    lambda[i] = s * s;
    for (Index j = 0; j < n; ++j) {
      basis.at(j, i) = svd.right_transpose.at(i, j);
    }
  }
  Index used = k;
  for (Index coordinate = 0; coordinate < n && used < n; ++coordinate) {
    std::vector<Wide> v(n, 0);
    v[coordinate] = 1;
    for (int pass = 0; pass < 2; ++pass) {
      for (Index i = 0; i < used; ++i) {
        Wide dot = 0;
        for (Index j = 0; j < n; ++j) {
          dot += v[j] * basis.at(j, i);
        }
        for (Index j = 0; j < n; ++j) {
          v[j] -= dot * basis.at(j, i);
        }
      }
    }
    Wide norm = 0;
    for (Wide const x : v) {
      norm = std::hypot(norm, x);
    }
    if (norm <
        std::sqrt(static_cast<Wide>(std::numeric_limits<Scalar>::epsilon())) *
            static_cast<Wide>(n)) {
      continue;
    }
    for (Index j = 0; j < n; ++j) {
      basis.at(j, used) = static_cast<Scalar>(v[j] / norm);
    }
    ++used;
  }
  if (used != n) {
    return fail(ErrorCode::IllConditioned, "Right basis completion failed");
  }
  for (Index i = 0; i < n; ++i) {
    for (Index a = 0; a < m; ++a) {
      Wide v = 0;
      for (Index j = 0; j < n; ++j) {
        v += static_cast<Wide>(scaled.at(a, j)) * basis.at(j, i);
      }
      av[(a * n) + i] = v;
      y[i] += v * in.observed.at(a);
    }
  }
  // Check the completed eigenbasis of A^T A in scaled coordinates. The
  // residual allowance includes the verified SVD reconstruction error.
  Wide normA = 0;
  for (Index a = 0; a < m; ++a) {
    for (Index j = 0; j < n; ++j) {
      normA = std::hypot(normA, static_cast<Wide>(scaled.at(a, j)));
    }
  }
  const Wide roundoff = 128 * std::numeric_limits<Scalar>::epsilon() *
                        (static_cast<Wide>(m) + n + 1);
  const Wide gramLimit = roundoff;
  const Wide eigenLimit =
      up((roundoff * normA * normA) + (8 * residual * normA));
  for (Index i = 0; i < n; ++i) {
    Wide gramRow = 0;
    Wide eigenResidual = 0;
    for (Index j = 0; j < n; ++j) {
      Wide dot = 0;
      Wide absolute = 0;
      for (Index a = 0; a < n; ++a) {
        const Wide term = static_cast<Wide>(basis.at(a, i)) * basis.at(a, j);
        dot += term;
        absolute += std::abs(term);
      }
      gramRow = up(gramRow + up(std::abs(dot - (i == j ? 1 : 0)) +
                                up((n + 2) * eps * (absolute + 1))));
    }
    for (Index j = 0; j < n; ++j) {
      Wide dot = 0;
      Wide absolute = 0;
      for (Index a = 0; a < m; ++a) {
        const Wide term = static_cast<Wide>(scaled.at(a, j)) * av[(a * n) + i];
        dot += term;
        absolute += std::abs(term);
      }
      const Wide target = lambda[i] * basis.at(j, i);
      const Wide component =
          up(std::abs(dot - target) +
             up((m + n + 4) * eps * (absolute + std::abs(target))));
      eigenResidual = up(std::hypot(eigenResidual, component));
    }
    if (gramRow > gramLimit || eigenResidual > eigenLimit) {
      return fail(ErrorCode::IllConditioned,
                  "Completed spectral basis failed verification");
    }
  }
  // Use the SVD actions after verifying the completed basis. This avoids
  // cancellation in A*v for small singular directions.
  std::ranges::fill(y, Wide{0});
  for (Index i = 0; i < n; ++i) {
    for (Index a = 0; a < m; ++a) {
      av[(a * n) + i] =
          i < k ? static_cast<Wide>(svd.singular.at(i)) * svd.left.at(a, i) : 0;
      y[i] += av[(a * n) + i] * in.observed.at(a);
    }
  }
  auto store = [](Wide v, Scalar& dst) {
    if (!fitsScalar(v)) {
      return false;
    }
    dst = static_cast<Scalar>(v);
    return true;
  };
  for (Index j = 0; j < n; ++j) {
    Wide value = 0;
    for (Index i = 0; i < rank; ++i) {
      value += basis.at(j, i) * y[i] / lambda[i];
    }
    if (!store(std::scalbn(value, -exponent), out.value.at(j))) {
      return fail(ErrorCode::IllConditioned,
                  "Inverse value is not representable");
    }
    for (Index a = 0; a < m; ++a) {
      Wide derivative = 0;
      for (Index i = 0; i < rank; ++i) {
        derivative +=
            static_cast<Wide>(basis.at(j, i)) * av[(a * n) + i] / lambda[i];
      }
      if (!store(std::scalbn(derivative, -exponent),
                 out.jacobian.at(j, mn + a))) {
        return fail(ErrorCode::IllConditioned,
                    "Observation derivative is not representable");
      }
    }
  }
  // In the right-singular basis, differentiate g(A^T A) A^T b.
  // Retained pairs use the cancellation-free reciprocal divided difference.
  // Mixed pairs retain the discarded nonzero eigenvalue in the denominator.
  for (Index a = 0; a < m; ++a) {
    for (Index b = 0; b < n; ++b) {
      std::vector<Wide> coefficients(n, 0);
      for (Index i = 0; i < n; ++i) {
        if (i < rank) {
          coefficients[i] =
              static_cast<Wide>(basis.at(b, i)) * in.observed.at(a) / lambda[i];
        }
        for (Index j = 0; j < n; ++j) {
          if (i >= rank && j >= rank) {
            continue;
          }
          Wide divided = 0;
          if (i < rank && j < rank) {
            divided = -1 / (lambda[i] * lambda[j]);
          } else {
            const Wide retained = i < rank ? lambda[i] : lambda[j];
            const Wide discarded = i < rank ? lambda[j] : lambda[i];
            if (!(retained > discarded)) {
              return fail(ErrorCode::IllConditioned,
                          "Spectral separation unresolved");
            }
            divided = 1 / (retained * (retained - discarded));
          }
          const Wide h = (static_cast<Wide>(av[(a * n) + i]) * basis.at(b, j)) +
                         (static_cast<Wide>(basis.at(b, i)) * av[(a * n) + j]);
          coefficients[i] += divided * h * y[j];
        }
      }
      for (Index r = 0; r < n; ++r) {
        Wide v = 0;
        for (Index i = 0; i < n; ++i) {
          v += basis.at(r, i) * coefficients[i];
        }
        if (!store(std::scalbn(v, -2 * exponent),
                   out.jacobian.at(r, (a * n) + b))) {
          return fail(ErrorCode::IllConditioned,
                      "Response derivative is not representable");
        }
      }
    }
  }
  auto propagated = covariance::propagateCovariance(
      out.jacobian.view(), in.joint_covariance, validation);
  if (!propagated) {
    return Result<Output>::failure(propagated.status().code(),
                                   std::string(propagated.status().message()));
  }
  out.covariance = std::move(propagated).value();
  return Result<Output>::success(std::move(out));
}
} // namespace vss::math::linear
