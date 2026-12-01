#include "signal/detail/StateCertificate.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <vss/math/Matrix.hpp>
#include <vss/math/Vector.hpp>

namespace {

vss::math::Matrix approximateInverse(const vss::math::Matrix& matrix) {
  using namespace vss::math;
  const Extent n = matrix.rows();
  Matrix augmented(n, 2U * n);
  for (Extent row = 0U; row < n; ++row) {
    for (Extent column = 0U; column < n; ++column)
      augmented.at(row, column) = matrix.at(row, column);
    augmented.at(row, n + row) = 1.0;
  }
  for (Extent pivot = 0U; pivot < n; ++pivot) {
    Extent best = pivot;
    for (Extent row = pivot + 1U; row < n; ++row) {
      if (std::abs(augmented.at(row, pivot)) >
          std::abs(augmented.at(best, pivot)))
        best = row;
    }
    for (Extent column = 0U; column < 2U * n; ++column)
      std::swap(augmented.at(pivot, column), augmented.at(best, column));
    const Scalar diagonal = augmented.at(pivot, pivot);
    for (Extent column = 0U; column < 2U * n; ++column)
      augmented.at(pivot, column) /= diagonal;
    for (Extent row = 0U; row < n; ++row) {
      if (row == pivot)
        continue;
      const Scalar factor = augmented.at(row, pivot);
      for (Extent column = 0U; column < 2U * n; ++column)
        augmented.at(row, column) -= factor * augmented.at(pivot, column);
    }
  }
  Matrix inverse(n, n);
  for (Extent row = 0U; row < n; ++row) {
    for (Extent column = 0U; column < n; ++column)
      inverse.at(row, column) = augmented.at(row, n + column);
  }
  return inverse;
}

} // namespace

int main() {
  using namespace vss::math;
  using namespace vss::math::signal::detail;
  constexpr Limits limits{.elements = 128U, .bytes = 4096U, .evaluations = 0U};

  Matrix original(2U, 2U);
  original.at(0U, 0U) = 0.5;
  original.at(0U, 1U) = -0.125;
  original.at(1U, 0U) = std::ldexp(1.0, -14);
  original.at(1U, 1U) = 0.25;
  Matrix q(2U, 2U);
  q.at(0U, 0U) = 1.0;
  q.at(0U, 1U) = 1.0;
  q.at(1U, 1U) = 2.0;
  Matrix inverseQ(2U, 2U);
  inverseQ.at(0U, 0U) = 1.0;
  inverseQ.at(0U, 1U) = -0.5;
  inverseQ.at(1U, 1U) = 0.5;
  Matrix schur(2U, 2U);
  schur.at(0U, 0U) = 0.5;
  schur.at(1U, 1U) = 0.25;
  const auto similarityError = verifiedSimilarityErrorInfinityNorm(
      original.view(), q.view(), inverseQ.view(), schur.view(), limits);
  if (!similarityError || similarityError.value() < std::ldexp(3.0, -14)) {
    std::cerr << "similarity residual omitted the original-A defect\n";
    return 1;
  }
  if (similarityError.value() > std::ldexp(3.0, -14) + 1.0e-12) {
    std::cerr << "similarity residual enclosure is excessively wide\n";
    return 1;
  }
  Matrix perturbedSchur(schur);
  perturbedSchur.at(0U, 0U) += std::ldexp(1.0, -10);
  const auto perturbedSimilarityError = verifiedSimilarityErrorInfinityNorm(
      original.view(), q.view(), inverseQ.view(), perturbedSchur.view(),
      limits);
  if (!perturbedSimilarityError ||
      perturbedSimilarityError.value() <= similarityError.value()) {
    std::cerr << "similarity proof ignored a perturbed Schur candidate\n";
    return 1;
  }
  Matrix singularQ(2U, 2U);
  const auto singularSimilarity = verifiedSimilarityErrorInfinityNorm(
      original.view(), singularQ.view(), singularQ.view(), schur.view(),
      limits);
  if (singularSimilarity ||
      singularSimilarity.status().code() != ErrorCode::NoConvergence) {
    std::cerr << "singular similarity basis was not rejected\n";
    return 1;
  }
  Matrix exactQ(2U, 2U);
  exactQ.at(0U, 0U) = 1.0;
  exactQ.at(1U, 1U) = 1.0;
  const auto exactSimilarityError = verifiedSimilarityErrorInfinityNorm(
      schur.view(), exactQ.view(), exactQ.view(), schur.view(), limits);
  if (!exactSimilarityError || exactSimilarityError.value() != 0.0) {
    std::cerr << "exact similarity did not preserve a zero residual\n";
    return 1;
  }

  Matrix stableBlock(2U, 2U);
  stableBlock.at(0U, 0U) = 0.0;
  stableBlock.at(0U, 1U) = -0.5;
  stableBlock.at(1U, 0U) = 0.5;
  stableBlock.at(1U, 1U) = 0.0;
  const auto stableBlockResult =
      classifyBlockUpperTriangularStability(stableBlock.view());
  if (!stableBlockResult || !*stableBlockResult) {
    std::cerr << "stable real 2x2 Schur block was not classified\n";
    return 1;
  }
  stableBlock.at(0U, 1U) = -1.0;
  stableBlock.at(1U, 0U) = 1.0;
  const auto marginalBlockResult =
      classifyBlockUpperTriangularStability(stableBlock.view());
  if (!marginalBlockResult || *marginalBlockResult) {
    std::cerr << "marginal real 2x2 Schur block was not rejected\n";
    return 1;
  }
  stableBlock.at(0U, 1U) = -1.25;
  stableBlock.at(1U, 0U) = 1.25;
  const auto unstableBlockResult =
      classifyBlockUpperTriangularStability(stableBlock.view());
  if (!unstableBlockResult || *unstableBlockResult) {
    std::cerr << "unstable real 2x2 Schur block was not rejected\n";
    return 1;
  }
  Matrix coupledBlocks(3U, 3U);
  coupledBlocks.at(0U, 1U) = -0.5;
  coupledBlocks.at(0U, 2U) = 100.0;
  coupledBlocks.at(1U, 0U) = 0.5;
  coupledBlocks.at(1U, 2U) = -20.0;
  coupledBlocks.at(2U, 2U) = 0.25;
  const auto coupledResult =
      classifyBlockUpperTriangularStability(coupledBlocks.view());
  if (!coupledResult || !*coupledResult) {
    std::cerr << "upper coupling changed certified diagonal block spectrum\n";
    return 1;
  }

  Matrix unsupported(3U, 3U);
  unsupported.at(0U, 0U) = 0.5;
  unsupported.at(0U, 1U) = 0.25;
  unsupported.at(1U, 0U) = 0.25;
  unsupported.at(1U, 1U) = 0.5;
  unsupported.at(2U, 1U) = 0.125;
  unsupported.at(2U, 2U) = 0.25;
  if (classifyBlockUpperTriangularStability(unsupported.view())) {
    std::cerr << "non-block-upper-triangular matrix was misclassified\n";
    return 1;
  }

  Matrix denseStable(3U, 3U);
  const Scalar denseCoefficients[3U][3U] = {{3.0 / 8.0, -1.0 / 8.0, 1.0 / 8.0},
                                            {3.0 / 8.0, -1.0 / 8.0, -3.0 / 8.0},
                                            {1.0 / 2.0, -1.0 / 2.0, 0.0}};
  for (Extent row = 0U; row < 3U; ++row) {
    for (Extent column = 0U; column < 3U; ++column) {
      denseStable.at(row, column) = denseCoefficients[row][column];
    }
  }
  const auto denseCertificate =
      certifyContractivePower(denseStable.view(), limits);
  if (!denseCertificate || !denseCertificate.value()) {
    std::cerr << "dense stable matrix did not obtain a contractive-power "
                 "certificate\n";
    return 1;
  }
  constexpr Limits schurLimits{
      .elements = 2048U, .bytes = 32768U, .evaluations = 0U};
  const auto denseCandidate =
      makeSchurCandidate(denseStable.view(), schurLimits);
  if (!denseCandidate || denseCandidate.value().sweeps == 0U ||
      denseCandidate.value().q.rows() != 3U ||
      denseCandidate.value().t.rows() != 3U ||
      denseCandidate.value().t.at(2U, 0U) != 0.0) {
    std::cerr << "dense matrix did not produce a real-Schur candidate\n";
    return 1;
  }
  Matrix scaledDense(3U, 3U);
  for (Extent row = 0U; row < 3U; ++row) {
    for (Extent column = 0U; column < 3U; ++column) {
      scaledDense.at(row, column) = std::ldexp(
          denseStable.at(row, column), -denseCandidate.value().scaleExponent);
    }
  }
  const Matrix inverseDenseQ = approximateInverse(denseCandidate.value().q);
  const auto denseResidual = verifiedSimilarityErrorInfinityNorm(
      scaledDense.view(), denseCandidate.value().q.view(), inverseDenseQ.view(),
      denseCandidate.value().t.view(), schurLimits);
  if (!denseResidual || denseResidual.value() > 1.0e-12) {
    std::cerr << "Francis candidate failed original-matrix similarity check"
              << " (status=" << static_cast<int>(denseResidual.status().code());
    if (denseResidual)
      std::cerr << ", bound=" << denseResidual.value();
    std::cerr << ")\n";
    return 1;
  }
  const auto cappedCandidate =
      makeSchurCandidate(denseStable.view(), schurLimits, 0U);
  if (cappedCandidate ||
      cappedCandidate.status().code() != ErrorCode::NoConvergence) {
    std::cerr << "Francis candidate ignored its global sweep cap\n";
    return 1;
  }
  Matrix schurBlocks(3U, 3U);
  schurBlocks.at(0U, 0U) = -0.5;
  schurBlocks.at(0U, 1U) = 0.75;
  schurBlocks.at(0U, 2U) = 2.0;
  schurBlocks.at(1U, 0U) = -0.75;
  schurBlocks.at(1U, 1U) = -0.5;
  schurBlocks.at(2U, 2U) = 0.25;
  const auto blockCandidate =
      makeSchurCandidate(schurBlocks.view(), schurLimits);
  if (!blockCandidate || blockCandidate.value().sweeps != 0U ||
      blockCandidate.value().t.at(0U, 2U) != 0.5) {
    std::cerr << "already-Hessenberg Schur blocks were not preserved\n";
    return 1;
  }
  Matrix scaledBlocks(3U, 3U);
  for (Extent row = 0U; row < 3U; ++row) {
    for (Extent column = 0U; column < 3U; ++column) {
      scaledBlocks.at(row, column) = std::ldexp(
          schurBlocks.at(row, column), -blockCandidate.value().scaleExponent);
    }
  }
  const auto blockResidual = verifiedSimilarityErrorInfinityNorm(
      scaledBlocks.view(), blockCandidate.value().q.view(),
      blockCandidate.value().q.view(), blockCandidate.value().t.view(),
      schurLimits);
  if (!blockResidual || blockResidual.value() != 0.0) {
    std::cerr << "already-Hessenberg candidate failed exact similarity proof\n";
    return 1;
  }

  Matrix matrix(2U, 2U);
  matrix.at(0U, 0U) = 1.0;
  matrix.at(0U, 1U) = 1.0;
  matrix.at(1U, 0U) = 0.0;
  matrix.at(1U, 1U) = 2.0;

  Matrix inverse(2U, 2U);
  inverse.at(0U, 0U) = 1.0;
  inverse.at(0U, 1U) = -0.5;
  inverse.at(1U, 0U) = 0.0;
  inverse.at(1U, 1U) = 0.5;

  const auto verified =
      verifiedInverseInfinityNorm(matrix.view(), inverse.view(), limits);
  if (!verified || verified.value() < 1.5) {
    std::cerr << "exact nonorthogonal inverse was not verified\n";
    return 1;
  }
  const auto enclosedInverse = verifiedInverseInfinityNorm(
      matrix.view(), inverse.view(), limits, 1.0e-12);
  if (!enclosedInverse || enclosedInverse.value() <= verified.value()) {
    std::cerr
        << "inverse certificate did not include coefficient uncertainty\n";
    return 1;
  }
  const Vector solution(std::array<Scalar, 2U>{0.5, 0.5});
  const Vector rhs(std::array<Scalar, 2U>{1.0, 1.0});
  const auto residual =
      verifiedResidualInfinityNorm(matrix.view(), solution.view(), rhs.view());
  const auto uncertainResidual = verifiedResidualInfinityNorm(
      matrix.view(), solution.view(), rhs.view(), 1.0e-12);
  if (!residual || !uncertainResidual ||
      uncertainResidual.value() <= residual.value()) {
    std::cerr
        << "residual certificate did not include coefficient uncertainty\n";
    return 1;
  }

  Matrix zeroInverse(2U, 2U);
  const auto rejected =
      verifiedInverseInfinityNorm(matrix.view(), zeroInverse.view(), limits);
  if (rejected) {
    std::cerr << "zero inverse candidate passed verification\n";
    return 1;
  }

  Matrix perturbedInverse(inverse);
  perturbedInverse.at(0U, 0U) = 0.0;
  const auto perturbed = verifiedInverseInfinityNorm(
      matrix.view(), perturbedInverse.view(), limits);
  if (perturbed) {
    std::cerr << "noninverse candidate passed verification\n";
    return 1;
  }

  Matrix singular(2U, 2U);
  const auto singularRejected =
      verifiedInverseInfinityNorm(singular.view(), zeroInverse.view(), limits);
  if (singularRejected) {
    std::cerr << "singular matrix passed inverse verification\n";
    return 1;
  }
  if (singularRejected.status().code() != ErrorCode::NoConvergence) {
    std::cerr << "unverified inverse returned an unexpected status\n";
    return 1;
  }

  Matrix nearlySingular(2U, 2U);
  nearlySingular.at(0U, 0U) = std::ldexp(1.0, -30);
  nearlySingular.at(1U, 1U) = 1.0;
  Matrix misleadingInverse(2U, 2U);
  misleadingInverse.at(1U, 1U) = 1.0;
  const auto nearlySingularRejected = verifiedInverseInfinityNorm(
      nearlySingular.view(), misleadingInverse.view(), limits);
  if (nearlySingularRejected ||
      nearlySingularRejected.status().code() != ErrorCode::NoConvergence) {
    std::cerr << "near-singular inverse defect was not rejected\n";
    return 1;
  }

  const auto resourceRejected = verifiedInverseInfinityNorm(
      matrix.view(), inverse.view(),
      Limits{.elements = 3U, .bytes = 4096U, .evaluations = 0U});
  if (resourceRejected ||
      resourceRejected.status().code() != ErrorCode::ResourceLimit) {
    std::cerr << "inverse workspace limit was not enforced\n";
    return 1;
  }

  Matrix huge(1U, 1U, std::numeric_limits<Scalar>::max());
  Matrix twice(1U, 1U, 2.0);
  const auto overflowRejected =
      verifiedInverseInfinityNorm(huge.view(), twice.view(), limits);
  if (overflowRejected ||
      overflowRejected.status().code() != ErrorCode::NonFiniteResult) {
    std::cerr << "overflowing inverse residual was not rejected\n";
    return 1;
  }

  Matrix nonFinite(inverse);
  nonFinite.at(0U, 0U) = std::numeric_limits<Scalar>::infinity();
  const auto nonFiniteRejected =
      verifiedInverseInfinityNorm(matrix.view(), nonFinite.view(), limits);
  if (nonFiniteRejected ||
      nonFiniteRejected.status().code() != ErrorCode::NonFiniteInput) {
    std::cerr << "nonfinite candidate was not rejected\n";
    return 1;
  }
  return 0;
}
