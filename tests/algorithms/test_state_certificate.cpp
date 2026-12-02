#include "signal/detail/StateCertificate.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <exception>
#include <iostream>
#include <limits>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Matrix.hpp>
#include <vss/math/Vector.hpp>

namespace {

vss::math::Matrix approximateInverse(const vss::math::Matrix& matrix) {
  using namespace vss::math;
  const Extent n = matrix.rows();
  Matrix augmented(n, 2U * n);
  for (Extent row = 0U; row < n; ++row) {
    for (Extent column = 0U; column < n; ++column) {
      augmented.at(row, column) = matrix.at(row, column);
    }
    augmented.at(row, n + row) = 1.0;
  }
  for (Extent pivot = 0U; pivot < n; ++pivot) {
    Extent best = pivot;
    for (Extent row = pivot + 1U; row < n; ++row) {
      if (std::abs(augmented.at(row, pivot)) >
          std::abs(augmented.at(best, pivot))) {
        best = row;
      }
    }
    for (Extent column = 0U; column < 2U * n; ++column) {
      std::swap(augmented.at(pivot, column), augmented.at(best, column));
    }
    const Scalar diagonal = augmented.at(pivot, pivot);
    for (Extent column = 0U; column < 2U * n; ++column) {
      augmented.at(pivot, column) /= diagonal;
    }
    for (Extent row = 0U; row < n; ++row) {
      if (row == pivot) {
        continue;
      }
      const Scalar factor = augmented.at(row, pivot);
      for (Extent column = 0U; column < 2U * n; ++column) {
        augmented.at(row, column) -= factor * augmented.at(pivot, column);
      }
    }
  }
  Matrix inverse(n, n);
  for (Extent row = 0U; row < n; ++row) {
    for (Extent column = 0U; column < n; ++column) {
      inverse.at(row, column) = augmented.at(row, n + column);
    }
  }
  return inverse;
}

} // namespace

static int runStateCertificateChecks() {
  using namespace vss::math;
  using namespace vss::math::signal::detail;
  constexpr Limits limits{.elements = 128U, .bytes = 4096U, .evaluations = 0U};

  constexpr Limits phaseLimits{.elements = 65536U,
                               .bytes = std::size_t{4U} * 1024U * 1024U,
                               .evaluations = 0U};
  const auto ordinaryPhase = certifiedPhaseTrig(0.5, 0.5, phaseLimits);
  if (!ordinaryPhase ||
      std::abs(ordinaryPhase.value().cosine - std::cos(0.25L)) > 1.0e-17L ||
      std::abs(ordinaryPhase.value().sine - std::sin(0.25L)) > 1.0e-17L) {
    std::cerr << "ordinary exact phase enclosure missed its reference\n";
    return 1;
  }
  const Scalar tinyFrequency = std::numeric_limits<Scalar>::denorm_min();
  const Scalar hugeDelay = std::ldexp(1.0, 1023);
  const auto hugePhase =
      certifiedPhaseTrig(tinyFrequency, hugeDelay, phaseLimits);
  const long double exactTinyPhase = std::ldexp(1.0L, -51);
  if (!hugePhase ||
      std::abs(hugePhase.value().sine - std::sin(exactTinyPhase)) > 1.0e-17L ||
      std::abs(hugePhase.value().cosine - std::cos(exactTinyPhase)) >
          1.0e-17L) {
    std::cerr << "huge dyadic delay phase was not enclosed\n";
    return 1;
  }
  const auto limitedPhase = certifiedPhaseTrig(
      0.5, 0.5, Limits{.elements = 1U, .bytes = 64U, .evaluations = 0U});
  if (limitedPhase ||
      limitedPhase.status().code() != ErrorCode::ResourceLimit) {
    std::cerr << "phase exact arithmetic ignored its resource budget\n";
    return 1;
  }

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
  const SchurCandidate stableCandidate{q, schur, 0, 0U};
  const auto stableProof = verifySchurCandidate(
      original.view(), stableCandidate, inverseQ.view(), phaseLimits);
  if (!stableProof || stableProof.value().inside != 2U ||
      stableProof.value().outside != 0U || stableProof.value().boundary != 0U) {
    std::cerr << "verified rational-circle proof did not transfer stability\n";
    return 1;
  }
  const auto cappedProof = verifySchurCandidate(
      original.view(), stableCandidate, inverseQ.view(), phaseLimits, 0U);
  if (cappedProof || cappedProof.status().code() != ErrorCode::NoConvergence) {
    std::cerr << "circle subdivision cap did not fail as inconclusive\n";
    return 1;
  }
  Matrix unstableOriginal(2U, 2U);
  unstableOriginal.at(0U, 0U) = 1.5;
  unstableOriginal.at(0U, 1U) = -0.625;
  unstableOriginal.at(1U, 0U) = std::ldexp(1.0, -14);
  unstableOriginal.at(1U, 1U) = 0.25;
  Matrix unstableSchur(2U, 2U);
  unstableSchur.at(0U, 0U) = 1.5;
  unstableSchur.at(1U, 1U) = 0.25;
  const SchurCandidate unstableCandidate{q, unstableSchur, 0, 0U};
  const auto unstableProof = verifySchurCandidate(
      unstableOriginal.view(), unstableCandidate, inverseQ.view(), phaseLimits);
  if (!unstableProof || unstableProof.value().inside != 1U ||
      unstableProof.value().outside != 1U ||
      unstableProof.value().boundary != 0U) {
    std::cerr
        << "verified rational-circle proof lost the unstable root count\n";
    return 1;
  }
  Matrix boundarySchur(2U, 2U);
  boundarySchur.at(0U, 0U) = 1.0;
  boundarySchur.at(1U, 1U) = 0.25;
  Matrix identityQ(2U, 2U);
  identityQ.at(0U, 0U) = 1.0;
  identityQ.at(1U, 1U) = 1.0;
  const SchurCandidate boundaryCandidate{identityQ, boundarySchur, 0, 0U};
  Matrix exactBoundaryOriginal(boundarySchur);
  const auto exactBoundary =
      verifySchurCandidate(exactBoundaryOriginal.view(), boundaryCandidate,
                           identityQ.view(), phaseLimits);
  if (!exactBoundary || exactBoundary.value().boundary != 1U ||
      exactBoundary.value().inside != 1U) {
    std::cerr << "exact unit-circle root was not classified as boundary\n";
    return 1;
  }
  exactBoundaryOriginal.at(0U, 1U) = std::ldexp(1.0, -20);
  const auto perturbedBoundary =
      verifySchurCandidate(exactBoundaryOriginal.view(), boundaryCandidate,
                           identityQ.view(), phaseLimits);
  if (perturbedBoundary ||
      perturbedBoundary.status().code() != ErrorCode::NoConvergence) {
    std::cerr << "perturbed boundary root was treated as a proved count\n";
    return 1;
  }
  Matrix almostMarginal(1U, 1U);
  almostMarginal.at(0U, 0U) = std::nextafter(1.0, 0.0);
  Matrix marginalOriginal(1U, 1U, 1.0);
  Matrix scalarIdentity(1U, 1U, 1.0);
  const SchurCandidate almostMarginalCandidate{scalarIdentity, almostMarginal,
                                               0, 0U};
  const auto unresolvedMargin =
      verifySchurCandidate(marginalOriginal.view(), almostMarginalCandidate,
                           scalarIdentity.view(), phaseLimits);
  if (unresolvedMargin ||
      unresolvedMargin.status().code() != ErrorCode::NoConvergence) {
    std::cerr << "uncertain near-boundary spectrum was over-certified\n";
    return 1;
  }
  Matrix falseInverse(2U, 2U);
  falseInverse.at(0U, 0U) = 1.0;
  falseInverse.at(1U, 1U) = 1.0;
  if (verifySchurCandidate(original.view(), stableCandidate,
                           falseInverse.view(), phaseLimits)) {
    std::cerr << "Schur verification accepted an unverified basis inverse\n";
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
  const SchurCandidate perturbedCandidate{q, perturbedSchur, 0, 0U};
  const auto perturbedCapped = verifySchurCandidate(
      original.view(), perturbedCandidate, inverseQ.view(), phaseLimits, 0U);
  if (perturbedCapped ||
      perturbedCapped.status().code() != ErrorCode::NoConvergence) {
    std::cerr << "perturbed candidate cap was mislabeled as instability\n";
    return 1;
  }
  Matrix denseSchurInput(3U, 3U);
  const std::array<std::array<Scalar, 3U>, 3U> denseStableValues{{
      {{1.75, -0.5, -0.75}},
      {{1.5, -0.25, -0.75}},
      {{1.625, -0.5, -0.625}},
  }};
  for (Extent row = 0U; row < 3U; ++row) {
    for (Extent column = 0U; column < 3U; ++column) {
      denseSchurInput.at(row, column) = denseStableValues.at(row).at(column);
    }
  }
  const auto generatedCandidate =
      makeSchurCandidate(denseSchurInput.view(), phaseLimits);
  if (!generatedCandidate) {
    std::cerr << "dense Hessenberg/Francis candidate failed: "
              << generatedCandidate.status().message() << '\n';
    return 1;
  }
  const Matrix generatedInverse =
      approximateInverse(generatedCandidate.value().q);
  const auto generatedProof =
      verifySchurCandidate(denseSchurInput.view(), generatedCandidate.value(),
                           generatedInverse.view(), phaseLimits);
  if (!generatedProof || generatedProof.value().inside != 3U ||
      generatedProof.value().outside != 0U ||
      generatedProof.value().boundary != 0U) {
    std::cerr << "dense Hessenberg/Francis candidate was not certified\n";
    return 1;
  }
  Matrix fiveQ(5U, 5U);
  for (Extent i = 0U; i < 5U; ++i) {
    fiveQ.at(i, i) = 1.0;
  }
  fiveQ.at(0U, 1U) = 0.25;
  fiveQ.at(1U, 2U) = -0.125;
  fiveQ.at(2U, 3U) = 0.25;
  fiveQ.at(3U, 4U) = 0.125;
  fiveQ.at(0U, 4U) = -0.125;
  const Matrix fiveQInverse = approximateInverse(fiveQ);
  constexpr std::array<Scalar, 5U> fiveEigenvalues{0.5, 0.25, 0.125, -0.25,
                                                   0.375};
  Matrix fiveD(5U, 5U);
  for (Extent i = 0U; i < fiveEigenvalues.size(); ++i) {
    fiveD.at(i, i) = fiveEigenvalues.at(i);
  }
  Matrix fiveDense(5U, 5U);
  for (Extent row = 0U; row < 5U; ++row) {
    for (Extent column = 0U; column < 5U; ++column) {
      for (Extent inner = 0U; inner < 5U; ++inner) {
        fiveDense.at(row, column) += fiveQ.at(row, inner) *
                                     fiveD.at(inner, inner) *
                                     fiveQInverse.at(inner, column);
      }
    }
  }
  const auto fiveCandidate = makeSchurCandidate(fiveDense.view(), phaseLimits);
  if (!fiveCandidate) {
    std::cerr << "five-dimensional Hessenberg/Francis candidate failed: "
              << fiveCandidate.status().message() << '\n';
    return 1;
  }
  const Matrix fiveCandidateInverse =
      approximateInverse(fiveCandidate.value().q);
  const auto fiveProof =
      verifySchurCandidate(fiveDense.view(), fiveCandidate.value(),
                           fiveCandidateInverse.view(), phaseLimits);
  if (!fiveProof || fiveProof.value().inside != 5U ||
      fiveProof.value().outside != 0U || fiveProof.value().boundary != 0U) {
    std::cerr << "five-dimensional dense candidate was not certified";
    if (!fiveProof) {
      std::cerr << ": " << fiveProof.status().message();
    }
    std::cerr << '\n';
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
      classifyBlockUpperTriangularStability(stableBlock.view(), phaseLimits);
  if (!stableBlockResult || !stableBlockResult.value() ||
      !*stableBlockResult.value()) {
    std::cerr << "stable real 2x2 Schur block was not classified\n";
    return 1;
  }
  stableBlock.at(0U, 1U) = -1.0;
  stableBlock.at(1U, 0U) = 1.0;
  const auto marginalBlockResult =
      classifyBlockUpperTriangularStability(stableBlock.view(), phaseLimits);
  if (!marginalBlockResult || !marginalBlockResult.value() ||
      *marginalBlockResult.value()) {
    std::cerr << "marginal real 2x2 Schur block was not rejected\n";
    return 1;
  }
  stableBlock.at(0U, 1U) = -1.25;
  stableBlock.at(1U, 0U) = 1.25;
  const auto unstableBlockResult =
      classifyBlockUpperTriangularStability(stableBlock.view(), phaseLimits);
  if (!unstableBlockResult || !unstableBlockResult.value() ||
      *unstableBlockResult.value()) {
    std::cerr << "unstable real 2x2 Schur block was not rejected\n";
    return 1;
  }
  const auto blockBudgetResult = classifyBlockUpperTriangularStability(
      stableBlock.view(),
      Limits{.elements = 1U, .bytes = 1U, .evaluations = 0U});
  if (blockBudgetResult ||
      blockBudgetResult.status().code() != ErrorCode::ResourceLimit) {
    std::cerr << "exact block classification ignored caller resource limits\n";
    return 1;
  }
  Matrix coupledBlocks(3U, 3U);
  coupledBlocks.at(0U, 1U) = -0.5;
  coupledBlocks.at(0U, 2U) = 100.0;
  coupledBlocks.at(1U, 0U) = 0.5;
  coupledBlocks.at(1U, 2U) = -20.0;
  coupledBlocks.at(2U, 2U) = 0.25;
  const auto coupledResult =
      classifyBlockUpperTriangularStability(coupledBlocks.view(), phaseLimits);
  if (!coupledResult || !coupledResult.value() || !*coupledResult.value()) {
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
  const auto unsupportedResult =
      classifyBlockUpperTriangularStability(unsupported.view(), phaseLimits);
  if (!unsupportedResult || unsupportedResult.value()) {
    std::cerr << "non-block-upper-triangular matrix was misclassified\n";
    return 1;
  }

  Matrix denseStable(3U, 3U);
  const std::array<std::array<Scalar, 3U>, 3U> denseCoefficients{{
      {{3.0 / 8.0, -1.0 / 8.0, 1.0 / 8.0}},
      {{3.0 / 8.0, -1.0 / 8.0, -3.0 / 8.0}},
      {{1.0 / 2.0, -1.0 / 2.0, 0.0}},
  }};
  for (Extent row = 0U; row < 3U; ++row) {
    for (Extent column = 0U; column < 3U; ++column) {
      denseStable.at(row, column) = denseCoefficients.at(row).at(column);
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
    if (denseResidual) {
      std::cerr << ", bound=" << denseResidual.value();
    }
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

  const auto streamedInverse = verifiedInverseInfinityNorm(
      matrix.view(), inverse.view(),
      Limits{.elements = 3U, .bytes = 4096U, .evaluations = 0U});
  if (!streamedInverse || streamedInverse.value() < 1.5) {
    std::cerr << "streamed inverse proof incorrectly required workspace\n";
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

int main() noexcept {
  try {
    return runStateCertificateChecks();
  } catch (const std::exception& error) {
    std::cerr << "state-certificate test threw: " << error.what() << '\n';
    return 1;
  }
}
