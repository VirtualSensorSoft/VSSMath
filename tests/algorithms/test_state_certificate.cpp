#include "signal/detail/StateCertificate.hpp"

#include <iostream>
#include <limits>
#include <vss/math/Matrix.hpp>

int main() {
  using namespace vss::math;
  using namespace vss::math::signal::detail;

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

  constexpr Limits limits{.elements = 128U, .bytes = 4096U, .evaluations = 0U};
  const auto verified =
      verifiedInverseInfinityNorm(matrix.view(), inverse.view(), limits);
  if (!verified || verified.value() < 1.5) {
    std::cerr << "exact nonorthogonal inverse was not verified\n";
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

  const auto resourceRejected = verifiedInverseInfinityNorm(
      matrix.view(), inverse.view(),
      Limits{.elements = 3U, .bytes = 4096U, .evaluations = 0U});
  if (resourceRejected ||
      resourceRejected.status().code() != ErrorCode::ResourceLimit) {
    std::cerr << "inverse workspace limit was not enforced\n";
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
