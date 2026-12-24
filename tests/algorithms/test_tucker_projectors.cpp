#include "Test.hpp"

#include <array>
#include <cmath>
#include <vss/math/Core.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Matrix.hpp>
#include <vss/math/Tensor.hpp>
#include <vss/math/TensorDecomposition.hpp>
#include <vss/math/TensorLimits.hpp>
#include <vss/math/TensorShape.hpp>
#include <vss/math/linear/SolvePolicy.hpp>

namespace {
using namespace vss::math;

void retainedProjectorAndTailBound() {
  constexpr std::array<Extent, 3> shape{2U, 3U, 2U};
  constexpr std::array<Scalar, 12> values{3, 0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0};
  const auto dimensions = TensorShape::create(shape);
  VSS_CHECK(dimensions);
  auto tensor =
      Tensor::create(dimensions.value(), 0.0, TensorLimits{values.size()});
  VSS_CHECK(tensor);
  for (Extent i = 0U; i < values.size(); ++i) {
    const std::array<Index, 3> index{i / 6U, (i / 2U) % 3U, i % 2U};
    tensor.value().at(index) = values.at(i);
  }
  SolvePolicy policy{};
  policy.rank_abs = 1e-14;
  policy.rank_rel = 1e-12;
  policy.iteration.max_iterations = 256U;
  policy.iteration.abs = 1e-12;
  policy.iteration.rel = 1e-12;
  constexpr Limits limits{
      .elements = 1'000'000U, .bytes = 64'000'000U, .evaluations = 0U};
  // Mode 1 has a repeated leading singular value and a separated zero.
  // Its complete leading subspace is identifiable even though its basis is not.
  const auto full = tuckerHOSVD(
      tensor.value(), std::array<Extent, 3>{2U, 2U, 2U}, policy, limits);
  VSS_CHECK(full);
  VSS_CHECK(full.value().axes.view().size() == 3U);
  const Matrix& leading = full.value().axes.view().subspan(1U, 1U).front();
  VSS_CHECK(leading.rows() == 3U && leading.columns() == 2U);
  for (Extent row = 0U; row < 3U; ++row) {
    for (Extent col = 0U; col < 3U; ++col) {
      Scalar projector = 0.0;
      for (Extent k = 0U; k < 2U; ++k) {
        projector = std::fma(leading.at(row, k), leading.at(col, k), projector);
      }
      const Scalar expected = row == col && row < 2U ? 1.0 : 0.0;
      VSS_CHECK(std::abs(projector - expected) < 1e-10);
    }
  }
  // Independently, the discarded mode-tail energies for ranks [1,2,1]
  // are 9, 0 and 9. Rank-one choices within either tied cluster may vary.
  const auto truncated = tuckerHOSVD(
      tensor.value(), std::array<Extent, 3>{1U, 2U, 1U}, policy, limits);
  VSS_CHECK(truncated);
  const auto rebuilt = reconstructTucker(truncated.value(), limits);
  VSS_CHECK(rebuilt && rebuilt.value().size() == values.size());
  Scalar squaredError = 0.0;
  for (Extent i = 0U; i < values.size(); ++i) {
    const std::array<Index, 3> index{i / 6U, (i / 2U) % 3U, i % 2U};
    const Scalar difference = values.at(i) - rebuilt.value().at(index);
    squaredError = std::fma(difference, difference, squaredError);
  }
  VSS_CHECK(squaredError <= 18.0 + 1e-10);
  VSS_CHECK(std::abs(truncated.value().residual_norm -
                     std::sqrt(squaredError)) < 1e-10);
}
} // namespace

// VSS-MATH-TRACEABILITY: C105 CASE-C105.tucker-truncated-error-bound
int main() { retainedProjectorAndTailBound(); }
