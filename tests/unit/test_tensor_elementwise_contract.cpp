#include "Test.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <span>
#include <utility>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/Tensor.hpp>
#include <vss/math/TensorElementwise.hpp>
#include <vss/math/TensorLimits.hpp>
#include <vss/math/TensorShape.hpp>

namespace {
using namespace vss::math;
constexpr Limits limits{.elements = 32U, .bytes = 4096U, .evaluations = 32U};

Tensor inputTensor() {
  constexpr std::array<Extent, 2> shape{2U, 1U};
  const auto dimensions = TensorShape::create(shape);
  VSS_CHECK(dimensions);
  auto tensor = Tensor::create(dimensions.value(), 0.0, TensorLimits{2U});
  VSS_CHECK(tensor);
  tensor.value().at(std::array<Index, 2>{0U, 0U}) = 1.0;
  tensor.value().at(std::array<Index, 2>{1U, 0U}) = 2.0;
  return std::move(tensor).value();
}

void broadcastReference() {
  constexpr std::array<Extent, 2> destination{2U, 3U};
  constexpr std::array<Index, 2> axes{0U, 1U};
  constexpr std::array<Scalar, 6> expected{1.0, 1.0, 1.0, 2.0, 2.0, 2.0};
  const Tensor input = inputTensor();
  const auto result = broadcastTo(input, destination, axes, limits);
  VSS_CHECK(result);
  const auto& output = result.value();
  VSS_CHECK(output.size() == expected.size());
  VSS_CHECK(std::ranges::equal(output.shape().extents(), destination));
  VSS_CHECK(std::ranges::equal(
      std::span<const Scalar>(output.data(), output.size()), expected));
}

void transformReference() {
  const Tensor input = inputTensor();
  Index calls = 0U;
  std::array<Scalar, 2> seen{};
  const UnaryFunction failure = [&](Scalar value) {
    if (calls < seen.size()) {
      seen.at(calls) = value;
    }
    ++calls;
    if (calls == 2U) {
      return Result<Scalar>::failure(ErrorCode::InvalidDomain, "second input");
    }
    return Result<Scalar>::success(value);
  };
  const auto failed = transformElements(input, failure, limits);
  VSS_CHECK(!failed && failed.status().code() == ErrorCode::InvalidDomain);
  VSS_CHECK(calls == 2U);
  VSS_CHECK(seen.at(0U) == 1.0 && seen.at(1U) == 2.0);

  calls = 0U;
  const auto limited = transformElements(
      input, failure, {.elements = 32U, .bytes = 1U, .evaluations = 32U});
  VSS_CHECK(!limited && limited.status().code() == ErrorCode::ResourceLimit);
  VSS_CHECK(calls == 0U);

  Tensor invalid = inputTensor();
  invalid.at(std::array<Index, 2>{1U, 0U}) =
      std::numeric_limits<Scalar>::infinity();
  const auto nonfinite = transformElements(invalid, failure, limits);
  VSS_CHECK(!nonfinite &&
            nonfinite.status().code() == ErrorCode::NonFiniteInput);
  VSS_CHECK(calls == 0U);
}
} // namespace

int main() try {
  broadcastReference();
  transformReference();
  return 0;
} catch (...) {
  return 1;
}
