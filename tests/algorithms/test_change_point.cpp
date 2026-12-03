#include "Test.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/probability/Distribution.hpp>
#include <vss/math/signal/ChangePoint.hpp>
#include <vss/math/statistics/Bootstrap.hpp>
#include <vss/math/statistics/Inference.hpp>

namespace {

using namespace vss::math;
using namespace vss::math::signal;

constexpr Limits ample{.elements = 100'000U,
                      .bytes = std::size_t{8U} * 1024U * 1024U,
                      .evaluations = 10'000U};

statistics::BootstrapPolicy permutationPolicy(Index draws = 127U) {
  return {.kind = statistics::BootstrapKind::iid,
          .block_length = 1U,
          .draws = draws,
          .confidence = 0.95,
          .interval = statistics::QuantileInterval::percentile,
          .invalid = statistics::InvalidDraw::reject};
}

void cusumEmitsChronologicalAlarmsAndResetsBothDirections() {
  const Vector values{std::array<Scalar, 4U>{1.0, -1.0, 1.0, -1.0}};
  const auto detected = cusum(values.view(), 0.0, 0.0, 1.0, ample);
  VSS_CHECK(detected.hasValue());
  const auto indices = detected.value().indices.view();
  VSS_CHECK(indices.size() == 4U);
  for (Index index = 0U; index < indices.size(); ++index) {
    VSS_CHECK(indices[index] == index);
  }
  VSS_CHECK(detected.value().statistics.size() == indices.size());
  for (Index index = 0U; index < indices.size(); ++index) {
    VSS_CHECK(detected.value().statistics.at(index) == 1.0);
  }
}

void cusumHandlesEmptyAndRejectsInvalidInputsAndLimits() {
  const Vector empty;
  const auto noAlarms = cusum(empty.view(), 0.0, 0.0, 1.0, ample);
  VSS_CHECK(noAlarms.hasValue());
  VSS_CHECK(noAlarms.value().indices.view().empty());
  VSS_CHECK(noAlarms.value().statistics.empty());

  const Vector one{std::array<Scalar, 1U>{0.5}};
  VSS_CHECK(cusum(one.view(), 0.0, -1.0, 1.0, ample).status().code() ==
            ErrorCode::InvalidDomain);
  VSS_CHECK(cusum(one.view(), 0.0, 0.0, 0.0, ample).status().code() ==
            ErrorCode::InvalidDomain);
  VSS_CHECK(cusum(one.view(), std::numeric_limits<Scalar>::infinity(), 0.0,
                  1.0, ample)
                .status()
                .code() == ErrorCode::NonFiniteInput);

  const Vector four{std::array<Scalar, 4U>{1.0, -1.0, 1.0, -1.0}};
  VSS_CHECK(cusum(four.view(), 0.0, 0.0, 1.0,
                  Limits{.elements = 0U, .bytes = ample.bytes,
                         .evaluations = 0U})
                .status()
                .code() == ErrorCode::ResourceLimit);
  VSS_CHECK(cusum(four.view(), 0.0, 0.0, 1.0,
                  Limits{.elements = ample.elements, .bytes = 1U,
                         .evaluations = 0U})
                .status()
                .code() == ErrorCode::ResourceLimit);

  const Scalar maximum = std::numeric_limits<Scalar>::max();
  const Vector extreme{std::array<Scalar, 1U>{maximum}};
  VSS_CHECK(cusum(extreme.view(), -maximum, 0.0, 1.0, ample)
                .status()
                .code() == ErrorCode::NonFiniteResult);
}

void permutationChangePointTestMatchesExactLevelShiftOracle() {
  const Vector values{std::array<Scalar, 6U>{0.0, 0.0, 0.0,
                                             1.0, 1.0, 1.0}};
  probability::Rng rng(41U);
  const auto result =
      changePointTest(values.view(), {2U, permutationPolicy()}, rng, ample);
  VSS_CHECK(result.hasValue());
  VSS_CHECK(std::abs(result.value().statistic - std::sqrt(6.0)) <= 1.0e-12);
  VSS_CHECK(result.value().p_value.has_value());
  VSS_CHECK(result.value().effective_df == std::nullopt);
  VSS_CHECK(result.value().sampling_error.has_value());
  const Scalar estimated = *result.value().p_value;
  VSS_CHECK(estimated >= 1.0 / 128.0);
  VSS_CHECK(estimated <= 1.0);
  VSS_CHECK(std::abs((estimated * 128.0 - 1.0) / 127.0 - 0.1) <= 0.2);
  VSS_CHECK(std::abs(estimated * 128.0 -
                     std::round(estimated * 128.0)) <= 1.0e-12);
}

void changePointTestHandlesConstantDataAndRejectsInvalidRequests() {
  const Vector constant(6U, 3.0);
  probability::Rng rng(9U);
  const auto result = changePointTest(
      constant.view(), {2U, permutationPolicy()}, rng, ample);
  VSS_CHECK(result.hasValue());
  VSS_CHECK(result.value().statistic == 0.0);
  VSS_CHECK(result.value().p_value == 1.0);
  VSS_CHECK(result.value().sampling_error == 0.0);

  const Vector tooShort{std::array<Scalar, 3U>{0.0, 1.0, 1.0}};
  VSS_CHECK(changePointTest(tooShort.view(), {2U, permutationPolicy()}, rng,
                            ample)
                .status()
                .code() == ErrorCode::InsufficientSamples);
  VSS_CHECK(changePointTest(constant.view(), {0U, permutationPolicy()}, rng,
                            ample)
                .status()
                .code() == ErrorCode::InvalidDomain);
  VSS_CHECK(changePointTest(constant.view(), {2U, permutationPolicy(0U)}, rng,
                            ample)
                .status()
                .code() == ErrorCode::InvalidDomain);
  VSS_CHECK(changePointTest(
                constant.view(),
                {2U, {.kind = statistics::BootstrapKind::iid,
                      .block_length = 1U,
                      .draws = 127U,
                      .confidence = 1.0,
                      .interval = statistics::QuantileInterval::percentile,
                      .invalid = statistics::InvalidDraw::reject}},
                rng, ample)
                .status()
                .code() == ErrorCode::InvalidDomain);
  const Scalar nan = std::numeric_limits<Scalar>::quiet_NaN();
  const Vector nonFinite{std::array<Scalar, 6U>{0.0, 0.0, 0.0,
                                                nan, 1.0, 1.0}};
  VSS_CHECK(changePointTest(nonFinite.view(), {2U, permutationPolicy()}, rng,
                            ample)
                .status()
                .code() == ErrorCode::NonFiniteInput);
}

void changePointTestPreflightsWorkStorageAndSupportsBlockDesigns() {
  const Vector values{std::array<Scalar, 6U>{0.0, 0.0, 0.0,
                                             1.0, 1.0, 1.0}};
  probability::Rng limitedRng(17U);
  probability::Rng referenceRng(17U);
  const auto denied = changePointTest(
      values.view(), {2U, permutationPolicy()}, limitedRng,
      Limits{.elements = ample.elements,
             .bytes = ample.bytes,
             .evaluations = 126U});
  VSS_CHECK(denied.status().code() == ErrorCode::ResourceLimit);
  const auto afterDenial =
      changePointTest(values.view(), {2U, permutationPolicy()}, limitedRng,
                      ample);
  const auto reference =
      changePointTest(values.view(), {2U, permutationPolicy()}, referenceRng,
                      ample);
  VSS_CHECK(afterDenial.hasValue());
  VSS_CHECK(reference.hasValue());
  VSS_CHECK(afterDenial.value().p_value == reference.value().p_value);

  for (const auto kind : {statistics::BootstrapKind::moving_block,
                          statistics::BootstrapKind::circular_block}) {
    probability::Rng blockRng(23U);
    const statistics::BootstrapPolicy policy{
        .kind = kind,
        .block_length = 2U,
        .draws = 127U,
        .confidence = 0.95,
        .interval = statistics::QuantileInterval::percentile,
        .invalid = statistics::InvalidDraw::reject};
    const auto block = changePointTest(values.view(), {2U, policy}, blockRng,
                                       ample);
    VSS_CHECK(block.hasValue());
    VSS_CHECK(block.value().p_value.has_value());
    VSS_CHECK(*block.value().p_value >= 1.0 / 128.0);
    VSS_CHECK(*block.value().p_value <= 1.0);
  }
}

} // namespace

int main() { // NOLINT(bugprone-exception-escape)
  cusumEmitsChronologicalAlarmsAndResetsBothDirections();
  cusumHandlesEmptyAndRejectsInvalidInputsAndLimits();
  permutationChangePointTestMatchesExactLevelShiftOracle();
  changePointTestHandlesConstantDataAndRejectsInvalidRequests();
  changePointTestPreflightsWorkStorageAndSupportsBlockDesigns();
  return 0;
}
