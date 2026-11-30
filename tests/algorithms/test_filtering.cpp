#include "Test.hpp"
#include "vss/math/Core.hpp"
#include "vss/math/linear/SolvePolicy.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <span>
#include <vss/math/Array.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/signal/Filtering.hpp>

namespace {
using namespace vss::math;
using namespace vss::math::signal;

constexpr Limits ample{.elements = 100'000U,
                       .bytes = std::size_t{8U} * 1024U * 1024U,
                       .evaluations = 0U};

void close(Scalar actual, Scalar expected, Scalar tolerance = 1.0e-13) {
  if (std::abs(actual - expected) > tolerance) {
    std::cerr << "expected " << expected << ", got " << actual << '\n';
    VSS_CHECK(false);
  }
}

Vector vector(std::span<const Scalar> values) { return Vector(values); }

SolvePolicy certificationPolicy(Scalar absolute = 1.0e-12,
                                Scalar relative = 1.0e-10) {
  SolvePolicy policy{};
  policy.iteration.abs = absolute;
  policy.iteration.rel = relative;
  policy.iteration.max_iterations = 16U;
  policy.iteration.max_evaluations = 0U;
  return policy;
}

void firImpulseAndSplitBlocksPreserveNewestFirstHistory() {
  const std::array<Scalar, 4U> input{1.0, 0.0, 0.0, 0.0};
  const std::array<Scalar, 2U> taps{0.5, 0.5};
  const std::array<Scalar, 1U> history{0.0};
  const auto whole = firFilter(vector(input).view(), vector(taps).view(),
                               vector(history).view(), ample);
  VSS_CHECK(whole && whole.value().rows.size() == input.size());
  close(whole.value().rows.at(0U), 0.5);
  close(whole.value().rows.at(1U), 0.5);
  close(whole.value().rows.at(2U), 0.0);
  close(whole.value().rows.at(3U), 0.0);
  VSS_CHECK(whole.value().fir_history.size() == 1U);
  VSS_CHECK(whole.value().fir_history.at(0U) == 0.0);
  VSS_CHECK(whole.value().iir_state.view().empty());

  const std::array<Scalar, 2U> firstInput{1.0, 0.0};
  const auto first = firFilter(vector(firstInput).view(), vector(taps).view(),
                               vector(history).view(), ample);
  VSS_CHECK(first);
  const std::array<Scalar, 2U> secondInput{0.0, 0.0};
  const auto second = firFilter(vector(secondInput).view(), vector(taps).view(),
                                first.value().fir_history.view(), ample);
  VSS_CHECK(second);
  close(first.value().rows.at(0U), whole.value().rows.at(0U));
  close(first.value().rows.at(1U), whole.value().rows.at(1U));
  close(second.value().rows.at(0U), whole.value().rows.at(2U));
  close(second.value().rows.at(1U), whole.value().rows.at(3U));
}

void firUsesCallerHistoryAndEmptyBlockPreservesIt() {
  const std::array<Scalar, 2U> taps{1.0, -1.0};
  const std::array<Scalar, 1U> history{2.0};
  const std::array<Scalar, 3U> input{3.0, 3.0, 4.0};
  const auto result = firFilter(vector(input).view(), vector(taps).view(),
                                vector(history).view(), ample);
  VSS_CHECK(result);
  close(result.value().rows.at(0U), 1.0);
  close(result.value().rows.at(1U), 0.0);
  close(result.value().rows.at(2U), 1.0);
  VSS_CHECK(result.value().fir_history.at(0U) == 4.0);

  const Vector empty;
  const auto unchanged = firFilter(empty.view(), vector(taps).view(),
                                   vector(history).view(), ample);
  VSS_CHECK(unchanged && unchanged.value().rows.empty());
  VSS_CHECK(unchanged.value().fir_history.at(0U) == history.front());
}

void firValidatesShapeFiniteInputsAndLimits() {
  const std::array<Scalar, 2U> taps{1.0, 1.0};
  const std::array<Scalar, 1U> history{0.0};
  const std::array<Scalar, 1U> input{1.0};
  const auto emptyTaps =
      firFilter(vector(input).view(), Vector{}.view(), Vector{}.view(), ample);
  const auto wrongHistory = firFilter(vector(input).view(), vector(taps).view(),
                                      Vector{}.view(), ample);
  VSS_CHECK(!emptyTaps &&
            emptyTaps.status().code() == ErrorCode::InsufficientSamples);
  VSS_CHECK(!wrongHistory &&
            wrongHistory.status().code() == ErrorCode::DimensionMismatch);
  const Vector badInput{
      std::array<Scalar, 1U>{std::numeric_limits<Scalar>::infinity()}};
  const auto nonfinite = firFilter(badInput.view(), vector(taps).view(),
                                   vector(history).view(), ample);
  VSS_CHECK(!nonfinite &&
            nonfinite.status().code() == ErrorCode::NonFiniteInput);
  const Vector badTap{
      std::array<Scalar, 2U>{std::numeric_limits<Scalar>::quiet_NaN(), 1.0}};
  const auto nonfiniteTap = firFilter(vector(input).view(), badTap.view(),
                                      vector(history).view(), ample);
  VSS_CHECK(!nonfiniteTap &&
            nonfiniteTap.status().code() == ErrorCode::NonFiniteInput);
  const Vector hugeTap{std::array<Scalar, 1U>{2.0}};
  const Vector hugeInput{
      std::array<Scalar, 1U>{std::numeric_limits<Scalar>::max()}};
  const auto overflow =
      firFilter(hugeInput.view(), hugeTap.view(), Vector{}.view(), ample);
  VSS_CHECK(!overflow &&
            overflow.status().code() == ErrorCode::NonFiniteResult);
  const auto limited = firFilter(
      vector(input).view(), vector(taps).view(), vector(history).view(),
      Limits{.elements = 1U, .bytes = 1U, .evaluations = 0U});
  VSS_CHECK(!limited && limited.status().code() == ErrorCode::ResourceLimit);
  const std::array<SOS, 1U> section{
      {{.b0 = 1.0, .b1 = 0.0, .b2 = 0.0, .a1 = 0.0, .a2 = 0.0}}};
  const std::array<SOSState, 1U> sectionState{{{.z1 = 0.0, .z2 = 0.0}}};
  const auto stateLimited = iirFilterSOS(
      Vector{}.view(), section, sectionState, certificationPolicy(),
      Limits{.elements = 1U, .bytes = 1024U, .evaluations = 0U});
  VSS_CHECK(!stateLimited &&
            stateLimited.status().code() == ErrorCode::ResourceLimit);
}

void iirImpulseAndSplitBlocksPreserveSectionState() {
  const std::array<SOS, 1U> sections{
      {{.b0 = 1.0, .b1 = 0.0, .b2 = 0.0, .a1 = -0.5, .a2 = 0.0}}};
  const std::array<SOSState, 1U> initial{{{.z1 = 0.0, .z2 = 0.0}}};
  const std::array<Scalar, 4U> input{1.0, 0.0, 0.0, 0.0};
  const auto whole = iirFilterSOS(vector(input).view(), sections, initial,
                                  certificationPolicy(), ample);
  VSS_CHECK(whole && whole.value().rows.size() == input.size());
  for (Index i = 0U; i < input.size(); ++i) {
    close(whole.value().rows.at(i), std::ldexp(1.0, -static_cast<int>(i)));
  }
  VSS_CHECK(whole.value().fir_history.empty());
  VSS_CHECK(whole.value().iir_state.view().size() == 1U);
  close(whole.value().iir_state.view().front().z1, 0.0625);
  close(whole.value().iir_state.view().front().z2, 0.0);

  const std::array<Scalar, 2U> firstInput{1.0, 0.0};
  const auto first = iirFilterSOS(vector(firstInput).view(), sections, initial,
                                  certificationPolicy(), ample);
  VSS_CHECK(first);
  const std::array<Scalar, 2U> secondInput{0.0, 0.0};
  const auto second = iirFilterSOS(vector(secondInput).view(), sections,
                                   first.value().iir_state.view(),
                                   certificationPolicy(), ample);
  VSS_CHECK(second);
  for (Index i = 0U; i < 2U; ++i) {
    close(first.value().rows.at(i), whole.value().rows.at(i));
    close(second.value().rows.at(i), whole.value().rows.at(i + 2U));
  }
}

void iirNearUnitPoleCertifiesEveryOutputAndFinalState() {
  constexpr Index extent = 4096U;
  const Scalar pole = 1.0 - std::ldexp(1.0, -20);
  const std::array<SOS, 1U> sections{
      {{.b0 = 1.0, .b1 = 0.0, .b2 = 0.0, .a1 = -pole, .a2 = 0.0}}};
  const std::array<SOSState, 1U> initial{{{.z1 = 0.0, .z2 = 0.0}}};
  std::array<Scalar, extent> input{};
  input.front() = 1.0;
  const auto result = iirFilterSOS(vector(input).view(), sections, initial,
                                   certificationPolicy(), ample);
  VSS_CHECK(result && result.value().rows.size() == extent);
  for (Index i = 0U; i < extent; ++i) {
    const Scalar reference = std::pow(pole, static_cast<Scalar>(i));
    const Scalar allowed = 1.0e-12 + (1.0e-10 * std::abs(reference));
    VSS_CHECK(std::abs(result.value().rows.at(i) - reference) <= allowed);
  }
  const Scalar finalState = std::pow(pole, static_cast<Scalar>(extent));
  const Scalar allowed = 1.0e-12 + (1.0e-10 * std::abs(finalState));
  VSS_CHECK(std::abs(result.value().iir_state.view().front().z1 - finalState) <=
            allowed);
}

void iirCascadeAppliesSectionsInCallerOrder() {
  const std::array<SOS, 2U> sections{
      {{.b0 = 1.0, .b1 = 0.0, .b2 = 0.0, .a1 = -0.5, .a2 = 0.0},
       {.b0 = 1.0, .b1 = 0.0, .b2 = 0.0, .a1 = -0.5, .a2 = 0.0}}};
  const std::array<SOSState, 2U> initial{
      {{.z1 = 0.0, .z2 = 0.0}, {.z1 = 0.0, .z2 = 0.0}}};
  const std::array<Scalar, 5U> input{1.0, 0.0, 0.0, 0.0, 0.0};
  const auto result = iirFilterSOS(vector(input).view(), sections, initial,
                                   certificationPolicy(), ample);
  const std::array<Scalar, 5U> expected{1.0, 1.0, 0.75, 0.5, 0.3125};
  VSS_CHECK(result &&
            result.value().iir_state.view().size() == sections.size());
  for (Index i = 0U; i < expected.size(); ++i) {
    close(result.value().rows.at(i), expected.at(i));
  }
}

void iirRejectsUnstableMarginalAndMalformedSystems() {
  const std::array<Scalar, 1U> input{1.0};
  const std::array<SOSState, 1U> state{{{.z1 = 0.0, .z2 = 0.0}}};
  const std::array<SOS, 1U> unstable{
      {{.b0 = 1.0, .b1 = 0.0, .b2 = 0.0, .a1 = -2.0, .a2 = 0.0}}};
  const std::array<SOS, 1U> marginal{
      {{.b0 = 1.0, .b1 = 0.0, .b2 = 0.0, .a1 = -1.0, .a2 = 0.0}}};
  const auto invalidPole = iirFilterSOS(vector(input).view(), unstable, state,
                                        certificationPolicy(), ample);
  const auto boundaryPole = iirFilterSOS(vector(input).view(), marginal, state,
                                         certificationPolicy(), ample);
  const auto wrongState =
      iirFilterSOS(vector(input).view(), unstable, std::span<const SOSState>{},
                   certificationPolicy(), ample);
  VSS_CHECK(!invalidPole &&
            invalidPole.status().code() == ErrorCode::InvalidDomain);
  VSS_CHECK(!boundaryPole &&
            boundaryPole.status().code() == ErrorCode::InvalidDomain);
  VSS_CHECK(!wrongState &&
            wrongState.status().code() == ErrorCode::DimensionMismatch);
  const auto invalidTolerance = iirFilterSOS(
      vector(input).view(), std::span<const SOS>{}, std::span<const SOSState>{},
      certificationPolicy(0.0, 0.0), ample);
  VSS_CHECK(!invalidTolerance &&
            invalidTolerance.status().code() == ErrorCode::InvalidTolerance);
  const std::array<SOS, 1U> badCoefficient{
      {{.b0 = std::numeric_limits<Scalar>::quiet_NaN(),
        .b1 = 0.0,
        .b2 = 0.0,
        .a1 = 0.0,
        .a2 = 0.0}}};
  const auto nonfiniteCoefficient =
      iirFilterSOS(vector(input).view(), badCoefficient, state,
                   certificationPolicy(), ample);
  VSS_CHECK(!nonfiniteCoefficient &&
            nonfiniteCoefficient.status().code() == ErrorCode::NonFiniteInput);
}

void iirSchurTestUsesExactSignsNearTheUnitCircle() {
  const std::array<Scalar, 1U> input{0.0};
  const std::array<SOSState, 1U> state{{{.z1 = 0.0, .z2 = 0.0}}};
  // In exact arithmetic 1 + (-1) + 2^-55 is positive; evaluating the
  // alternative grouping 1 + (-1 + 2^-55) in binary64 rounds to zero.
  const Scalar margin = std::ldexp(1.0, -55);
  const std::array<SOS, 1U> closeStable{
      {{.b0 = 0.0, .b1 = 0.0, .b2 = 0.0, .a1 = -1.0, .a2 = margin}}};
  const std::array<SOS, 1U> closeUnstable{
      {{.b0 = 0.0, .b1 = 0.0, .b2 = 0.0, .a1 = -1.0, .a2 = -margin}}};
  const auto stable = iirFilterSOS(vector(input).view(), closeStable, state,
                                   certificationPolicy(), ample);
  const auto unstable = iirFilterSOS(vector(input).view(), closeUnstable, state,
                                     certificationPolicy(), ample);
  VSS_CHECK(stable);
  VSS_CHECK(!unstable && unstable.status().code() == ErrorCode::InvalidDomain);
}

void iirEmptyCascadeIsIdentityAndFailuresAreAtomic() {
  const std::array<Scalar, 3U> input{1.0, -2.0, 3.0};
  const auto identity =
      iirFilterSOS(vector(input).view(), std::span<const SOS>{},
                   std::span<const SOSState>{}, certificationPolicy(), ample);
  VSS_CHECK(identity && identity.value().rows.size() == input.size());
  for (Index i = 0U; i < input.size(); ++i) {
    VSS_CHECK(identity.value().rows.at(i) == input.at(i));
  }
  const auto limited =
      iirFilterSOS(vector(input).view(), std::span<const SOS>{},
                   std::span<const SOSState>{}, certificationPolicy(),
                   Limits{.elements = 1U, .bytes = 1U, .evaluations = 0U});
  VSS_CHECK(!limited && limited.status().code() == ErrorCode::ResourceLimit);
  const std::array<SOS, 1U> gain{{{.b0 = std::numeric_limits<Scalar>::max(),
                                   .b1 = 0.0,
                                   .b2 = 0.0,
                                   .a1 = 0.0,
                                   .a2 = 0.0}}};
  const std::array<SOSState, 1U> state{{{.z1 = 0.0, .z2 = 0.0}}};
  const std::array<Scalar, 1U> huge{{std::numeric_limits<Scalar>::max()}};
  const auto overflow = iirFilterSOS(vector(huge).view(), gain, state,
                                     certificationPolicy(), ample);
  VSS_CHECK(!overflow &&
            overflow.status().code() == ErrorCode::NonFiniteResult);
  const std::array<Scalar, 1U> nonfinite{
      {std::numeric_limits<Scalar>::quiet_NaN()}};
  const auto badInput =
      iirFilterSOS(vector(nonfinite).view(), std::span<const SOS>{},
                   std::span<const SOSState>{}, certificationPolicy(), ample);
  VSS_CHECK(!badInput && badInput.status().code() == ErrorCode::NonFiniteInput);
}

} // namespace

int main() {
  firImpulseAndSplitBlocksPreserveNewestFirstHistory();
  firUsesCallerHistoryAndEmptyBlockPreservesIt();
  firValidatesShapeFiniteInputsAndLimits();
  iirImpulseAndSplitBlocksPreserveSectionState();
  iirCascadeAppliesSectionsInCallerOrder();
  iirNearUnitPoleCertifiesEveryOutputAndFinalState();
  iirRejectsUnstableMarginalAndMalformedSystems();
  iirSchurTestUsesExactSignsNearTheUnitCircle();
  iirEmptyCascadeIsIdentityAndFailuresAreAtomic();
}
