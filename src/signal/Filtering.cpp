#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <utility>
#include <vector>
#include <vss/math/Array.hpp>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/VectorView.hpp>
#include <vss/math/linear/SolvePolicy.hpp>
#include <vss/math/signal/Filtering.hpp>

namespace vss::math::signal {

namespace {

using Limbs = std::array<std::uint64_t, 34U>;
static_assert(sizeof(Scalar) == sizeof(std::uint64_t));
static_assert(std::numeric_limits<Scalar>::is_iec559);

struct ExactSum final {
  Limbs positive{};
  Limbs negative{};
};

void addWord(Limbs& value, std::size_t index, std::uint64_t word) noexcept {
  if (index >= value.size()) {
    return;
  }
  bool active = false;
  for (std::uint64_t& current : value) {
    if (!active) {
      if (index != 0U) {
        --index;
        continue;
      }
      active = true;
    }
    if (word == 0U) {
      break;
    }
    const std::uint64_t before = current;
    current += word;
    word = current < before ? 1U : 0U;
  }
}

void addExact(ExactSum& sum, Scalar value, bool negate = false) noexcept {
  const auto bits = std::bit_cast<std::uint64_t>(value);
  const bool negative = ((bits >> 63U) != 0U) != negate;
  const std::uint64_t exponent = (bits >> 52U) & 0x7ffU;
  std::uint64_t significand = bits & ((std::uint64_t{1U} << 52U) - 1U);
  std::size_t shift = 0U;
  if (exponent != 0U) {
    significand |= std::uint64_t{1U} << 52U;
    shift = static_cast<std::size_t>(exponent - 1U);
  }
  if (significand == 0U) {
    return;
  }
  Limbs& target = negative ? sum.negative : sum.positive;
  const std::size_t limb = shift / 64U;
  const auto bit = static_cast<unsigned>(shift % 64U);
  addWord(target, limb, significand << bit);
  if (bit != 0U) {
    addWord(target, limb + 1U, significand >> (64U - bit));
  }
}

int compare(const Limbs& left, const Limbs& right) noexcept {
  auto leftWord = left.rbegin();
  auto rightWord = right.rbegin();
  for (; leftWord != left.rend(); ++leftWord, ++rightWord) {
    if (*leftWord != *rightWord) {
      return *leftWord < *rightWord ? -1 : 1;
    }
  }
  return 0;
}

int exactSign(Scalar first, Scalar second, Scalar third = 0.0,
              bool subtractSecond = false,
              bool subtractThird = false) noexcept {
  ExactSum sum{};
  addExact(sum, first);
  addExact(sum, second, subtractSecond);
  addExact(sum, third, subtractThird);
  return compare(sum.positive, sum.negative);
}

struct Enclosure final {
  Scalar lower{};
  Scalar upper{};
};

Scalar down(Scalar value) noexcept {
  return std::nextafter(value, -std::numeric_limits<Scalar>::infinity());
}

Scalar up(Scalar value) noexcept {
  return std::nextafter(value, std::numeric_limits<Scalar>::infinity());
}

Enclosure add(Enclosure left, Enclosure right) noexcept {
  return {.lower = down(left.lower + right.lower),
          .upper = up(left.upper + right.upper)};
}

Enclosure multiply(Enclosure value, Scalar coefficient) noexcept {
  const Scalar first = value.lower * coefficient;
  const Scalar second = value.upper * coefficient;
  if (coefficient >= 0.0) {
    return {.lower = down(first), .upper = up(second)};
  }
  return {.lower = down(second), .upper = up(first)};
}

bool finite(Scalar value) noexcept { return std::isfinite(value); }

bool fits(std::size_t elements, std::size_t bytes, Limits limits) noexcept {
  return elements <= limits.elements && bytes <= limits.bytes;
}

bool addSize(std::size_t& total, std::size_t value) noexcept {
  if (value > std::numeric_limits<std::size_t>::max() - total) {
    return false;
  }
  total += value;
  return true;
}

bool multiplySize(std::size_t first, std::size_t second,
                  std::size_t& result) noexcept {
  if (first != 0U && second > std::numeric_limits<std::size_t>::max() / first) {
    return false;
  }
  result = first * second;
  return true;
}

Result<FilterRun> failure(ErrorCode code, const char* message) {
  return Result<FilterRun>::failure(code, message);
}

bool finite(Enclosure value) noexcept {
  return finite(value.lower) && finite(value.upper) &&
         value.lower <= value.upper;
}

bool certified(Scalar approximation, Enclosure reference,
               const SolvePolicy& policy) noexcept {
  const long double error = std::max(
      std::abs(static_cast<long double>(approximation) - reference.lower),
      std::abs(static_cast<long double>(reference.upper) - approximation));
  const long double lowerMagnitude =
      reference.lower <= 0.0 && reference.upper >= 0.0
          ? 0.0L
          : std::min(std::abs(static_cast<long double>(reference.lower)),
                     std::abs(static_cast<long double>(reference.upper)));
  const long double allowed =
      static_cast<long double>(policy.iteration.abs) +
      (static_cast<long double>(policy.iteration.rel) * lowerMagnitude);
  return error <= allowed;
}

} // namespace

Result<FilterRun> firFilter(ConstVectorView samples, ConstVectorView taps,
                            ConstVectorView history, Limits limits) {
  if (taps.empty()) {
    return failure(ErrorCode::InsufficientSamples, "FIR taps are empty");
  }
  if (history.size() != taps.size() - 1U) {
    return failure(ErrorCode::DimensionMismatch,
                   "FIR history must contain taps minus one values");
  }
  for (Index i = 0U; i < samples.size(); ++i) {
    const Scalar value = samples.at(i);
    if (!finite(value)) {
      return failure(ErrorCode::NonFiniteInput, "FIR samples must be finite");
    }
  }
  for (Index i = 0U; i < taps.size(); ++i) {
    const Scalar value = taps.at(i);
    if (!finite(value)) {
      return failure(ErrorCode::NonFiniteInput, "FIR taps must be finite");
    }
  }
  for (Index i = 0U; i < history.size(); ++i) {
    const Scalar value = history.at(i);
    if (!finite(value)) {
      return failure(ErrorCode::NonFiniteInput, "FIR history must be finite");
    }
  }

  std::size_t outputElements = 0U;
  std::size_t outputBytes = 0U;
  if (!addSize(outputElements, samples.size()) ||
      !addSize(outputElements, history.size()) ||
      !multiplySize(samples.size(), sizeof(Scalar), outputBytes)) {
    return failure(ErrorCode::SizeOverflow, "FIR output size overflows");
  }
  std::size_t historyBytes = 0U;
  if (!multiplySize(history.size(), sizeof(Scalar), historyBytes) ||
      !addSize(outputBytes, historyBytes)) {
    return failure(ErrorCode::SizeOverflow, "FIR output bytes overflow");
  }
  if (!fits(outputElements, outputBytes, limits)) {
    return failure(ErrorCode::ResourceLimit,
                   "FIR output and history exceed configured limits");
  }

  Vector output(samples.size());
  const long double unitRoundoff =
      static_cast<long double>(std::numeric_limits<Scalar>::epsilon()) / 2.0L;
  const auto tiny =
      static_cast<long double>(std::numeric_limits<Scalar>::denorm_min());
  for (Index row = 0U; row < samples.size(); ++row) {
    long double sum = 0.0L;
    long double compensation = 0.0L;
    long double magnitude = 0.0L;
    Enclosure reference{.lower = 0.0, .upper = 0.0};
    for (Index lag = 0U; lag < taps.size(); ++lag) {
      const Scalar value =
          lag <= row ? samples.at(row - lag) : history.at(lag - row - 1U);
      const Scalar tap = taps.at(lag);
      const long double product = static_cast<long double>(value) * tap;
      const long double adjusted = product - compensation;
      const long double next = sum + adjusted;
      compensation = (next - sum) - adjusted;
      sum = next;
      magnitude += std::abs(product);
      reference = add(reference,
                      multiply(Enclosure{.lower = value, .upper = value}, tap));
    }
    const auto rounded = static_cast<Scalar>(sum);
    if (!finite(rounded)) {
      return failure(ErrorCode::NonFiniteResult,
                     "FIR output is not representable");
    }
    const long double error =
        std::max(std::abs(static_cast<long double>(rounded) - reference.lower),
                 std::abs(static_cast<long double>(reference.upper) - rounded));
    const long double operations =
        (static_cast<long double>(taps.size()) * 4.0L) + 2.0L;
    const long double permitted =
        (16.0L * unitRoundoff * magnitude) + (operations * tiny);
    if (error > permitted) {
      return failure(ErrorCode::NoConvergence,
                     "FIR dot product failed its error certificate");
    }
    output.at(row) = rounded;
  }

  Vector nextHistory(history.size());
  for (Index i = 0U; i < history.size(); ++i) {
    nextHistory.at(i) = i < samples.size() ? samples.at(samples.size() - i - 1U)
                                           : history.at(i - samples.size());
  }
  FilterRun run{.rows = std::move(output),
                .fir_history = std::move(nextHistory),
                .iir_state = Array<SOSState>{}};
  return Result<FilterRun>::success(std::move(run));
}

Result<FilterRun> iirFilterSOS(ConstVectorView samples,
                               std::span<const SOS> sections,
                               std::span<const SOSState> state,
                               SolvePolicy policy, Limits limits) {
  if (state.size() != sections.size()) {
    return failure(ErrorCode::DimensionMismatch,
                   "IIR state must contain one entry per SOS");
  }
  if (!finite(policy.iteration.abs) || !finite(policy.iteration.rel) ||
      policy.iteration.abs < 0.0 || policy.iteration.rel < 0.0 ||
      (policy.iteration.abs == 0.0 && policy.iteration.rel == 0.0)) {
    return failure(ErrorCode::InvalidTolerance,
                   "IIR certification tolerances must be finite and positive");
  }
  for (Index i = 0U; i < samples.size(); ++i) {
    const Scalar value = samples.at(i);
    if (!finite(value)) {
      return failure(ErrorCode::NonFiniteInput, "IIR samples must be finite");
    }
  }
  std::size_t stateBytes = 0U;
  std::size_t enclosureBytes = 0U;
  std::size_t outputBytes = 0U;
  std::size_t elements = 0U;
  std::size_t bytes = 0U;
  std::size_t liveStateBytes = 0U;
  std::size_t stateElements = 0U;
  if (!multiplySize(sections.size(), sizeof(SOSState), stateBytes) ||
      !multiplySize(sections.size(), 2U * sizeof(Enclosure), enclosureBytes) ||
      !multiplySize(samples.size(), sizeof(Scalar), outputBytes) ||
      !multiplySize(stateBytes, 2U, liveStateBytes) ||
      !multiplySize(sections.size(), 2U, stateElements) ||
      !addSize(elements, samples.size()) || !addSize(elements, stateElements) ||
      !addSize(bytes, liveStateBytes) || !addSize(bytes, enclosureBytes) ||
      !addSize(bytes, outputBytes)) {
    return failure(ErrorCode::SizeOverflow, "IIR workspace size overflows");
  }
  if (!fits(elements, bytes, limits)) {
    return failure(ErrorCode::ResourceLimit,
                   "IIR output and bounded state workspace exceed limits");
  }

  for (const SOS& section : sections) {
    if (!finite(section.b0) || !finite(section.b1) || !finite(section.b2) ||
        !finite(section.a1) || !finite(section.a2)) {
      return failure(ErrorCode::NonFiniteInput,
                     "IIR section coefficients must be finite");
    }
    if (exactSign(1.0, section.a1, section.a2) <= 0 ||
        exactSign(1.0, section.a1, section.a2, true) <= 0 ||
        exactSign(1.0, section.a2, 0.0, true) <= 0) {
      return failure(ErrorCode::InvalidDomain,
                     "IIR section does not satisfy strict Schur stability");
    }
  }
  for (const SOSState& item : state) {
    if (!finite(item.z1) || !finite(item.z2)) {
      return failure(ErrorCode::NonFiniteInput, "IIR state must be finite");
    }
  }

  Vector output(samples.size());
  std::vector<Enclosure> z1(sections.size());
  std::vector<Enclosure> z2(sections.size());
  std::vector<SOSState> nextState(state.begin(), state.end());
  for (Index i = 0U; i < state.size(); ++i) {
    z1[i] = {.lower = state[i].z1, .upper = state[i].z1};
    z2[i] = {.lower = state[i].z2, .upper = state[i].z2};
  }
  for (Index row = 0U; row < samples.size(); ++row) {
    Scalar value = samples.at(row);
    Enclosure exactValue{.lower = value, .upper = value};
    for (Index index = 0U; index < sections.size(); ++index) {
      const SOS& section = sections[index];
      const Scalar y = (section.b0 * value) + nextState[index].z1;
      const Scalar nextZ1 =
          (section.b1 * value) - (section.a1 * y) + nextState[index].z2;
      const Scalar nextZ2 = (section.b2 * value) - (section.a2 * y);
      Enclosure const yBounds =
          add(multiply(exactValue, section.b0), z1[index]);
      Enclosure const nextZ1Bounds = add(
          add(multiply(exactValue, section.b1), multiply(yBounds, -section.a1)),
          z2[index]);
      Enclosure const nextZ2Bounds =
          add(multiply(exactValue, section.b2), multiply(yBounds, -section.a2));
      if (!finite(y) || !finite(nextZ1) || !finite(nextZ2)) {
        return failure(ErrorCode::NonFiniteResult,
                       "IIR recurrence produced a non-finite value");
      }
      if (!finite(yBounds) || !finite(nextZ1Bounds) || !finite(nextZ2Bounds) ||
          !certified(y, yBounds, policy) ||
          !certified(nextZ1, nextZ1Bounds, policy) ||
          !certified(nextZ2, nextZ2Bounds, policy)) {
        return failure(ErrorCode::NoConvergence,
                       "IIR finite-block accuracy could not be certified");
      }
      value = y;
      exactValue = yBounds;
      z1[index] = nextZ1Bounds;
      z2[index] = nextZ2Bounds;
      nextState[index] = SOSState{.z1 = nextZ1, .z2 = nextZ2};
    }
    output.at(row) = value;
  }
  auto ownedState = Array<SOSState>::copy(nextState, limits);
  if (!ownedState) {
    return failure(ownedState.status().code(), "IIR state exceeds limits");
  }
  FilterRun run{.rows = std::move(output),
                .fir_history = Vector{},
                .iir_state = std::move(ownedState).value()};
  return Result<FilterRun>::success(std::move(run));
}

} // namespace vss::math::signal
