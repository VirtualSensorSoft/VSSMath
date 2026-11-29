#include "Test.hpp"
#include "vss/math/signal/TimeFrequency.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numbers>
#include <utility>
#include <vector>
#include <vss/math/Array.hpp>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/signal/Wavelet.hpp>

namespace {

using vss::math::Array;
using vss::math::ErrorCode;
using vss::math::Extent;
using vss::math::Index;
using vss::math::Limits;
using vss::math::Scalar;
using vss::math::Vector;
using vss::math::signal::Extension;
using vss::math::signal::WaveletBands;
using vss::math::signal::WaveletKind;
using vss::math::signal::WaveletSpec;

constexpr Limits ample{.elements = 1'000'000U,
                       .bytes = static_cast<std::size_t>(64U) * 1024U * 1024U,
                       .evaluations =
                           std::numeric_limits<std::uint64_t>::max()};

void close(Scalar actual, Scalar expected, Scalar tolerance = 2.0e-12) {
  if (std::abs(actual - expected) > tolerance) {
    std::cerr << "expected " << expected << ", got " << actual << '\n';
    VSS_CHECK(false);
  }
}

template <class Enum> Enum invalidEnumValue() {
  volatile const std::uint8_t rawValue = 255U;
  // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange): exercises
  // the public invalid-enumerator error contract.
  return static_cast<Enum>(rawValue);
}

std::array<std::vector<Scalar>, 2U> analysisRows(Extent extent,
                                                 WaveletKind kind) {
  const Scalar rootTwo = std::numbers::sqrt2;
  std::vector<Scalar> low;
  if (kind == WaveletKind::haar) {
    low = {1.0 / rootTwo, 1.0 / rootTwo};
  } else {
    const Scalar rootThree = std::numbers::sqrt3;
    low = {(1.0 + rootThree) / (4.0 * rootTwo),
           (3.0 + rootThree) / (4.0 * rootTwo),
           (3.0 - rootThree) / (4.0 * rootTwo),
           (1.0 - rootThree) / (4.0 * rootTwo)};
  }
  std::vector<Scalar> high(low.size());
  for (Extent k = 0U; k < low.size(); ++k) {
    high[k] = (k % 2U == 0U ? 1.0 : -1.0) * low[low.size() - 1U - k];
  }

  const Extent rows = extent;
  std::array<std::vector<Scalar>, 2U> result{
      std::vector<Scalar>(rows * rows, 0.0),
      std::vector<Scalar>(rows * rows, 0.0)};
  const Extent half = extent / 2U;
  for (Extent j = 0U; j < half; ++j) {
    for (Extent k = 0U; k < low.size(); ++k) {
      const Extent column = (2U * j + k) % extent;
      result[0U][(j * extent) + column] += low[k];
      result[1U][(j * extent) + column] += high[k];
    }
  }
  return result;
}

void cyclicOperatorIsOrthogonal(WaveletKind kind, Extent extent) {
  const auto bank = analysisRows(extent, kind);
  const Extent half = extent / 2U;
  for (Extent left = 0U; left < extent; ++left) {
    for (Extent right = 0U; right < extent; ++right) {
      Scalar innerProduct = 0.0;
      for (Extent column = 0U; column < extent; ++column) {
        const auto coefficient = [&](Extent row, Extent index) {
          const Extent band = row < half ? 0U : 1U;
          return bank.at(band).at(((row % half) * extent) + index);
        };
        innerProduct += coefficient(left, column) * coefficient(right, column);
      }
      close(innerProduct, left == right ? 1.0 : 0.0, 4.0e-14);
    }
  }
}

struct ReferenceBands final {
  std::vector<Scalar> approximation;
  std::vector<std::vector<Scalar>> details;
  std::vector<Extent> inputLengths;
};

ReferenceBands referenceDwt(const Vector& input, const WaveletSpec& spec) {
  ReferenceBands output;
  std::vector<Scalar> current(input.size());
  for (Extent i = 0U; i < input.size(); ++i) {
    current[i] = input.at(i);
  }
  const Extent filterLength = spec.kind == WaveletKind::haar ? 2U : 4U;
  for (Index level = 0U; level < spec.levels; ++level) {
    output.inputLengths.push_back(current.size());
    std::vector<Scalar> extended = current;
    if (extended.size() % 2U != 0U) {
      extended.push_back(spec.extension == Extension::periodic
                             ? current.front()
                             : current.back());
    }
    const Extent extent = extended.size();
    const auto bank = analysisRows(extent, spec.kind);
    const auto& low =
        spec.kind == WaveletKind::haar
            ? std::vector<Scalar>{1.0 / std::numbers::sqrt2,
                                  1.0 / std::numbers::sqrt2}
            : std::vector<Scalar>{
                  (1.0 + std::numbers::sqrt3) / (4.0 * std::numbers::sqrt2),
                  (3.0 + std::numbers::sqrt3) / (4.0 * std::numbers::sqrt2),
                  (3.0 - std::numbers::sqrt3) / (4.0 * std::numbers::sqrt2),
                  (1.0 - std::numbers::sqrt3) / (4.0 * std::numbers::sqrt2)};
    const Extent half = extent / 2U;
    std::vector<Scalar> approximation(half, 0.0);
    std::vector<Scalar> detail(half, 0.0);
    for (Extent j = 0U; j < half; ++j) {
      for (Extent column = 0U; column < extent; ++column) {
        approximation[j] += bank[0U][(j * extent) + column] * extended[column];
        detail[j] += bank[1U][(j * extent) + column] * extended[column];
      }
    }
    output.details.push_back(std::move(detail));
    current = std::move(approximation);
    VSS_CHECK(current.size() >= filterLength || level + 1U == spec.levels);
  }
  output.approximation = std::move(current);
  return output;
}

std::vector<Scalar> referenceIdwt(const WaveletBands& bands) {
  std::vector<Scalar> current(bands.approximation.size());
  for (Extent i = 0U; i < current.size(); ++i) {
    current[i] = bands.approximation.at(i);
  }
  for (Extent reverse = bands.spec.levels; reverse > 0U; --reverse) {
    const Extent level = reverse - 1U;
    const Extent n = bands.input_lengths.view()[level];
    const Extent extent = n + (n % 2U);
    const auto bank = analysisRows(extent, bands.spec.kind);
    const auto detail = bands.details.view()[level].view();
    std::vector<Scalar> coefficients(extent, 0.0);
    for (Extent j = 0U; j < current.size(); ++j) {
      coefficients[j] = current[j];
      coefficients[current.size() + j] = detail.at(j);
    }
    std::vector<Scalar> reconstructed(extent, 0.0);
    for (Extent sample = 0U; sample < extent; ++sample) {
      for (Extent row = 0U; row < extent / 2U; ++row) {
        reconstructed[sample] +=
            bank[0U][(row * extent) + sample] * coefficients[row];
        reconstructed[sample] += bank[1U][(row * extent) + sample] *
                                 coefficients[(extent / 2U) + row];
      }
    }
    reconstructed.resize(n);
    current = std::move(reconstructed);
  }
  return current;
}

void haarCoefficientsAndZeroLevelRoundTrip() {
  const Vector pair{std::array<Scalar, 2U>{1.0, 1.0}};
  const WaveletSpec oneLevel{.kind = WaveletKind::haar,
                             .extension = Extension::periodic,
                             .levels = 1U};
  const auto bands = vss::math::signal::dwt(pair.view(), oneLevel, ample);
  VSS_CHECK(bands.hasValue());
  if (!bands) {
    return;
  }
  close(bands.value().approximation.at(0U), std::numbers::sqrt2);
  close(bands.value().details.view()[0U].at(0U), 0.0);
  const auto reconstructed = vss::math::signal::idwt(bands.value(), ample);
  VSS_CHECK(reconstructed.hasValue());
  if (reconstructed) {
    close(reconstructed.value().at(0U), 1.0);
    close(reconstructed.value().at(1U), 1.0);
  }

  const WaveletSpec noLevels{.kind = WaveletKind::haar,
                             .extension = Extension::symmetric,
                             .levels = 0U};
  const auto unchanged = vss::math::signal::dwt(pair.view(), noLevels, ample);
  VSS_CHECK(unchanged.hasValue());
  if (unchanged) {
    VSS_CHECK(unchanged.value().details.view().empty());
    VSS_CHECK(unchanged.value().input_lengths.view().empty());
    VSS_CHECK(unchanged.value().approximation.size() == pair.size());
    close(unchanged.value().approximation.at(1U), 1.0);
    const auto identity = vss::math::signal::idwt(unchanged.value(), ample);
    VSS_CHECK(identity.hasValue());
    if (identity) {
      close(identity.value().at(0U), 1.0);
      close(identity.value().at(1U), 1.0);
    }
  }
}

void db4CoefficientsMatchIndependentCyclicOperatorAndRoundTrip() {
  cyclicOperatorIsOrthogonal(WaveletKind::daubechies_four, 8U);
  const Vector input{std::array<Scalar, 7U>{0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0}};
  for (const auto extension : {Extension::periodic, Extension::symmetric}) {
    const WaveletSpec spec{.kind = WaveletKind::daubechies_four,
                           .extension = extension,
                           .levels = 2U};
    const auto actual = vss::math::signal::dwt(input.view(), spec, ample);
    VSS_CHECK(actual.hasValue());
    if (!actual) {
      continue;
    }
    const auto expected = referenceDwt(input, spec);
    const Scalar explicitDetail =
        (5.0 - 7.0 * std::numbers::sqrt3 +
         (extension == Extension::symmetric ? 6.0 * (std::numbers::sqrt3 - 3.0)
                                            : 0.0)) /
        (4.0 * std::numbers::sqrt2);
    close(actual.value().details.view()[0U].at(3U), explicitDetail);
    VSS_CHECK(actual.value().input_lengths.view().size() ==
              expected.inputLengths.size());
    VSS_CHECK(actual.value().details.view().size() == expected.details.size());
    for (Extent level = 0U; level < expected.details.size(); ++level) {
      VSS_CHECK(actual.value().input_lengths.view()[level] ==
                expected.inputLengths[level]);
      VSS_CHECK(actual.value().details.view()[level].size() ==
                expected.details[level].size());
      for (Extent i = 0U; i < expected.details[level].size(); ++i) {
        close(actual.value().details.view()[level].at(i),
              expected.details[level][i]);
      }
    }
    VSS_CHECK(actual.value().approximation.size() ==
              expected.approximation.size());
    for (Extent i = 0U; i < expected.approximation.size(); ++i) {
      close(actual.value().approximation.at(i), expected.approximation[i]);
    }

    const auto independentInverse = referenceIdwt(actual.value());
    const auto inverse = vss::math::signal::idwt(actual.value(), ample);
    VSS_CHECK(inverse.hasValue());
    if (inverse) {
      VSS_CHECK(independentInverse.size() == input.size());
      VSS_CHECK(inverse.value().size() == input.size());
      for (Extent i = 0U; i < input.size(); ++i) {
        close(independentInverse[i], input.at(i));
        close(inverse.value().at(i), input.at(i));
      }
    }
  }
}

void evenLengthExtensionsAgreeAndOddEdgesAreExplicit() {
  const Vector even{
      std::array<Scalar, 8U>{1.0, -2.0, 3.0, 4.0, -5.0, 6.0, 2.0, -1.0}};
  const auto periodic =
      vss::math::signal::dwt(even.view(),
                             {.kind = WaveletKind::daubechies_four,
                              .extension = Extension::periodic,
                              .levels = 1U},
                             ample);
  const auto symmetric =
      vss::math::signal::dwt(even.view(),
                             {.kind = WaveletKind::daubechies_four,
                              .extension = Extension::symmetric,
                              .levels = 1U},
                             ample);
  VSS_CHECK(periodic.hasValue() && symmetric.hasValue());
  if (periodic && symmetric) {
    for (Extent i = 0U; i < periodic.value().approximation.size(); ++i) {
      close(periodic.value().approximation.at(i),
            symmetric.value().approximation.at(i));
      close(periodic.value().details.view()[0U].at(i),
            symmetric.value().details.view()[0U].at(i));
    }
  }

  for (const Extent impulse : {0U, 6U}) {
    Vector edge(7U, 0.0);
    edge.at(impulse) = 1.0;
    for (const auto extension : {Extension::periodic, Extension::symmetric}) {
      const WaveletSpec spec{.kind = WaveletKind::daubechies_four,
                             .extension = extension,
                             .levels = 1U};
      const auto bands = vss::math::signal::dwt(edge.view(), spec, ample);
      VSS_CHECK(bands.hasValue());
      if (bands) {
        const auto expected = referenceDwt(edge, spec);
        for (Extent i = 0U; i < expected.details[0U].size(); ++i) {
          close(bands.value().details.view()[0U].at(i),
                expected.details[0U][i]);
        }
        const auto inverse = vss::math::signal::idwt(bands.value(), ample);
        VSS_CHECK(inverse.hasValue());
        if (inverse) {
          for (Extent i = 0U; i < edge.size(); ++i) {
            close(inverse.value().at(i), edge.at(i));
          }
        }
      }
    }
  }
}

void forwardRejectsUnsupportedInvalidAndUnrepresentableRequests() {
  const Vector input{
      std::array<Scalar, 8U>{1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0}};
  const Vector infinite{
      std::array<Scalar, 2U>{1.0, std::numeric_limits<Scalar>::infinity()}};
  const auto nonfinite =
      vss::math::signal::dwt(infinite.view(),
                             {.kind = WaveletKind::haar,
                              .extension = Extension::periodic,
                              .levels = 1U},
                             ample);
  VSS_CHECK(!nonfinite.hasValue());
  VSS_CHECK(nonfinite.status().code() == ErrorCode::NonFiniteInput);

  const auto wrongExtension = vss::math::signal::dwt(
      input.view(),
      {.kind = WaveletKind::haar, .extension = Extension::zero, .levels = 1U},
      ample);
  VSS_CHECK(!wrongExtension.hasValue());
  VSS_CHECK(wrongExtension.status().code() == ErrorCode::InvalidDomain);
  const auto wrongFamily =
      vss::math::signal::dwt(input.view(),
                             {.kind = invalidEnumValue<WaveletKind>(),
                              .extension = Extension::periodic,
                              .levels = 1U},
                             ample);
  VSS_CHECK(!wrongFamily.hasValue());
  VSS_CHECK(wrongFamily.status().code() == ErrorCode::InvalidDomain);
  const auto tooDeep = vss::math::signal::dwt(input.view(),
                                              {.kind = WaveletKind::haar,
                                               .extension = Extension::periodic,
                                               .levels = 4U},
                                              ample);
  VSS_CHECK(!tooDeep.hasValue());
  VSS_CHECK(tooDeep.status().code() == ErrorCode::InvalidDomain);
  const Vector tooShort{std::array<Scalar, 1U>{1.0}};
  const auto shortStage =
      vss::math::signal::dwt(tooShort.view(),
                             {.kind = WaveletKind::haar,
                              .extension = Extension::periodic,
                              .levels = 1U},
                             ample);
  VSS_CHECK(!shortStage.hasValue());
  VSS_CHECK(shortStage.status().code() == ErrorCode::InvalidDomain);
  const auto limited = vss::math::signal::dwt(
      input.view(),
      {.kind = WaveletKind::haar,
       .extension = Extension::periodic,
       .levels = 1U},
      Limits{.elements = 1U, .bytes = 1U, .evaluations = 1U});
  VSS_CHECK(!limited.hasValue());
  VSS_CHECK(limited.status().code() == ErrorCode::ResourceLimit);
  const auto elementLimited = vss::math::signal::dwt(
      input.view(),
      {.kind = WaveletKind::haar,
       .extension = Extension::periodic,
       .levels = 1U},
      Limits{.elements = 1U, .bytes = 4096U, .evaluations = 0U});
  VSS_CHECK(!elementLimited.hasValue());
  VSS_CHECK(elementLimited.status().code() == ErrorCode::ResourceLimit);
  const auto byteLimited = vss::math::signal::dwt(
      input.view(),
      {.kind = WaveletKind::haar,
       .extension = Extension::periodic,
       .levels = 1U},
      Limits{.elements = 64U, .bytes = 1U, .evaluations = 0U});
  VSS_CHECK(!byteLimited.hasValue());
  VSS_CHECK(byteLimited.status().code() == ErrorCode::ResourceLimit);

  const Scalar largest = std::numeric_limits<Scalar>::max();
  const Vector overflow{std::array<Scalar, 2U>{largest, largest}};
  const auto unrepresentable =
      vss::math::signal::dwt(overflow.view(),
                             {.kind = WaveletKind::haar,
                              .extension = Extension::periodic,
                              .levels = 1U},
                             ample);
  VSS_CHECK(!unrepresentable.hasValue());
  VSS_CHECK(unrepresentable.status().code() == ErrorCode::NonFiniteResult);
}

void inverseRejectsMalformedMetadataModesAndNonfiniteBands() {
  const Vector input{std::array<Scalar, 7U>{0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0}};
  const auto generated =
      vss::math::signal::dwt(input.view(),
                             {.kind = WaveletKind::daubechies_four,
                              .extension = Extension::periodic,
                              .levels = 2U},
                             ample);
  VSS_CHECK(generated.hasValue());
  if (!generated) {
    return;
  }
  auto wrongExtension = generated.value();
  wrongExtension.spec.extension = Extension::reject;
  const auto extensionError = vss::math::signal::idwt(wrongExtension, ample);
  VSS_CHECK(!extensionError.hasValue());
  VSS_CHECK(extensionError.status().code() == ErrorCode::InvalidDomain);

  auto wrongApproximation = generated.value();
  wrongApproximation.approximation = Vector(3U, 0.0);
  const auto extentError = vss::math::signal::idwt(wrongApproximation, ample);
  VSS_CHECK(!extentError.hasValue());
  VSS_CHECK(extentError.status().code() == ErrorCode::DimensionMismatch);

  auto nonfiniteBands = generated.value();
  nonfiniteBands.approximation.at(0U) = std::numeric_limits<Scalar>::infinity();
  const auto nonfiniteError = vss::math::signal::idwt(nonfiniteBands, ample);
  VSS_CHECK(!nonfiniteError.hasValue());
  VSS_CHECK(nonfiniteError.status().code() == ErrorCode::NonFiniteInput);

  auto wrongLevels = generated.value();
  wrongLevels.spec.levels = 1U;
  const auto levelError = vss::math::signal::idwt(wrongLevels, ample);
  VSS_CHECK(!levelError.hasValue());
  VSS_CHECK(levelError.status().code() == ErrorCode::DimensionMismatch);

  auto wrongDetailExtent = generated.value();
  const std::array<Vector, 2U> shortDetails{Vector(1U, 0.0), Vector(2U, 0.0)};
  const auto ownedDetails = Array<Vector>::copy(shortDetails, ample);
  VSS_CHECK(ownedDetails.hasValue());
  if (ownedDetails) {
    wrongDetailExtent.details = ownedDetails.value();
    const auto detailError = vss::math::signal::idwt(wrongDetailExtent, ample);
    VSS_CHECK(!detailError.hasValue());
    VSS_CHECK(detailError.status().code() == ErrorCode::DimensionMismatch);
  }

  auto wrongLengthChain = generated.value();
  const std::array<Extent, 2U> lengths{7U, 5U};
  const auto ownedLengths = Array<Extent>::copy(lengths, ample);
  VSS_CHECK(ownedLengths.hasValue());
  if (ownedLengths) {
    wrongLengthChain.input_lengths = ownedLengths.value();
    const auto chainError = vss::math::signal::idwt(wrongLengthChain, ample);
    VSS_CHECK(!chainError.hasValue());
    VSS_CHECK(chainError.status().code() == ErrorCode::DimensionMismatch);
  }

  const auto limited = vss::math::signal::idwt(
      generated.value(),
      Limits{.elements = 1U, .bytes = 1U, .evaluations = 1U});
  VSS_CHECK(!limited.hasValue());
  VSS_CHECK(limited.status().code() == ErrorCode::ResourceLimit);
  const auto elementLimited = vss::math::signal::idwt(
      generated.value(),
      Limits{.elements = 1U, .bytes = 4096U, .evaluations = 0U});
  VSS_CHECK(!elementLimited.hasValue());
  VSS_CHECK(elementLimited.status().code() == ErrorCode::ResourceLimit);
  const auto byteLimited = vss::math::signal::idwt(
      generated.value(),
      Limits{.elements = 64U, .bytes = 1U, .evaluations = 0U});
  VSS_CHECK(!byteLimited.hasValue());
  VSS_CHECK(byteLimited.status().code() == ErrorCode::ResourceLimit);

  const Vector pair{std::array<Scalar, 2U>{1.0, 1.0}};
  auto extreme = vss::math::signal::dwt(pair.view(),
                                        {.kind = WaveletKind::haar,
                                         .extension = Extension::periodic,
                                         .levels = 1U},
                                        ample);
  VSS_CHECK(extreme.hasValue());
  if (extreme) {
    extreme.value().approximation.at(0U) = std::numeric_limits<Scalar>::max();
    const std::array<Vector, 1U> extremeDetails{
        Vector{std::array<Scalar, 1U>{std::numeric_limits<Scalar>::max()}}};
    const auto copiedDetails = Array<Vector>::copy(extremeDetails, ample);
    VSS_CHECK(copiedDetails.hasValue());
    if (copiedDetails) {
      extreme.value().details = copiedDetails.value();
      const auto overflow = vss::math::signal::idwt(extreme.value(), ample);
      VSS_CHECK(!overflow.hasValue());
      VSS_CHECK(overflow.status().code() == ErrorCode::NonFiniteResult);
    }
  }
}

void zeroLevelPreservesAnEmptyInput() {
  const Vector empty;
  const auto bands = vss::math::signal::dwt(empty.view(),
                                            {.kind = WaveletKind::haar,
                                             .extension = Extension::periodic,
                                             .levels = 0U},
                                            ample);
  VSS_CHECK(bands.hasValue());
  if (bands) {
    VSS_CHECK(bands.value().approximation.empty());
    const auto inverse = vss::math::signal::idwt(bands.value(), ample);
    VSS_CHECK(inverse.hasValue());
    if (inverse) {
      VSS_CHECK(inverse.value().empty());
    }
  }
}

} // namespace

int main() { // NOLINT(bugprone-exception-escape): test failures use exit
  haarCoefficientsAndZeroLevelRoundTrip();
  db4CoefficientsMatchIndependentCyclicOperatorAndRoundTrip();
  evenLengthExtensionsAgreeAndOddEdgesAreExplicit();
  forwardRejectsUnsupportedInvalidAndUnrepresentableRequests();
  inverseRejectsMalformedMetadataModesAndNonfiniteBands();
  zeroLevelPreservesAnEmptyInput();
}
