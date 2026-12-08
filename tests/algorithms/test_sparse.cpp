#include "Test.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <span>
#include <vss/math/Array.hpp>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/linear/Sparse.hpp>

namespace {

using namespace vss::math;

Limits limits() {
  return {.elements = 4096U, .bytes = 262144U, .evaluations = 0U};
}

void coalescesDuplicatesAndDropsExactCancellation() {
  // VSS-MATH-TRACEABILITY: SP-01
  const std::array<linear::Triplet, 4U> entries{
      {{2U, 0U, 5.0}, {0U, 1U, 4.0}, {2U, 0U, -2.0}, {0U, 1U, -4.0}}};
  const auto result = linear::sparseCSRFromTriplets(3U, 2U, entries, limits());
  VSS_CHECK(result.hasValue());
  const auto offsets = result.value().row_offsets.view();
  const auto columns = result.value().columns_by_entry.view();
  const auto values = result.value().values.view();
  VSS_CHECK(offsets.size() == 4U && offsets[0U] == 0U && offsets[1U] == 0U &&
            offsets[2U] == 0U && offsets[3U] == 1U);
  VSS_CHECK(columns.size() == 1U && columns[0U] == 0U);
  VSS_CHECK(values.size() == 1U && values.at(0U) == 3.0);

  const Vector input(std::array<Scalar, 2U>{2.0, -1.0});
  const auto output = linear::apply(result.value(), input.view(), limits());
  VSS_CHECK(output.hasValue() && output.value().size() == 3U);
  VSS_CHECK(output.value().at(0U) == 0.0 && output.value().at(1U) == 0.0 &&
            output.value().at(2U) == 6.0);
}

void acceptsEmptyRowsAndZeroRowMatrices() {
  // VSS-MATH-TRACEABILITY: SP-02
  const std::array<linear::Triplet, 1U> entries{{{2U, 1U, 3.0}}};
  const auto sparse = linear::sparseCSRFromTriplets(4U, 2U, entries, limits());
  VSS_CHECK(sparse.hasValue());
  const Vector input(std::array<Scalar, 2U>{2.0, 2.0});
  const auto output = linear::apply(sparse.value(), input.view(), limits());
  VSS_CHECK(output.hasValue());
  VSS_CHECK(output.value().size() == 4U);
  VSS_CHECK(output.value().at(0U) == 0.0 && output.value().at(1U) == 0.0 &&
            output.value().at(2U) == 6.0 && output.value().at(3U) == 0.0);
  VSS_CHECK(!std::signbit(output.value().at(0U)) &&
            !std::signbit(output.value().at(1U)) &&
            !std::signbit(output.value().at(3U)));

  const auto empty = linear::sparseCSRFromTriplets(0U, 2U, {}, limits());
  VSS_CHECK(empty.hasValue());
  VSS_CHECK(empty.value().row_offsets.view().size() == 1U);
  const auto empty_result =
      linear::apply(empty.value(), input.view(), limits());
  VSS_CHECK(empty_result.hasValue() && empty_result.value().empty());
  const Vector nonfinite_input(
      std::array<Scalar, 2U>{1.0, std::numeric_limits<Scalar>::quiet_NaN()});
  const auto empty_nonfinite =
      linear::apply(empty.value(), nonfinite_input.view(), limits());
  VSS_CHECK(!empty_nonfinite.hasValue());
  VSS_CHECK(empty_nonfinite.status().code() == ErrorCode::NonFiniteInput);
}

void validatesCanonicalCSRBeforeApplying() {
  // VSS-MATH-TRACEABILITY: SP-03
  const std::array<Index, 2U> offsets{{0U, 1U}};
  const std::array<Index, 1U> columns{{0U}};
  const std::array<Scalar, 1U> stored_zero{{0.0}};
  const auto row_offsets = Array<Index>::copy(offsets, limits());
  const auto column_indices = Array<Index>::copy(columns, limits());
  const Vector values(stored_zero);
  VSS_CHECK(row_offsets.hasValue() && column_indices.hasValue());
  const linear::CSR malformed{1U, 1U, row_offsets.value(),
                              column_indices.value(), values};
  const Vector input(std::array<Scalar, 1U>{1.0});
  const auto result = linear::apply(malformed, input.view(), limits());
  VSS_CHECK(!result.hasValue());
  VSS_CHECK(result.status().code() == ErrorCode::InvalidDomain);

  const std::array<Index, 1U> short_offsets{{0U}};
  const auto short_offset_array = Array<Index>::copy(short_offsets, limits());
  VSS_CHECK(short_offset_array.hasValue());
  const linear::CSR wrong_offset_length{1U, 1U, short_offset_array.value(),
                                        column_indices.value(), values};
  const auto wrong_offsets =
      linear::apply(wrong_offset_length, input.view(), limits());
  VSS_CHECK(!wrong_offsets.hasValue());
  VSS_CHECK(wrong_offsets.status().code() == ErrorCode::DimensionMismatch);

  const std::array<Index, 2U> unsorted_columns{{1U, 0U}};
  const std::array<Scalar, 2U> unsorted_values{{1.0, 2.0}};
  const std::array<Index, 2U> two_offsets{{0U, 2U}};
  const auto unsorted_offset_array = Array<Index>::copy(two_offsets, limits());
  const auto unsorted_column_array =
      Array<Index>::copy(unsorted_columns, limits());
  VSS_CHECK(unsorted_offset_array.hasValue() &&
            unsorted_column_array.hasValue());
  const Vector unsorted_value_array(unsorted_values);
  const linear::CSR unsorted{1U, 2U, unsorted_offset_array.value(),
                             unsorted_column_array.value(),
                             unsorted_value_array};
  const Vector two_values(std::array<Scalar, 2U>{1.0, 1.0});
  const auto unsorted_result =
      linear::apply(unsorted, two_values.view(), limits());
  VSS_CHECK(!unsorted_result.hasValue());
  VSS_CHECK(unsorted_result.status().code() == ErrorCode::InvalidDomain);

  const std::array<Index, 1U> out_of_range_column{{1U}};
  const auto out_of_range_array =
      Array<Index>::copy(out_of_range_column, limits());
  VSS_CHECK(out_of_range_array.hasValue());
  const std::array<Scalar, 1U> finite_values{{2.0}};
  const linear::CSR out_of_range{1U, 1U, row_offsets.value(),
                                 out_of_range_array.value(),
                                 Vector(finite_values)};
  const auto out_of_range_result =
      linear::apply(out_of_range, input.view(), limits());
  VSS_CHECK(!out_of_range_result.hasValue());
  VSS_CHECK(out_of_range_result.status().code() == ErrorCode::IndexOutOfRange);

  const Vector wrong_size(std::array<Scalar, 2U>{1.0, 2.0});
  const auto valid = linear::sparseCSRFromTriplets(
      1U, 1U, std::span<const linear::Triplet>{}, limits());
  VSS_CHECK(valid.hasValue());
  const auto shape = linear::apply(valid.value(), wrong_size.view(), limits());
  VSS_CHECK(!shape.hasValue());
  VSS_CHECK(shape.status().code() == ErrorCode::DimensionMismatch);
}

void coalescedEntryActsAsDenseMatrixEntry() {
  // VSS-MATH-TRACEABILITY: SP-01
  const std::array<linear::Triplet, 2U> entries{{{0U, 0U, 1.0}, {0U, 0U, 2.0}}};
  const auto sparse = linear::sparseCSRFromTriplets(1U, 1U, entries, limits());
  VSS_CHECK(sparse.hasValue());
  const Vector input(std::array<Scalar, 1U>{2.0});
  const auto result = linear::apply(sparse.value(), input.view(), limits());
  VSS_CHECK(result.hasValue());
  VSS_CHECK(result.value().at(0U) == 6.0);
}

void rejectsMalformedInputsAndEnforcesLimits() {
  // VSS-MATH-TRACEABILITY: SP-05
  const std::array<linear::Triplet, 1U> bad_index{{{2U, 0U, 1.0}}};
  const auto index = linear::sparseCSRFromTriplets(2U, 1U, bad_index, limits());
  VSS_CHECK(!index.hasValue());
  VSS_CHECK(index.status().code() == ErrorCode::IndexOutOfRange);

  const std::array<linear::Triplet, 1U> bad_value{
      {{0U, 0U, std::numeric_limits<Scalar>::infinity()}}};
  const auto nonfinite =
      linear::sparseCSRFromTriplets(1U, 1U, bad_value, limits());
  VSS_CHECK(!nonfinite.hasValue());
  VSS_CHECK(nonfinite.status().code() == ErrorCode::NonFiniteInput);

  const auto resource = linear::sparseCSRFromTriplets(
      4U, 4U, std::span<const linear::Triplet>{},
      Limits{.elements = 1U, .bytes = 8U, .evaluations = 0U});
  VSS_CHECK(!resource.hasValue());
  VSS_CHECK(resource.status().code() == ErrorCode::ResourceLimit);

  const auto row_offset_overflow = linear::sparseCSRFromTriplets(
      std::numeric_limits<Extent>::max(), 0U,
      std::span<const linear::Triplet>{}, limits());
  VSS_CHECK(!row_offset_overflow.hasValue());
  VSS_CHECK(row_offset_overflow.status().code() == ErrorCode::ResourceLimit);

  const Scalar maximum = std::numeric_limits<Scalar>::max();
  const std::array<linear::Triplet, 2U> overflowing_duplicates{
      {{0U, 0U, maximum}, {0U, 0U, maximum}}};
  const auto overflow =
      linear::sparseCSRFromTriplets(1U, 1U, overflowing_duplicates, limits());
  VSS_CHECK(!overflow.hasValue());
  VSS_CHECK(overflow.status().code() == ErrorCode::NonFiniteResult);
}

void accountsForOverlappingConstructionPeak() {
  const std::array<linear::Triplet, 1U> entry{{{0U, 0U, 2.0}}};
  const auto exact = linear::sparseCSRFromTriplets(
      1U, 1U, entry, Limits{.elements = 8U, .bytes = 64U, .evaluations = 0U});
  VSS_CHECK(exact.hasValue());

  const auto one_element_short = linear::sparseCSRFromTriplets(
      1U, 1U, entry, Limits{.elements = 7U, .bytes = 64U, .evaluations = 0U});
  VSS_CHECK(!one_element_short.hasValue());
  VSS_CHECK(one_element_short.status().code() == ErrorCode::ResourceLimit);

  const auto one_byte_short = linear::sparseCSRFromTriplets(
      1U, 1U, entry, Limits{.elements = 8U, .bytes = 63U, .evaluations = 0U});
  VSS_CHECK(!one_byte_short.hasValue());
  VSS_CHECK(one_byte_short.status().code() == ErrorCode::ResourceLimit);
}

void scaledRowActionDefersOverflowUntilFinalResult() {
  // VSS-MATH-TRACEABILITY: SP-04
  const Scalar maximum = std::numeric_limits<Scalar>::max();
  const std::array<linear::Triplet, 2U> cancelling{
      {{0U, 0U, maximum}, {0U, 1U, -maximum}}};
  const auto sparse =
      linear::sparseCSRFromTriplets(1U, 2U, cancelling, limits());
  VSS_CHECK(sparse.hasValue());
  const Vector cancellation(std::array<Scalar, 2U>{2.0, 2.0});
  const auto exact_zero =
      linear::apply(sparse.value(), cancellation.view(), limits());
  VSS_CHECK(exact_zero.hasValue());
  VSS_CHECK(exact_zero.value().at(0U) == 0.0);

  const Scalar large = std::scalbn(1.0, 1023);
  const std::array mixed_entries{linear::Triplet{0, 0, large},
                                 linear::Triplet{0, 1, large},
                                 linear::Triplet{0, 2, 1}};
  const auto mixed =
      linear::sparseCSRFromTriplets(1, 3, mixed_entries, limits());
  VSS_CHECK(mixed.hasValue());
  const Vector weighted(std::array{large, -large, 1.0});
  const auto one = linear::apply(mixed.value(), weighted.view(), limits());
  VSS_CHECK(one.hasValue() && one.value().at(0) == 1);

  const Scalar tiny = std::numeric_limits<Scalar>::denorm_min();
  const std::array duplicate_entries{linear::Triplet{0, 0, large},
                                     linear::Triplet{0, 0, -large},
                                     linear::Triplet{0, 0, tiny}};
  const auto combined =
      linear::sparseCSRFromTriplets(1, 1, duplicate_entries, limits());
  VSS_CHECK(combined.hasValue() && combined.value().values.size() == 1);
  VSS_CHECK(combined.value().values.at(0) == tiny);

  const Vector overflow(std::array<Scalar, 2U>{2.0, 0.0});
  const auto nonfinite =
      linear::apply(sparse.value(), overflow.view(), limits());
  VSS_CHECK(!nonfinite.hasValue());
  VSS_CHECK(nonfinite.status().code() == ErrorCode::NonFiniteResult);
}

} // namespace

int main() {
  coalescesDuplicatesAndDropsExactCancellation();
  coalescedEntryActsAsDenseMatrixEntry();
  acceptsEmptyRowsAndZeroRowMatrices();
  rejectsMalformedInputsAndEnforcesLimits();
  validatesCanonicalCSRBeforeApplying();
  scaledRowActionDefersOverflowUntilFinalResult();
  accountsForOverlappingConstructionPeak();
  return 0;
}
