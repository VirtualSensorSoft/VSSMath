#include "Test.hpp"

#include <array>
#include <span>
#include <utility>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Tensor.hpp>
#include <vss/math/TensorShape.hpp>
#include <vss/math/TensorViews.hpp>

namespace {

using namespace vss::math;

Tensor makeTensor(std::span<const Extent> extents,
                  std::span<const Scalar> values) {
  const auto shape = TensorShape::create(extents);
  VSS_CHECK(shape.hasValue());
  auto tensor = Tensor::create(shape.value(), 0.0, TensorLimits{values.size()});
  VSS_CHECK(tensor.hasValue());
  VSS_CHECK(tensor.value().size() == values.size());
  const std::span<Scalar> tensorValues(tensor.value().data(),
                                       tensor.value().size());
  for (Extent i = 0; i < values.size(); ++i) {
    tensorValues[i] = values[i];
  }
  return std::move(tensor).value();
}

void checkValues(const Tensor& tensor, std::span<const Scalar> expected) {
  VSS_CHECK(tensor.size() == expected.size());
  const std::span<const Scalar> tensorValues(tensor.data(), tensor.size());
  for (Extent i = 0; i < expected.size(); ++i) {
    VSS_CHECK(tensorValues[i] == expected[i]);
  }
}

} // namespace

int main() {
  const std::array<Extent, 2> extents{2, 3};
  const std::array<Scalar, 6> values{0, 1, 2, 3, 4, 5};
  const auto input = makeTensor(extents, values);
  const Limits ample{.elements = 64, .bytes = 4096, .evaluations = 64};

  const std::array<Extent, 2> begin{0, 1};
  const std::array<Extent, 2> slice_extents{2, 2};
  const std::array<Extent, 2> steps{1, 1};
  const auto sliced = slice(input, begin, slice_extents, steps, ample);
  VSS_CHECK(sliced.hasValue());
  VSS_CHECK(sliced.value().shape().extents()[0] == 2);
  VSS_CHECK(sliced.value().shape().extents()[1] == 2);
  checkValues(sliced.value(), std::array<Scalar, 4>{1, 2, 4, 5});

  const auto square = makeTensor(std::array<Extent, 2>{2, 2},
                                 std::array<Scalar, 4>{1, 2, 3, 4});
  const auto specified_slice = slice(square, std::array<Extent, 2>{0, 1},
                                     std::array<Extent, 2>{2, 1}, steps, ample);
  VSS_CHECK(specified_slice.hasValue());
  checkValues(specified_slice.value(), std::array<Scalar, 2>{2, 4});

  const std::array<Extent, 2> stepped_begin{0, 0};
  const std::array<Extent, 2> stepped_extent{2, 2};
  const std::array<Extent, 2> stepped_step{1, 2};
  const auto stepped =
      slice(input, stepped_begin, stepped_extent, stepped_step, ample);
  VSS_CHECK(stepped.hasValue());
  checkValues(stepped.value(), std::array<Scalar, 4>{0, 2, 3, 5});

  const auto flat = reshape(input, std::array<Extent, 1>{6}, ample);
  VSS_CHECK(flat.hasValue());
  checkValues(flat.value(), values);
  VSS_CHECK(!reshape(input, std::array<Extent, 1>{5}, ample).hasValue());
  VSS_CHECK(reshape(input, std::array<Extent, 1>{6}, Limits{5, 4096, 64})
                .status()
                .code() == ErrorCode::ResourceLimit);

  const auto transposed = permuteAxes(input, std::array<Index, 2>{1, 0}, ample);
  VSS_CHECK(transposed.hasValue());
  VSS_CHECK(transposed.value().shape().extents()[0] == 3);
  VSS_CHECK(transposed.value().shape().extents()[1] == 2);
  checkValues(transposed.value(), std::array<Scalar, 6>{0, 3, 1, 4, 2, 5});

  VSS_CHECK(
      slice(input, begin, slice_extents, std::array<Extent, 2>{1, 0}, ample)
          .status()
          .code() == ErrorCode::InvalidDomain);
  VSS_CHECK(
      slice(input, std::array<Extent, 2>{2, 0}, slice_extents, steps, ample)
          .status()
          .code() == ErrorCode::IndexOutOfRange);
  VSS_CHECK(slice(input, begin, slice_extents, steps, Limits{3, 4096, 64})
                .status()
                .code() == ErrorCode::ResourceLimit);
  VSS_CHECK(
      permuteAxes(input, std::array<Index, 2>{0, 0}, ample).status().code() ==
      ErrorCode::InvalidDomain);
  VSS_CHECK(
      permuteAxes(input, std::array<Index, 2>{0, 2}, ample).status().code() ==
      ErrorCode::IndexOutOfRange);

  const auto rank_three = makeTensor(std::array<Extent, 3>{2, 1, 3},
                                     std::array<Scalar, 6>{1, 2, 3, 4, 5, 6});
  const auto permuted =
      permuteAxes(rank_three, std::array<Index, 3>{2, 1, 0}, ample);
  VSS_CHECK(permuted.hasValue());
  checkValues(permuted.value(), std::array<Scalar, 6>{1, 4, 2, 5, 3, 6});

  const auto contract_square = makeTensor(std::array<Extent, 2>{2, 2},
                                          std::array<Scalar, 4>{1, 2, 3, 4});
  const auto contract_square_transpose =
      permuteAxes(contract_square, std::array<Index, 2>{1, 0}, ample);
  VSS_CHECK(contract_square_transpose.hasValue());
  checkValues(contract_square_transpose.value(),
              std::array<Scalar, 4>{1, 3, 2, 4});
  const auto contract_square_flat =
      reshape(contract_square, std::array<Extent, 1>{4}, ample);
  VSS_CHECK(contract_square_flat.hasValue());
  VSS_CHECK(contract_square_flat.value().shape().rank() == 1);
  VSS_CHECK(contract_square_flat.value().shape().extents()[0] == 4);
  checkValues(contract_square_flat.value(), std::array<Scalar, 4>{1, 2, 3, 4});
  VSS_CHECK(reshape(contract_square, std::array<Extent, 1>{5}, ample)
                .status()
                .code() == ErrorCode::DimensionMismatch);
  VSS_CHECK(
      reshape(contract_square, std::array<Extent, 1>{4}, Limits{1, 4096, 64})
          .status()
          .code() == ErrorCode::ResourceLimit);
  VSS_CHECK(slice(contract_square, std::array<Extent, 2>{0, 1},
                  std::array<Extent, 2>{2, 1}, steps, Limits{1, 4096, 64})
                .status()
                .code() == ErrorCode::ResourceLimit);
  const auto permuted_shape = permuted.value().shape().extents();
  VSS_CHECK(permuted_shape.size() == 3 && permuted_shape[0] == 3 &&
            permuted_shape[1] == 1 && permuted_shape[2] == 2);
  const auto empty_two =
      makeTensor(std::array<Extent, 2>{2, 0}, std::span<const Scalar>{});
  const auto empty_flat = reshape(empty_two, std::array<Extent, 1>{0}, ample);
  VSS_CHECK(empty_flat.hasValue());
  VSS_CHECK(empty_flat.value().shape().rank() == 1);
  VSS_CHECK(empty_flat.value().shape().extents()[0] == 0);
  VSS_CHECK(empty_flat.value().size() == 0);

  const auto scalar =
      makeTensor(std::span<const Extent>{}, std::array<Scalar, 1>{7});
  const auto scalar_copy = permuteAxes(scalar, std::span<const Index>{}, ample);
  VSS_CHECK(scalar_copy.hasValue());
  VSS_CHECK(std::span<const Scalar>(scalar_copy.value().data(),
                                    scalar_copy.value().size())
                .front() == 7);
  const auto scalar_reshape = reshape(scalar, std::span<const Extent>{}, ample);
  VSS_CHECK(scalar_reshape.hasValue());
  VSS_CHECK(std::span<const Scalar>(scalar_reshape.value().data(),
                                    scalar_reshape.value().size())
                .front() == 7);

  const auto empty_input =
      makeTensor(std::array<Extent, 2>{0, 3}, std::span<const Scalar>{});
  const auto empty_slice = slice(empty_input, std::array<Extent, 2>{0, 0},
                                 std::array<Extent, 2>{0, 2}, steps, ample);
  VSS_CHECK(empty_slice.hasValue());
  VSS_CHECK(empty_slice.value().size() == 0);
  const auto flattened_empty =
      reshape(empty_input, std::array<Extent, 1>{0}, ample);
  VSS_CHECK(flattened_empty.hasValue());
  VSS_CHECK(flattened_empty.value().size() == 0);
  VSS_CHECK(slice(input, begin, std::array<Extent, 1>{2}, steps, ample)
                .status()
                .code() == ErrorCode::DimensionMismatch);
  VSS_CHECK(reshape(scalar, std::array<Extent, 1>{2}, ample).status().code() ==
            ErrorCode::DimensionMismatch);
}
