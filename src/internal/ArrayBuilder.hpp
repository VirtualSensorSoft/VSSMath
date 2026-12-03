#ifndef VSS_MATH_INTERNAL_ARRAY_BUILDER_HPP
#define VSS_MATH_INTERNAL_ARRAY_BUILDER_HPP

#include <cstddef>
#include <utility>
#include <vss/math/Array.hpp>

namespace vss::math::array_internal {

/// @brief Internal in-place construction for immutable public arrays.
template <class T> class ArrayBuilder final {
public:
  [[nodiscard]] static Result<Array<T>> create(std::size_t count,
                                               Limits limits) {
    if (count > limits.elements || count > limits.bytes / sizeof(T)) {
      return Result<Array<T>>::failure(
          ErrorCode::ResourceLimit, "Array exceeds configured storage limits");
    }
    Array<T> result;
    result.values_.resize(count);
    return Result<Array<T>>::success(std::move(result));
  }

  static void set(Array<T>& array, std::size_t index, const T& value) {
    array.values_[index] = value;
  }
};

} // namespace vss::math::array_internal

#endif // VSS_MATH_INTERNAL_ARRAY_BUILDER_HPP
