#ifndef VSS_MATH_OPERATIONS_HPP
#define VSS_MATH_OPERATIONS_HPP

#include <vss/math/Limits.hpp>
#include <vss/math/Matrix.hpp>
#include <vss/math/MatrixView.hpp>
#include <vss/math/NumericalError.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/Tensor.hpp>
#include <vss/math/Tolerance.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/VectorView.hpp>

namespace vss::math {

/// @brief Multiplies corresponding vector values without broadcasting.
/// @param lhs Borrowed left operand.
/// @param rhs Borrowed right operand; its extent must match @p lhs.
/// @param limits Per-call output element and byte ceilings.
/// @return An owned elementwise product or a diagnostic failure.
/// @pre Inputs remain valid and unmodified for the duration of the call.
/// @throws std::bad_alloc if permitted output storage cannot be allocated.
[[nodiscard]] Result<Vector> hadamard(ConstVectorView lhs, ConstVectorView rhs,
                                      Limits limits);

/// @brief Multiplies corresponding matrix values without broadcasting.
/// @param lhs Borrowed left operand.
/// @param rhs Borrowed right operand; its shape must match @p lhs.
/// @param limits Per-call output element and byte ceilings.
/// @return An owned elementwise product or a diagnostic failure.
/// @pre Inputs remain valid and unmodified for the duration of the call.
/// @throws std::bad_alloc if permitted output storage cannot be allocated.
[[nodiscard]] Result<Matrix> hadamard(ConstMatrixView lhs, ConstMatrixView rhs,
                                      Limits limits);

/// @brief Computes the Frobenius norm of a matrix using scaled accumulation.
/// @param value Borrowed matrix view.
/// @return The non-negative norm, or a finite-value/range failure.
[[nodiscard]] Result<Scalar> frobenius(ConstMatrixView value);

/// @brief Computes a stable row-major Frobenius inner product.
/// @param lhs Borrowed left matrix.
/// @param rhs Borrowed right matrix with identical shape.
/// @return The sum of pairwise products, or a diagnostic failure.
/// @note Complexity: O(n) time and O(1) auxiliary storage. This reduction
///       allocates no shape scratch and has no caller-configurable byte cap.
[[nodiscard]] Result<Scalar> frobeniusInner(ConstMatrixView lhs,
                                            ConstMatrixView rhs);

/// @brief Computes the Frobenius norm of a tensor using scaled accumulation.
/// @param value Borrowed tensor.
/// @return The non-negative norm, or a finite-value/range failure.
[[nodiscard]] Result<Scalar> frobenius(const Tensor& value);

/// @brief Computes a stable row-major Frobenius inner product of tensors.
/// @param lhs Borrowed left tensor.
/// @param rhs Borrowed right tensor with identical rank and extents.
/// @return The sum of pairwise products, or a diagnostic failure.
/// @note Complexity: O(n + r) time and O(1) auxiliary storage for rank r.
///       Shape comparison uses borrowed extents without allocating scratch.
///       This overload has no caller-configurable byte cap.
[[nodiscard]] Result<Scalar> frobeniusInner(const Tensor& lhs,
                                            const Tensor& rhs);

/// @brief Adds corresponding vector elements in deterministic index order.
/// @param lhs Left-hand borrowed vector.
/// @param rhs Right-hand borrowed vector; it must have the same size as @p lhs.
/// @param options Validation and finite-value policy for this call.
/// @return An owning vector on success, or a diagnostic failure with no value.
/// @pre Both views remain valid and non-aliased for the duration of the call;
///      the operation does not mutate either view.
/// @throws std::bad_alloc if the result cannot be allocated.
/// @note Complexity: Linear in the vector extent and constant auxiliary space.
[[nodiscard]] Result<Vector> add(ConstVectorView lhs, ConstVectorView rhs,
                                 OperationOptions options = {});

/// @brief Subtracts corresponding vector elements in deterministic index order.
/// @param lhs Left-hand borrowed vector.
/// @param rhs Right-hand borrowed vector; it must have the same size as @p lhs.
/// @param options Validation and finite-value policy for this call.
/// @return An owning vector on success, or a diagnostic failure with no value.
/// @pre Both views remain valid and non-aliased for the duration of the call;
///      the operation does not mutate either view.
/// @throws std::bad_alloc if the result cannot be allocated.
/// @note Complexity: Linear in the vector extent and constant auxiliary space.
[[nodiscard]] Result<Vector> subtract(ConstVectorView lhs, ConstVectorView rhs,
                                      OperationOptions options = {});

/// @brief Multiplies every vector element by a scalar factor.
/// @param value Borrowed input vector.
/// @param factor Scalar multiplier; it has no physical unit imposed by this
///        library.
/// @param options Validation and finite-value policy for this call.
/// @return An owning vector on success, or a diagnostic failure with no value.
/// @pre The view remains valid and unmodified by other threads for the call.
/// @throws std::bad_alloc if the result cannot be allocated.
/// @note Complexity: Linear in the vector extent and constant auxiliary space.
[[nodiscard]] Result<Vector> scale(ConstVectorView value, Scalar factor,
                                   OperationOptions options = {});

/// @brief Computes a deterministic scalar dot product.
/// @param lhs Left-hand borrowed vector.
/// @param rhs Right-hand borrowed vector; it must have the same size as @p lhs.
/// @param options Validation and finite-value policy for this call.
/// @return The scalar dot product, or a diagnostic failure with no value.
/// @pre Both views remain valid and non-aliased for the duration of the call.
/// @note Complexity: Linear in the vector extent and constant auxiliary space.
[[nodiscard]] Result<Scalar> dot(ConstVectorView lhs, ConstVectorView rhs,
                                 OperationOptions options = {});

/// @brief Computes a Euclidean norm using scaled sum-of-squares.
/// @param value Borrowed input vector.
/// @param options Validation and finite-value policy for this call.
/// @return A non-negative scalar norm, or a diagnostic failure with no value.
/// @pre The view remains valid and unmodified by other threads for the call.
/// @note Complexity: Linear in the vector extent and constant auxiliary space.
[[nodiscard]] Result<Scalar> norm2(ConstVectorView value,
                                   OperationOptions options = {});

/// @brief Multiplies a matrix by a vector in row-major deterministic order.
/// @param matrix Borrowed row-major matrix with @c matrix.columns() equal to
///        @p vector's size.
/// @param vector Borrowed input vector.
/// @param options Validation and finite-value policy for this call.
/// @return An owning vector with @c matrix.rows() elements, or a diagnostic
///         failure with no value.
/// @pre Both views remain valid and non-aliased for the duration of the call.
/// @throws std::bad_alloc if the result cannot be allocated.
/// @note Complexity: O(rows * columns) time and O(1) auxiliary space.
[[nodiscard]] Result<Vector> multiply(ConstMatrixView matrix,
                                      ConstVectorView vector,
                                      OperationOptions options = {});

/// @brief Multiplies two matrices in row-major deterministic order.
/// @param lhs Left-hand borrowed matrix.
/// @param rhs Right-hand borrowed matrix; @c lhs.columns() must equal
///        @c rhs.rows().
/// @param options Validation and finite-value policy for this call.
/// @return An owning matrix with shape `(lhs.rows(), rhs.columns())`, or a
///         diagnostic failure with no value.
/// @pre Both views remain valid and non-aliased for the duration of the call.
/// @throws std::bad_alloc if the result cannot be allocated.
/// @note Complexity: O(lhs.rows() * lhs.columns() * rhs.columns()) time and
///       O(1) auxiliary space apart from the returned matrix.
[[nodiscard]] Result<Matrix> multiply(ConstMatrixView lhs, ConstMatrixView rhs,
                                      OperationOptions options = {});

/// @brief Returns the transpose of a matrix without mutating its input.
/// @param value Borrowed input matrix.
/// @param options Validation and finite-value policy for this call.
/// @return An owning matrix with swapped extents, or a diagnostic failure with
///         no value.
/// @pre The view remains valid and unmodified by other threads for the call.
/// @throws std::bad_alloc if the result cannot be allocated.
/// @note Complexity: O(rows * columns) time and O(1) auxiliary space apart
///       from the returned matrix.
[[nodiscard]] Result<Matrix> transpose(ConstMatrixView value,
                                       OperationOptions options = {});

/// @brief Adds equally shaped matrices without mutating either operand.
/// @param lhs Borrowed left-hand matrix.
/// @param rhs Borrowed right-hand matrix with identical row and column counts.
/// @param options Tolerance validation and finite-value policy.
/// @return An owning result, or a dimension/numerical failure without a value.
/// @pre Both views remain valid and unmodified for the duration of the call.
/// @throws std::bad_alloc if result storage cannot be allocated.
[[nodiscard]] Result<Matrix> add(ConstMatrixView lhs, ConstMatrixView rhs,
                                 OperationOptions options = {});

/// @brief Subtracts equally shaped matrices without mutating either operand.
/// @param lhs Borrowed left-hand matrix.
/// @param rhs Borrowed right-hand matrix with identical row and column counts.
/// @param options Tolerance validation and finite-value policy.
/// @return An owning result, or a dimension/numerical failure without a value.
/// @pre Both views remain valid and unmodified for the duration of the call.
/// @throws std::bad_alloc if result storage cannot be allocated.
[[nodiscard]] Result<Matrix> subtract(ConstMatrixView lhs, ConstMatrixView rhs,
                                      OperationOptions options = {});

/// @brief Multiplies every matrix element by a scalar.
/// @param value Borrowed matrix.
/// @param factor Scalar multiplier.
/// @param options Tolerance validation and finite-value policy.
/// @return An owning result, or a numerical failure without a value.
/// @pre The view remains valid and unmodified for the duration of the call.
/// @throws std::bad_alloc if result storage cannot be allocated.
[[nodiscard]] Result<Matrix> scale(ConstMatrixView value, Scalar factor,
                                   OperationOptions options = {});

/// @brief Adds equal-sized vectors; failed checked operations throw
///        NumericalError carrying their original ErrorCode.
/// @throws NumericalError if dimensions or numerical inputs are invalid.
[[nodiscard]] Vector operator+(const Vector& lhs, const Vector& rhs);
/// @brief Subtracts equal-sized vectors; failed checked operations throw
///        NumericalError carrying their original ErrorCode.
/// @throws NumericalError if dimensions or numerical inputs are invalid.
[[nodiscard]] Vector operator-(const Vector& lhs, const Vector& rhs);
/// @brief Scales a vector and returns independent storage.
/// @throws NumericalError if numerical inputs or the result are non-finite.
[[nodiscard]] Vector operator*(const Vector& value, Scalar factor);
/// @brief Scales a vector and returns independent storage.
/// @throws NumericalError if numerical inputs or the result are non-finite.
[[nodiscard]] Vector operator*(Scalar factor, const Vector& value);

/// @brief Adds equally shaped matrices and returns independent storage.
/// @throws NumericalError if dimensions or numerical inputs are invalid.
[[nodiscard]] Matrix operator+(const Matrix& lhs, const Matrix& rhs);
/// @brief Subtracts equally shaped matrices and returns independent storage.
/// @throws NumericalError if dimensions or numerical inputs are invalid.
[[nodiscard]] Matrix operator-(const Matrix& lhs, const Matrix& rhs);
/// @brief Scales a matrix and returns independent storage.
/// @throws NumericalError if numerical inputs or the result are non-finite.
[[nodiscard]] Matrix operator*(const Matrix& value, Scalar factor);
/// @brief Scales a matrix and returns independent storage.
/// @throws NumericalError if numerical inputs or the result are non-finite.
[[nodiscard]] Matrix operator*(Scalar factor, const Matrix& value);
/// @brief Multiplies matrices; incompatible dimensions throw NumericalError.
/// @throws NumericalError if dimensions or numerical inputs are invalid.
[[nodiscard]] Matrix operator*(const Matrix& lhs, const Matrix& rhs);
/// @brief Multiplies a matrix by a vector; incompatible dimensions throw
///        NumericalError.
/// @throws NumericalError if dimensions or numerical inputs are invalid.
[[nodiscard]] Vector operator*(const Matrix& matrix, const Vector& vector);

} // namespace vss::math

#endif // VSS_MATH_OPERATIONS_HPP
