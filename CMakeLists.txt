cmake_minimum_required(VERSION 3.28)
project(VirtualSensorMath VERSION 0.2.0 LANGUAGES CXX)

include(CTest)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
include(cmake/VssMathWarnings.cmake)
include(cmake/VssMathAnalysis.cmake)
include(cmake/VssMathFormatting.cmake)
include(cmake/VssMathCoverage.cmake)
include(cmake/CollectToolVersions.cmake)

option(BUILD_SHARED_LIBS "Build shared libraries" OFF)
option(VSS_MATH_BUILD_DOCS "Build API documentation with normal builds" ON)
option(VSS_MATH_ENABLE_SANITIZERS "Enable address and undefined sanitizers" OFF)
option(VSS_MATH_BUILD_BENCHMARKS "Build performance benchmark executable" OFF)
option(VSS_MATH_ENABLE_CLANG_TIDY
  "Run the centrally selected clang-tidy policy during compilation" OFF)
option(VSS_MATH_ENABLE_FORMAT_CHECK
  "Check the repository C++ formatting with clang-format" OFF)
option(VSS_MATH_ENABLE_COVERAGE
  "Enable GCC coverage instrumentation and report generation" OFF)

set(vss_math_install_cmake_dir
  "${CMAKE_INSTALL_LIBDIR}/cmake/VirtualSensorMath")

configure_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/include/vss/math/version.hpp.in"
  "${CMAKE_CURRENT_BINARY_DIR}/generated/vss/math/version.hpp"
  @ONLY)

vss_math_add_format_check()

add_library(vss_math
  src/Error.cpp
  src/Matrix.cpp
  src/Polynomial.cpp
  src/Interpolation.cpp
  src/Roots.cpp
  src/Integration.cpp
  src/Geometry.cpp
  src/AffineMaps.cpp
  src/statistics/Circular.cpp
  src/ODE.cpp
  src/Functions.cpp
  src/signal/ChangePoint.cpp
  src/signal/Dependence.cpp
  src/signal/Fourier.cpp
  src/signal/Spectral.cpp
  src/signal/FilterDesign.cpp
  src/signal/TimeFrequency.cpp
  src/signal/Wavelet.cpp
  src/signal/LaggedMoments.cpp
  src/signal/Series.cpp
  src/signal/Smoothing.cpp
  src/signal/TemporalUtilities.cpp
  src/signal/Convolution.cpp
  src/signal/Resampling.cpp
  src/signal/Stability.cpp
  src/signal/detail/ExactInteger.cpp
  src/signal/detail/ExactRational.cpp
  src/signal/detail/ResponseCertificate.cpp
  src/signal/detail/StateCertificate.cpp
  src/signal/Filtering.cpp
  src/signal/FilteringTransforms.cpp
  src/signal/Timing.cpp
  src/signal/Autoregression.cpp
  src/signal/StateSpace.cpp
  src/ScientificExtras.cpp
  src/FirstMoment.cpp
  src/FourthMoment.cpp
  src/MultivariateMoments.cpp
  src/PrintOptions.cpp
  src/NumericalError.cpp
  src/MomentValidation.cpp
  src/SecondMoment.cpp
  src/Scaling.cpp
  src/linear/StructuredProducts.cpp
  src/linear/Sparse.cpp
  src/linear/Structured.cpp
  src/linear/Iterative.cpp
  src/Tensor.cpp
  src/TensorLimits.cpp
  src/TensorShape.cpp
  src/TensorViews.cpp
  src/Operations.cpp
  src/PackedSymmetric.cpp
  src/TensorOperations.cpp
  src/TensorElementwise.cpp
  src/TensorDecomposition.cpp
  src/covariance/Covariance.cpp
  src/covariance/Propagation.cpp
  src/covariance/Budget.cpp
  src/covariance/ErrorModels.cpp
  src/covariance/Sensitivity.cpp
  src/covariance/Conditioning.cpp
  src/covariance/Structured.cpp
  src/covariance/Diagnostics.cpp
  src/covariance/Determinant.cpp
  src/covariance/TaylorCertificate.cpp
  src/covariance/UncertaintySummary.cpp
  src/differentiation/FiniteDifference.cpp
  src/differentiation/Hessian.cpp
  src/differentiation/ForwardAD.cpp
  src/probability/ChiSquare.cpp
  src/probability/Distribution.cpp
  src/probability/Composite.cpp
  src/probability/SamplingDesign.cpp
  src/probability/MomentBounds.cpp
  src/probability/Likelihood.cpp
  src/probability/Gaussian.cpp
  src/probability/Special.cpp
  src/statistics/Descriptive.cpp
  src/statistics/Order.cpp
  src/statistics/Robust.cpp
  src/statistics/Missing.cpp
  src/statistics/Empirical.cpp
  src/statistics/Dependence.cpp
  src/statistics/QuantileState.cpp
  src/statistics/Inference.cpp
  src/statistics/Diagnostics.cpp
  src/statistics/RatioEstimate.cpp
  src/statistics/EstimatorDiagnostics.cpp
  src/statistics/Bootstrap.cpp
  src/statistics/DependentInference.cpp
  src/statistics/Summary.cpp
  src/statistics/Population.cpp
  src/statistics/Weighted.cpp
  src/statistics/Moments.cpp
  src/statistics/MomentState.cpp
  src/statistics/MomentTransforms.cpp
  src/statistics/MomentDiagnostics.cpp
  src/statistics/Cumulants.cpp
  src/statistics/MomentInterval.hpp
  include/vss/math/statistics/Population.hpp
  include/vss/math/statistics/Weighted.hpp
  include/vss/math/statistics/Moments.hpp
  include/vss/math/statistics/Cumulants.hpp
  src/linear/Cholesky.cpp
  src/linear/LDLT.cpp
  src/linear/GeneralizedEigen.cpp
  src/linear/FullQR.cpp
  src/linear/RankAware.cpp
  src/linear/InverseDifferential.cpp
  src/linear/ImplicitSensitivity.cpp
  src/linear/GeneralizedLinearEstimate.cpp
  src/linear/Reduction.cpp
  src/linear/SVD.cpp
  src/linear/LU.cpp
  src/linear/QR.cpp
  src/linear/SymmetricEigen.cpp
  src/linear/Complex.cpp
  src/linear/TriangularSolve.cpp
  src/Tolerance.cpp
  src/ThirdMoment.cpp
  src/Vector.cpp
  src/version.cpp)
add_library(VirtualSensorSoft::math ALIAS vss_math)

set_target_properties(vss_math PROPERTIES
  EXPORT_NAME math
  VERSION "${PROJECT_VERSION}"
  SOVERSION 1
  POSITION_INDEPENDENT_CODE ON
  CXX_EXTENSIONS OFF)

if(NOT DEFINED CMAKE_INSTALL_RPATH)
  set_target_properties(vss_math PROPERTIES INSTALL_RPATH "$ORIGIN")
endif()

target_compile_features(vss_math PUBLIC cxx_std_20)
target_include_directories(vss_math
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/generated>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_include_directories(vss_math PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src")
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  set_source_files_properties(src/signal/detail/StateCertificate.cpp
    src/signal/Timing.cpp
    PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
endif()

vss_math_enable_warnings(vss_math)
vss_math_enable_clang_tidy(vss_math)
if(VSS_MATH_ENABLE_SANITIZERS)
  vss_math_enable_sanitizers(vss_math)
endif()
vss_math_enable_coverage(vss_math)
vss_math_add_tool_version_target()

if(BUILD_TESTING AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/CMakeLists.txt")
  add_subdirectory(tests)
  if(NOT VSS_MATH_ENABLE_SANITIZERS AND NOT VSS_MATH_ENABLE_COVERAGE)
    add_test(NAME math.installed_consumer
      COMMAND "${CMAKE_COMMAND}"
        "-DVSS_MATH_SHARED=${BUILD_SHARED_LIBS}"
        "-DVSS_MATH_SOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}"
        "-DVSS_MATH_PRODUCER_BUILD_DIR=${CMAKE_BINARY_DIR}"
        "-DVSS_MATH_CONSUMER_SCRATCH=${CMAKE_BINARY_DIR}/installed-consumer"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/RunInstalledConsumer.cmake")
  endif()
endif()

if(VSS_MATH_BUILD_BENCHMARKS)
  message(STATUS "VSS-MATH-PERF raw benchmark records are not qualified baselines.\nRun target algorithm-performance-qualification under an approved host profile before staging evidence.")
  add_subdirectory(benchmarks)
endif()

if(VSS_MATH_BUILD_DOCS)
  find_package(Doxygen REQUIRED COMPONENTS dot)
  configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/Doxyfile.in"
    "${CMAKE_CURRENT_BINARY_DIR}/Doxyfile"
    @ONLY)
  add_custom_target(docs ALL
    COMMAND "${DOXYGEN_EXECUTABLE}" "${CMAKE_CURRENT_BINARY_DIR}/Doxyfile"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    COMMENT "Building VirtualSensorMath API documentation"
    VERBATIM)
  add_dependencies(docs vss_math)
endif()

configure_package_config_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/cmake/VirtualSensorMathConfig.cmake.in"
  "${CMAKE_CURRENT_BINARY_DIR}/VirtualSensorMathConfig.cmake"
  INSTALL_DESTINATION "${vss_math_install_cmake_dir}")
write_basic_package_version_file(
  "${CMAKE_CURRENT_BINARY_DIR}/VirtualSensorMathConfigVersion.cmake"
  VERSION "${PROJECT_VERSION}"
  COMPATIBILITY SameMinorVersion)

install(TARGETS vss_math
  EXPORT VirtualSensorMathTargets
  LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT Development
  RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}" COMPONENT Development
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT Development
  INCLUDES DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
install(DIRECTORY include/
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
  COMPONENT Development
  FILES_MATCHING PATTERN "*.hpp")
install(FILES
  "${CMAKE_CURRENT_BINARY_DIR}/generated/vss/math/version.hpp"
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/vss/math"
  COMPONENT Development)
install(FILES
  "${CMAKE_CURRENT_SOURCE_DIR}/THIRD_PARTY_NOTICES.md"
  DESTINATION "${CMAKE_INSTALL_DATADIR}/doc/VirtualSensorMath"
  COMPONENT Development)
install(EXPORT VirtualSensorMathTargets
  FILE VirtualSensorMathTargets.cmake
  NAMESPACE VirtualSensorSoft::
  DESTINATION "${vss_math_install_cmake_dir}"
  COMPONENT Development)
install(FILES
  "${CMAKE_CURRENT_BINARY_DIR}/VirtualSensorMathConfig.cmake"
  "${CMAKE_CURRENT_BINARY_DIR}/VirtualSensorMathConfigVersion.cmake"
  DESTINATION "${vss_math_install_cmake_dir}"
  COMPONENT Development)
