//===-------------------------------numcxx.h-------------------------------===//
//
// Portions of this file are derived from the LLVM libc++ `valarray` code.
// Original libc++ source code is licensed under the Apache License v2.0 with
// LLVM Exceptions (See https://llvm.org/LICENSE.txt).
//
// Modifications, enhancements, and additional code:
//  Copyright (c) 2026 Yi Pan
//  SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// See the LICENSE file for the detail of NumCxx license.
//
//===----------------------------------------------------------------------===//

#ifndef NUMCXX_H_
#define NUMCXX_H_

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdio>  // std::fprintf, std::fflush
#include <cstdlib> // std::abort
#include <functional>
#include <initializer_list>
#include <optional>
#include <source_location>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>
#include <version>

// clang-format off
#if __cplusplus < 202600L
// Uses Kokkos mdspan/submdspan/mdarray as backend
#define NUMCXX_KOKKOS_MDSPAN_BACKEND
#include <mdspan/mdspan.hpp>
#include <mdspan/mdarray.hpp>
#else
// Uses std mdspan/submdspan/mdarray as backend (in the future)
#include <mdspan>
#include <mdarray>
#endif
// clang-format on

// [numcxx.configuration]

//===----------------------------------------------------------------------===//
// User Configuration
//===----------------------------------------------------------------------===//
#ifndef NUMCXX_SIZE_TYPE
// Unsigned integer type for sizes and extents (maximum size of any theoretically possible object)
#define NUMCXX_SIZE_TYPE std::size_t
#endif

#ifndef NUMCXX_INDEX_TYPE
// Signed integer type for index arithmetic and NumPy-style indexing (negative indices supported)
#define NUMCXX_INDEX_TYPE std::ptrdiff_t
#endif

// Row-major (C / NumPy style) is the default.
// Define NUMCXX_DEFAULT_LAYOUT_LEFT directly, or configure the CMake option
// -DNUMCXX_DEFAULT_LAYOUT_LEFT=ON, for column-major (Fortran / MATLAB style).

//===----------------------------------------------------------------------===//
// Error Handling Configuration
//===----------------------------------------------------------------------===//
// NUMCXX_ASSERT is for internal invariants only. Invalid user input is
// reported with NUMCXX_THROW as std::invalid_argument or std::out_of_range.
#ifndef NUMCXX_NO_DEBUG
#define NUMCXX_ASSERT(expr, msg) ((expr) ? (void)0 : ::numcxx::detail::fail("Assertion failed (" #expr ")", (msg)))
#else
#define NUMCXX_ASSERT(expr, msg) ((void)0)
#endif

#define NUMCXX_THROW(exception_type, msg) ::numcxx::detail::throw_exception<exception_type>((msg))

namespace numcxx {
namespace detail {
[[noreturn]]
inline void fail(const char* kind, const char* msg,
                 std::source_location loc = std::source_location::current()) noexcept {
  std::fprintf(stderr, "numcxx:%s:%u: %s: %s: %s\n", loc.file_name(), loc.line(), loc.function_name(), kind, msg);
  std::fflush(stderr);
  std::abort();
}

template <class Exception>
[[noreturn]]
inline void throw_exception(const char* msg) {
#ifdef NUMCXX_NO_EXCEPTIONS
  fail("Exception", msg);
#else
  throw Exception(msg);
#endif
}

template <class Exception>
[[noreturn]]
inline void throw_exception(const std::string& msg) {
#ifdef NUMCXX_NO_EXCEPTIONS
  fail("Exception", msg.c_str());
#else
  throw Exception(msg);
#endif
}

//===----------------------------------------------------------------------===//
// Backend Configuration
//===----------------------------------------------------------------------===//
// Internal: abstract the backend for mdspan, submdspan, and mdarray.
#ifdef NUMCXX_KOKKOS_MDSPAN_BACKEND
using Kokkos::default_accessor;
using Kokkos::dextents;
using Kokkos::extents;
using Kokkos::full_extent;
using Kokkos::full_extent_t;
using Kokkos::layout_left;
using Kokkos::layout_right;
using Kokkos::mdspan;
using Kokkos::extent_slice;
using Kokkos::range_slice;
using Kokkos::submdspan;
using Kokkos::Experimental::mdarray;
#else
using std::default_accessor;
using std::dextents;
using std::extents;
using std::full_extent;
using std::full_extent_t;
using std::layout_left;
using std::layout_right;
using std::mdarray;
using std::mdspan;
using std::extent_slice;
using std::range_slice;
using std::submdspan;
#endif
} // namespace detail

// clang-format off
// [numcxx.declarations]
using  size_type = NUMCXX_SIZE_TYPE;
using index_type = NUMCXX_INDEX_TYPE;

template <size_type    Rank   > using dextents     = detail::dextents<size_type, Rank      >;
template <size_type... Extents> using extents      = detail::extents <size_type, Extents...>;
                                using layout_left  = detail::layout_left ;
                                using layout_right = detail::layout_right;
                                using                detail::full_extent ;
                                using detail::extent_slice;
                                using detail::range_slice;
#ifdef NUMCXX_DEFAULT_LAYOUT_LEFT
using default_layout = layout_left;
#else
using default_layout = layout_right;
#endif

                                        class          slice;
template <class Tp, class Ex, class Lp> class        ndarray;
template <class Tp, class Ex, class Lp> class    gslice_view;
template <class Tp, class Ex, class Lp> class  indirect_view;
template <class Tp>                     class      mask_view;

template <class ValExpr>                struct   nc_val_expr;
template <class Op, class A0>           struct   nc_unary_op;
template <class Op, class A0, class A1> struct  nc_binary_op;

//
// [numcxx.aliases] type aliases
//

// ===========================================================
// Dynamic array aliases (runtime extents, default layout)
// ===========================================================
template <class T>                                        using  vec       = ndarray<T, dextents<1>     , default_layout>;
template <class T>                                        using  mat       = ndarray<T, dextents<2>     , default_layout>;
template <class T>                                        using cube       = ndarray<T, dextents<3>     , default_layout>;

// ===========================================================
// Static array aliases (compile-time extents, default layout)
// ===========================================================
template <class T, size_type N>                           using  vec_fixed = ndarray<T, extents<N      >, default_layout>;
template <class T, size_type M, size_type N>              using  mat_fixed = ndarray<T, extents<M, N   >, default_layout>;
template <class T, size_type M, size_type N, size_type K> using cube_fixed = ndarray<T, extents<M, N, K>, default_layout>;


// ============================================
// Typed aliases (Armadillo-style)
// ============================================

using cx_float  = std::complex<float> ;
using cx_double = std::complex<double>;

// -------- dynamic --------
using    bvec = vec<unsigned char>; using    bmat = mat<unsigned char>; using    bcube = cube<unsigned char>;  // bool
using    ivec = vec<index_type>   ; using    imat = mat<index_type>   ; using    icube = cube<index_type>   ;  // index_type
using    uvec = vec<size_type>    ; using    umat = mat<size_type>    ; using    ucube = cube<size_type>    ;  // size_type
using    dvec = vec<double>       ; using    dmat = mat<double>       ; using    dcube = cube<double>       ;  // double
using    fvec = vec<float>        ; using    fmat = mat<float>        ; using    fcube = cube<float>        ;  // float
using cx_fvec = vec<cx_float>     ; using cx_fmat = mat<cx_float>     ; using cx_fcube = cube<cx_float>     ;  // complex float
using cx_dvec = vec<cx_double>    ; using cx_dmat = mat<cx_double>    ; using cx_dcube = cube<cx_double>    ;  // complex double

// -------- fixed-size --------
using       ivec2 =  vec_fixed<index_type, 2>      ; using       ivec3 =  vec_fixed<index_type, 3>      ; using       ivec4 =  vec_fixed<index_type, 4>      ;
using       uvec2 =  vec_fixed<size_type,  2>      ; using       uvec3 =  vec_fixed<size_type,  3>      ; using       uvec4 =  vec_fixed<size_type,  4>      ;
using       dvec2 =  vec_fixed<double,     2>      ; using       dvec3 =  vec_fixed<double,     3>      ; using       dvec4 =  vec_fixed<double,     4>      ;
using       fvec2 =  vec_fixed<float,      2>      ; using       fvec3 =  vec_fixed<float,      3>      ; using       fvec4 =  vec_fixed<float,      4>      ;
using    cx_fvec2 =  vec_fixed<cx_float,   2>      ; using    cx_fvec3 =  vec_fixed<cx_float,   3>      ; using    cx_fvec4 =  vec_fixed<cx_float,   4>      ;
using    cx_dvec2 =  vec_fixed<cx_double,  2>      ; using    cx_dvec3 =  vec_fixed<cx_double,  3>      ; using    cx_dvec4 =  vec_fixed<cx_double,  4>      ;

using      imat22 =  mat_fixed<index_type, 2, 2>   ; using      imat33 =  mat_fixed<index_type, 3, 3>   ; using      imat44 =  mat_fixed<index_type, 4, 4>   ;
using      umat22 =  mat_fixed<size_type,  2, 2>   ; using      umat33 =  mat_fixed<size_type,  3, 3>   ; using      umat44 =  mat_fixed<size_type,  4, 4>   ;
using      dmat22 =  mat_fixed<double,     2, 2>   ; using      dmat33 =  mat_fixed<double,     3, 3>   ; using      dmat44 =  mat_fixed<double,     4, 4>   ;
using      fmat22 =  mat_fixed<float,      2, 2>   ; using      fmat33 =  mat_fixed<float,      3, 3>   ; using      fmat44 =  mat_fixed<float,      4, 4>   ;
using   cx_fmat22 =  mat_fixed<cx_float,   2, 2>   ; using   cx_fmat33 =  mat_fixed<cx_float,   3, 3>   ; using   cx_fmat44 =  mat_fixed<cx_float,   4, 4>   ;
using   cx_dmat22 =  mat_fixed<cx_double,  2, 2>   ; using   cx_dmat33 =  mat_fixed<cx_double,  3, 3>   ; using   cx_dmat44 =  mat_fixed<cx_double,  4, 4>   ;

using    icube222 = cube_fixed<index_type, 2, 2, 2>; using    icube333 = cube_fixed<index_type, 3, 3, 3>; using    icube444 = cube_fixed<index_type, 4, 4, 4>;
using    ucube222 = cube_fixed<size_type,  2, 2, 2>; using    ucube333 = cube_fixed<size_type,  3, 3, 3>; using    ucube444 = cube_fixed<size_type,  4, 4, 4>;
using    dcube222 = cube_fixed<double,     2, 2, 2>; using    dcube333 = cube_fixed<double,     3, 3, 3>; using    dcube444 = cube_fixed<double,     4, 4, 4>;
using    fcube222 = cube_fixed<float,      2, 2, 2>; using    fcube333 = cube_fixed<float,      3, 3, 3>; using    fcube444 = cube_fixed<float,      4, 4, 4>;
using cx_fcube222 = cube_fixed<cx_float,   2, 2, 2>; using cx_fcube333 = cube_fixed<cx_float,   3, 3, 3>; using cx_fcube444 = cube_fixed<cx_float,   4, 4, 4>;
using cx_dcube222 = cube_fixed<cx_double,  2, 2, 2>; using cx_dcube333 = cube_fixed<cx_double,  3, 3, 3>; using cx_dcube444 = cube_fixed<cx_double,  4, 4, 4>;

// Value-expression types participate in NumCxx expression evaluation.
template <class ValExpr>                struct nc_is_val_expr                             : std::false_type {};
template <class Tp, class Ex, class Lp> struct nc_is_val_expr<       ndarray<Tp, Ex, Lp>> : std::true_type  {};
template <class Tp, class Ex, class Lp> struct nc_is_val_expr<   gslice_view<Tp, Ex, Lp>> : std::true_type  {};
template <class Tp>                     struct nc_is_val_expr<     mask_view<Tp        >> : std::true_type  {};
template <class Tp, class Ex, class Lp> struct nc_is_val_expr< indirect_view<Tp, Ex, Lp>> : std::true_type  {};
template <class ValExpr>                struct nc_is_val_expr<   nc_val_expr<ValExpr   >> : std::true_type  {};
template <class Op, class A0>           struct nc_is_val_expr<   nc_unary_op<Op, A0    >> : std::true_type  {};
template <class Op, class A0, class A1> struct nc_is_val_expr<  nc_binary_op<Op, A0, A1>> : std::true_type  {};

// Types with multidimensional extents provide shape information.
template <class Tp>                     struct nc_has_extents                             : std::false_type {};
template <class Tp, class Ex, class Lp> struct nc_has_extents<       ndarray<Tp, Ex, Lp>> : std::true_type  {};
template <class Tp, class Ex, class Lp> struct nc_has_extents<   gslice_view<Tp, Ex, Lp>> : std::true_type  {};
template <class Tp>                     struct nc_has_extents<     mask_view<Tp        >> : std::true_type  {};
template <class Tp, class Ex, class Lp> struct nc_has_extents< indirect_view<Tp, Ex, Lp>> : std::true_type  {};
template <class ValExpr>                struct nc_has_extents<   nc_val_expr<ValExpr   >> : nc_has_extents<std::remove_cvref_t<ValExpr>> {};
template <class Op, class A0>           struct nc_has_extents<   nc_unary_op<Op, A0    >> : nc_has_extents<std::remove_cvref_t<A0>     > {};
template <class Op, class A0, class A1> struct nc_has_extents<  nc_binary_op<Op, A0, A1>> : std::bool_constant<nc_has_extents<std::remove_cvref_t<A0>>::value  ||
                                                                                                               nc_has_extents<std::remove_cvref_t<A1>>::value> {};

template <class Tp> inline constexpr bool nc_is_val_expr_v = nc_is_val_expr<std::remove_cvref_t<Tp>>::value;
template <class Tp> inline constexpr bool nc_has_extents_v = nc_has_extents<std::remove_cvref_t<Tp>>::value;

// Array objects are owning arrays and views, as opposed to lazy expression nodes.
template <class Tp>                     struct nc_is_array_object                              : std::false_type {};
template <class Tp, class Ex, class Lp> struct nc_is_array_object<       ndarray<Tp, Ex, Lp>> : std::true_type  {};
template <class Tp, class Ex, class Lp> struct nc_is_array_object<   gslice_view<Tp, Ex, Lp>> : std::true_type  {};
template <class Tp>                     struct nc_is_array_object<     mask_view<Tp        >> : std::true_type  {};
template <class Tp, class Ex, class Lp> struct nc_is_array_object< indirect_view<Tp, Ex, Lp>> : std::true_type  {};
template <class Tp> inline constexpr bool nc_is_array_object_v = nc_is_array_object<std::remove_cvref_t<Tp>>::value;

// Value expressions support element-wise evaluation and have extents.
template <class Tp> concept  value_expression = nc_is_val_expr_v<Tp>;

// Value expressions whose element type is usable as a logical mask.
template <class Tp>
concept boolean_expression =
    value_expression<Tp> &&
    requires { typename std::remove_cvref_t<Tp>::value_type; } &&
    (std::same_as<typename std::remove_cvref_t<Tp>::value_type, bool> ||
     std::same_as<typename std::remove_cvref_t<Tp>::value_type, unsigned char>);

// Type traits and concepts used to distinguish scalar indexing from slicing operations.
// A slice specifier is a NumCxx slice, a scalar index, or any native selector accepted by submdspan.
template <class Tp>
concept integral_constant_like =
    requires { Tp::value; } &&
    std::is_integral_v<std::remove_cvref_t<decltype(Tp::value)>> &&
    !std::same_as<std::remove_cvref_t<decltype(Tp::value)>, bool> &&
    std::convertible_to<Tp, std::remove_cvref_t<decltype(Tp::value)>>;

template <class Tp>
concept scalar_index = (std::integral<std::remove_cvref_t<Tp>> &&
                        !std::same_as<std::remove_cvref_t<Tp>, bool>) ||
                       integral_constant_like<std::remove_cvref_t<Tp>>;

template <class Tp> struct is_extent_slice_type : std::false_type {};
template <class O, class E, class S> struct is_extent_slice_type<extent_slice<O, E, S>> : std::true_type {};
template <class Tp> inline constexpr bool is_extent_slice_type_v = is_extent_slice_type<std::remove_cvref_t<Tp>>::value;

template <class Tp> struct is_range_slice_type : std::false_type {};
template <class F, class L, class S> struct is_range_slice_type<range_slice<F, L, S>> : std::true_type {};
template <class Tp> inline constexpr bool is_range_slice_type_v = is_range_slice_type<std::remove_cvref_t<Tp>>::value;

template <class Tp, class = void>
struct is_pair_like_type : std::false_type {};
template <class Tp>
struct is_pair_like_type<Tp, std::void_t<decltype(std::tuple_size<Tp>::value)>>
    : std::bool_constant<std::tuple_size<Tp>::value == 2> {};

template <class Tp>
concept pair_like = is_pair_like_type<std::remove_cvref_t<Tp>>::value &&
                    requires(const std::remove_cvref_t<Tp>& value) {
                      std::get<0>(value);
                      std::get<1>(value);
                    };

namespace detail {
template <class Tp> struct pair_like_types {
  using type = std::pair<typename std::tuple_element<0, Tp>::type,
                         typename std::tuple_element<1, Tp>::type>;
};
} // namespace detail

template <class Tp>
concept pair_like_with_indices =
    pair_like<Tp> &&
    scalar_index<typename detail::pair_like_types<std::remove_cvref_t<Tp>>::type::first_type> &&
    scalar_index<typename detail::pair_like_types<std::remove_cvref_t<Tp>>::type::second_type>;

template <class Tp>
concept slice_specifier =
    scalar_index<Tp> || std::same_as<std::remove_cvref_t<Tp>, slice> ||
    std::same_as<std::remove_cvref_t<Tp>, detail::full_extent_t> ||
    is_extent_slice_type_v<Tp> || is_range_slice_type_v<Tp> || pair_like_with_indices<Tp>;
template <class Tp> concept index_array     = std::same_as<std::remove_cvref_t<Tp>, uvec>;

template <class... Idxs> concept all_scalar_indices   = (scalar_index<Idxs>  && ...);
template <class... Args> concept all_slice_specifiers = (slice_specifier<Args> && ...);

template <size_type Rank, class... Idxs> concept   elem_access_arguments = (all_scalar_indices<Idxs...> && sizeof...(Idxs) == Rank);
template <size_type Rank, class... Args> concept   gslice_view_arguments = (sizeof...(Args) > 0 && sizeof...(Args) <= Rank) && (
                                                                           (all_slice_specifiers<Args...> && !all_scalar_indices<Args...>) ||
                                                                           (all_scalar_indices<Args...> && sizeof...(Args) < Rank));
template <size_type Rank, class... Args> concept indirect_view_arguments = (sizeof...(Args) > 0 && sizeof...(Args) <= Rank) && (
                                                                          ((slice_specifier<Args> || index_array<Args>) && ...) &&
                                                                         (((index_array<Args> ? 1 : 0) + ... + 0) > 0));

namespace detail {

template <class Ex   > concept static_extents = requires { Ex::rank_dynamic(); } && (Ex::rank_dynamic() == 0);

template <class Lhs, class Rhs>
void check_shape_match(const Lhs &lhs, const Rhs &rhs) {
  using lhs_type = std::remove_cvref_t<Lhs>;
  using rhs_type = std::remove_cvref_t<Rhs>;

  if (lhs_type::rank() != rhs_type::rank())
    NUMCXX_THROW(std::invalid_argument,
                 "array operands must have identical shapes");

  for (typename lhs_type::rank_type r = 0; r < lhs_type::rank(); ++r) {
    if (lhs.extent(r) !=
        rhs.extent(static_cast<typename rhs_type::rank_type>(r)))
      NUMCXX_THROW(std::invalid_argument,
                   "array operands must have identical shapes");
  }
}

// Direct array/view assignment is buffered, like NumPy, so overlapping views
// and views with different coordinate mappings remain correct.
template <class Dst, class Src>
Dst &assign_array_values(Dst &dst, const Src &src) {
  check_shape_match(dst, src);
  using value_type = typename Dst::value_type;
  std::vector<value_type> values;
  values.reserve(src.size());
  for (size_type i = 0; i < src.size(); ++i)
    values.push_back(static_cast<value_type>(src.flat_unchecked(i)));
  for (size_type i = 0; i < src.size(); ++i)
    dst.flat_unchecked(i) = values[i];
  return dst;
}

template <class Array, class Tuple>
[[nodiscard]] constexpr decltype(auto)
apply_indices(Array &array, const Tuple &indices) {
  return std::apply(
      [&array](const auto &...args) -> decltype(auto) {
        return array(args...);
      },
      indices);
}

template <class Op, class Expr> auto make_unary_op(const Expr &);
template <class Tp> struct nc_unary_plus { Tp operator()(const Tp &x) const { return +x; } };
template <class Tp> struct nc_bit_not    { Tp operator()(const Tp &x) const { return ~x; } };

template <typename Tp, std::size_t Rank> struct nested_initializer_list        { using type = std::initializer_list<typename nested_initializer_list<Tp, Rank - 1>::type>; };
template <typename Tp                  > struct nested_initializer_list<Tp, 1> { using type = std::initializer_list<Tp>;                                                   };
template <typename Tp                  > struct nested_initializer_list<Tp, 0> { using type = std::initializer_list<Tp>;                                                   };
template <typename Tp, std::size_t Rank>  using nested_initializer_list_t = typename nested_initializer_list<Tp, Rank>::type;
} // namespace detail

// [numcxx.slice]
/// A NumPy-style slice `start:stop:step`
class slice {
private:
  std::optional<index_type> start_{};
  std::optional<index_type> stop_{};
                index_type  step_ = 1;

public:
  constexpr slice() = default;
  constexpr slice(std::optional<index_type> start,
                  std::optional<index_type> stop ,
                                index_type  step = 1) noexcept
      : start_(start), stop_(stop), step_(step) {
  }

  [[nodiscard]] constexpr                   bool is_valid() const noexcept { return step_ != 0; }
  [[nodiscard]] constexpr std::optional<index_type> start() const noexcept { return start_; }
  [[nodiscard]] constexpr std::optional<index_type> stop () const noexcept { return stop_ ; }
  [[nodiscard]] constexpr               index_type  step () const noexcept { return step_ ; }

  [[nodiscard]] friend constexpr bool operator==(const slice &x, const slice &y) noexcept {
    return x.start_ == y.start_ && x.stop_ == y.stop_ && x.step_ == y.step_;
  }
  [[nodiscard]] friend constexpr bool operator!=(const slice &x, const slice &y) noexcept {
    return !(x == y);
  }

public:
  // ---------------------------------------------------------------------------
  // Internal implementation support.
  //
  // Exposed for testing and other numcxx internals.
  // Not part of the stable public API and subject to change without notice.
  // ---------------------------------------------------------------------------

  struct normalized_slice {
    // Forward slice span [offset, offset + extent).
    size_type offset;
    size_type extent; // Span length, not the number of selected elements.
                      // to_submdspan_arg converts it to extent_slice's element count.
    size_type stride;

    // True when the original NumPy slice used a negative step.
    // std::extent_slice only represents forward slices.
    bool reversed;
  };
  [[nodiscard]] constexpr normalized_slice normalize(size_type dim_len) const noexcept;
};

// Precondition: is_valid() == true.
constexpr auto slice::normalize(size_type dim_len) const noexcept -> normalized_slice {
  const index_type len = static_cast<index_type>(dim_len);
  const bool reversed = step_ < 0;

  index_type start = 0, stop = 0;
  size_type offset = 0, extent = 0;

  // Compute the reversed magnitude in the unsigned domain, including step_ == min().
  // std::abs is not constexpr for integral types before C++23.
  const size_type stride =
      reversed ? static_cast<size_type>(-(step_ + 1)) + 1 : static_cast<size_type>(step_);

  if (len == 0)
    return {0, 0, stride, reversed};

  if (!reversed) {
    // Resolve the start index using NumPy forward-slice semantics.
    start = start_.value_or(0);
    if (start < 0)
      start += len;
    start = std::clamp(start, index_type(0), len);

    // Resolve the stop index using NumPy forward-slice semantics.
    stop = stop_.value_or(len);
    if (stop < 0)
      stop += len;
    stop = std::clamp(stop, index_type(0), len);

    // Convert [start, stop) to a forward slice span.
    bool empty_slice = start >= stop;
    offset = static_cast<size_type>(start);
    extent = static_cast<size_type>(empty_slice ? 0 : (stop - start));
  } else {
    // Resolve the start index using NumPy reverse-slice semantics.
    start = start_.value_or(len - 1);
    if (start < 0)
      start += len;
    // In reverse slices -1 is the sentinel "before the first element".
    // Preserve it for starts that fall below the beginning of the dimension.
    start = std::clamp(start, index_type(-1), len - 1);

    // Resolve the stop index.
    //
    // For reverse slices, an omitted stop uses the NumPy sentinel
    // value -1 ("one position before the beginning") and must be
    // preserved. A user-supplied negative stop is treated as a
    // regular negative index and converted relative to the end.
    if (stop_.has_value()) {
      stop = stop_.value();
      if (stop < 0)
        stop += len;
      stop = std::clamp(stop, index_type(-1), len - 1);
    } else {
      stop = -1;
    }

    // NumPy reverse slices are empty when start <= stop.
    bool empty_slice = start <= stop;
    if (empty_slice)
      offset = start < 0 ? 0 : static_cast<size_type>(start);
    else {
      // Compute the last index visited by the reverse slice.
      // This becomes the offset of the equivalent forward
      // slice span; the original ordering is restored later
      // using the reversed flag.
      const index_type n = static_cast<index_type>((start - stop - 1) / stride);
      offset = static_cast<size_type>(start + n * step_);
    }

    extent = static_cast<size_type>(empty_slice ? 0 : (start - stop));
  }

  return {offset, extent, stride, reversed};
}


// [numcxx.gslice_and_indirect]
/// Generalized N-dimensional basic slicing wrapper.
template <class... Args>
class gslice {
public:
  constexpr explicit gslice(std::remove_cvref_t<Args>... args) : arguments_(std::move(args)...) {}
  [[nodiscard]] constexpr const auto &arguments() const noexcept { return arguments_; }
private:
  std::tuple<std::remove_cvref_t<Args>...> arguments_;
};

/// Generalized N-dimensional fancy indexing wrapper (basic slicing + 1 uvec).
template <class... Args>
class indirect {
public:
  constexpr explicit indirect(std::remove_cvref_t<Args>... args) : arguments_(std::move(args)...) {}
  [[nodiscard]] constexpr const auto &arguments() const noexcept { return arguments_;}
private:
  std::tuple<std::remove_cvref_t<Args>...> arguments_;
};

// Deduce and store selector types by value.
template <class... Args> gslice(Args &&...) -> gslice<std::remove_cvref_t<Args>...>;
template <class... Args> indirect(Args &&...) -> indirect<std::remove_cvref_t<Args>...>;

// [numcxx.mdspan_desc]
namespace detail {
namespace indexing {

inline void check_index(index_type i, size_type size, const char* what) {
  const index_type n = static_cast<index_type>(size);
  if (i < -n || i >= n) {
    const std::string message = std::string(what) + ": index " +
                                std::to_string(i) + " out of bounds for size " +
                                std::to_string(size);
    NUMCXX_THROW(std::out_of_range, message);
  }
}

template <class Extents, class... Idxs>
constexpr void check_element_indices(const Extents& extents, Idxs&&... idxs) {
  const std::array<index_type, Extents::rank()> indices{static_cast<index_type>(idxs)...};
  for (size_type i = 0; i < Extents::rank(); ++i) {
    const index_type dim_len = static_cast<index_type>(extents.extent(i));
    const index_type idx = indices[i];
    if (idx < -dim_len || idx >= dim_len) {
      const std::string message = "index " + std::to_string(idx) +
                                  " is out of bounds for axis " + std::to_string(i) +
                                  " with size " + std::to_string(dim_len);
      NUMCXX_THROW(std::out_of_range, message);
    }
  }
}

inline void check_slice_step(const slice& s) {
  if (!s.is_valid())
    NUMCXX_THROW(std::invalid_argument, "slice step must not be zero");
}

inline void check_indirect_index(size_type index, size_type dim_len) {
  if (index >= dim_len) {
    const std::string message = "indirect_view index " + std::to_string(index) +
                                " out of bounds for size " + std::to_string(dim_len);
    NUMCXX_THROW(std::out_of_range, message);
  }
}

[[nodiscard]] constexpr size_type normalize_index(index_type idx, size_type dim_len, bool reversed = false) noexcept {
  const index_type len = static_cast<index_type>(dim_len);
  const index_type res = (idx < 0) ? idx + len : idx;
  const size_type n = static_cast<size_type>(res);
  return reversed ? dim_len - 1 - n : n;
}

[[nodiscard]] constexpr size_type reverse_index(size_type idx, size_type dim_len, bool reversed = false) noexcept {
  return reversed ? dim_len - 1 - idx : idx;
}

struct axis_selection {
  size_type start = 0;
  size_type step = 1;
  size_type extent = 0;
  bool reversed = false;
};

inline axis_selection make_axis_selection(const slice& s, size_type dim_len, bool src_reversed) {
  check_slice_step(s);
  const auto normalized = s.normalize(dim_len);
  size_type start = normalized.offset;
  if (src_reversed && normalized.extent != 0) {
    const size_type steps = (normalized.extent - 1) / normalized.stride;
    const size_type last = normalized.offset + steps * normalized.stride;
    start = (dim_len - 1) - last;
  }
  const size_type extent = normalized.extent / normalized.stride +
                           (normalized.extent % normalized.stride != 0);
  return {start, normalized.stride, extent, normalized.reversed != src_reversed};
}

inline axis_selection make_axis_selection(::numcxx::detail::full_extent_t, size_type dim_len,
                                          bool src_reversed) {
  return {0, 1, dim_len, src_reversed};
}

template <class First, class Last, class Stride>
axis_selection make_forward_range_selection(const First& first_value, const Last& last_value,
                                            const Stride& stride_value, size_type dim_len,
                                            bool src_reversed) {
  const index_type first = static_cast<index_type>(first_value);
  const index_type last = static_cast<index_type>(last_value);
  const index_type stride = static_cast<index_type>(stride_value);
  if (first < 0)
    NUMCXX_THROW(std::invalid_argument, "range start must be non-negative");
  if (last < 0)
    NUMCXX_THROW(std::invalid_argument, "range end must be non-negative");
  if (first > last)
    NUMCXX_THROW(std::invalid_argument, "range start must not exceed range end");
  if (stride <= 0)
    NUMCXX_THROW(std::invalid_argument, "range stride must be positive");
  if (static_cast<size_type>(last) > dim_len)
    NUMCXX_THROW(std::invalid_argument, "range out of bounds");

  const size_type first_index = static_cast<size_type>(first);
  const size_type last_index = static_cast<size_type>(last);
  const size_type step = static_cast<size_type>(stride);
  const size_type span = last_index - first_index;
  const size_type count = span == 0 ? 0 : 1 + (span - 1) / step;
  size_type start = first_index;
  if (src_reversed) {
    if (count == 0) {
      start = dim_len - first_index;
    } else {
      const size_type last_selected = first_index + (count - 1) * step;
      start = (dim_len - 1) - last_selected;
    }
  }
  return {start, step, count, src_reversed};
}

template <class First, class Last, class Stride>
axis_selection make_axis_selection(const ::numcxx::range_slice<First, Last, Stride>& selection,
                                   size_type dim_len, bool src_reversed) {
  return make_forward_range_selection(selection.first, selection.last, selection.stride, dim_len,
                                      src_reversed);
}

template <class Pair>
  requires pair_like_with_indices<Pair>
axis_selection make_axis_selection(const Pair& selection, size_type dim_len, bool src_reversed) {
  auto [first, last] = selection;
  return make_forward_range_selection(first, last, size_type{1}, dim_len, src_reversed);
}

template <class Offset, class Extent, class Stride>
axis_selection make_axis_selection(const ::numcxx::extent_slice<Offset, Extent, Stride>& selection,
                                   size_type dim_len, bool src_reversed) {
  const index_type offset_value = static_cast<index_type>(selection.offset);
  const index_type extent_value = static_cast<index_type>(selection.extent);
  const index_type stride_value = static_cast<index_type>(selection.stride);
  if (offset_value < 0)
    NUMCXX_THROW(std::invalid_argument, "extent_slice offset must be non-negative");
  if (extent_value < 0)
    NUMCXX_THROW(std::invalid_argument, "extent_slice extent must be non-negative");
  if (stride_value <= 0)
    NUMCXX_THROW(std::invalid_argument, "extent_slice stride must be positive");

  const size_type start_index = static_cast<size_type>(offset_value);
  const size_type count = static_cast<size_type>(extent_value);
  const size_type step = static_cast<size_type>(stride_value);
  if (start_index > dim_len)
    NUMCXX_THROW(std::invalid_argument, "extent_slice is out of bounds");
  if (count != 0 &&
      (start_index >= dim_len || count - 1 > (dim_len - 1 - start_index) / step))
    NUMCXX_THROW(std::invalid_argument, "extent_slice is out of bounds");

  size_type start = start_index;
  if (src_reversed) {
    if (count == 0) {
      start = dim_len - start_index;
    } else {
      const size_type last_selected = start_index + (count - 1) * step;
      start = (dim_len - 1) - last_selected;
    }
  }
  return {start, step, count, src_reversed};
}

template <class MdSpan>
class mdspan_desc {
public:
  using mdspan_type = MdSpan;
  using element_type  = typename mdspan_type::element_type;
  using extents_type  = typename mdspan_type::extents_type;
  using layout_type   = typename mdspan_type::layout_type;
  using accessor_type = typename mdspan_type::accessor_type;

  static constexpr size_type rank = MdSpan::extents_type::rank();

  constexpr mdspan_desc(MdSpan src, std::array<bool, rank> reverse_dims = {})
      : src_(std::move(src)),
        reverse_dims_(reverse_dims),
        has_reversed_dim_(std::any_of(reverse_dims_.begin(), reverse_dims_.end(), [](bool b) { return b; })),
        flat_contiguous_(init_flat_contiguous()) {}

  [[nodiscard]] constexpr const mdspan_type& source() const noexcept { return src_; }
  [[nodiscard]] constexpr       mdspan_type& source()       noexcept { return src_; }
  [[nodiscard]] constexpr const std::array<bool, rank>& reverse_dims() const noexcept { return reverse_dims_; }
  [[nodiscard]] constexpr bool has_reversed_dim() const noexcept { return has_reversed_dim_; }
  [[nodiscard]] constexpr         size_type  extent(size_type axis) const noexcept { return static_cast<size_type>(src_.extent(axis)); }

  [[nodiscard]] constexpr bool   is_flat_contiguous() const noexcept { return flat_contiguous_; }

  template <class... Idxs> requires (sizeof...(Idxs) == rank)
  constexpr void check_indices(Idxs&&... idxs) const {
    check_element_indices(src_.extents(), std::forward<Idxs>(idxs)...);
  }

  template <class... Idxs> requires (sizeof...(Idxs) == rank)
  [[nodiscard]] constexpr decltype(auto) get_element(Idxs&&... idxs) const {
    const auto helper = [&]<std::size_t... Is>(std::index_sequence<Is...>) -> decltype(auto) {
      return src_(normalize_index(static_cast<index_type>(idxs),
                                  static_cast<size_type>(src_.extent(Is)),
                                  reverse_dims_[Is])...); };
    return helper(std::make_index_sequence<rank>{});
  }

  template <class... Idxs> requires (sizeof...(Idxs) == rank)
  [[nodiscard]] constexpr decltype(auto) get_element_unchecked(Idxs&&... idxs) const {
    const auto helper = [&]<std::size_t... Is>(std::index_sequence<Is...>) -> decltype(auto) {
      return src_(  reverse_index(static_cast<size_type>(idxs),
                                  static_cast<size_type>(src_.extent(Is)),
                                  reverse_dims_[Is])...); };
    return helper(std::make_index_sequence<rank>{});
  }

  [[nodiscard]] constexpr size_type flat_offset(size_type i) const noexcept { return calc_flat_offset(i); }

  [[nodiscard]] constexpr decltype(auto) get_flat_unchecked  (size_type i) const { return src_.accessor().access(src_.data_handle(), calc_flat_offset(i)); }
  [[nodiscard]] constexpr decltype(auto) get_flat_unchecked  (size_type i)       { return src_.accessor().access(src_.data_handle(), calc_flat_offset(i)); }

private:
  [[nodiscard]] constexpr bool init_flat_contiguous() const noexcept {
    if constexpr (rank == 0) { return true; }
    else if constexpr (!std::same_as<accessor_type, detail::default_accessor<element_type>>) {
      return false;
    } else {
      if (src_.size() <= 1)
        return true;
      if (!src_.mapping().is_exhaustive())
        return false;
      for (size_type r = 0; r < extents_type::rank(); ++r)
        if (reverse_dims_[r] && src_.extent(r) > 1)
          return false;
      size_type expected_stride = 1;
      auto check_dim = [&](size_type r) constexpr {
        if (src_.extent(r) > 1 && src_.stride(r) != expected_stride)
          return false;
        expected_stride *= src_.extent(r);
        return true;
      };

      if constexpr (std::same_as<default_layout, layout_right>) {
        for (size_type r = extents_type::rank(); r-- > 0;)
          if (!check_dim(r))
            return false;
      } else {
        for (size_type r = 0; r < extents_type::rank(); ++r)
          if (!check_dim(r))
            return false;
      }

      return true;
    }
  }

  size_type calc_flat_offset(size_type i) const noexcept {
    if constexpr (rank == 0) { return 0; }
    else {
      size_type offset = 0, remaining = i;
      auto process_dim = [&](size_type r) {
        const size_type dim_len = extent(r);
        size_type idx = remaining % dim_len;
        if (reverse_dims_[r])
          idx = dim_len - 1 - idx;
        offset += idx * src_.stride(r);
        remaining /= dim_len;
      };
      if constexpr (std::same_as<default_layout, layout_right>) {
        for (size_type r = rank; r-- > 0;)
          process_dim(r);
      } else {
        for (size_type r = 0; r < rank; ++r)
          process_dim(r);
      }
      return offset;
    }
  }

  mdspan_type src_;
  std::array<bool, rank> reverse_dims_{};
  bool has_reversed_dim_ = false;
  bool flat_contiguous_ = init_flat_contiguous();
};

}
}

template <typename Layout = default_layout, typename Extents>
std::array<size_type, Extents::rank()>
unravel_index(size_type i, const Extents &extents);

template <typename Layout, typename Extents>
std::array<size_type, Extents::rank()> unravel_index(size_type i, const Extents& extents) {
  constexpr std::size_t rank = Extents::rank();
  std::array<size_type, rank> idx{};

  if constexpr (std::same_as<Layout, layout_right>) {
    // row-major ('C')
    for (std::size_t r = rank; r-- > 0;) {
      idx[r] = i % extents.extent(r);
      i /= extents.extent(r);
    }
  } else {
    // column-major ('F')
    for (std::size_t r = 0; r < rank; ++r) {
      idx[r] = i % extents.extent(r);
      i /= extents.extent(r);
    }
  }

  return idx;
}

// [numcxx.reduction]
namespace detail {
template <class Tp> struct reduction_mean_type {
  using type = std::conditional_t<std::integral<Tp>, double, Tp>;
  using real_type = type;
};
template <class Tp> struct reduction_mean_type<std::complex<Tp>> {
  using type = std::complex<Tp>;
  using real_type = Tp;
};
template <class Tp>
using reduction_mean_type_t = typename reduction_mean_type<Tp>::type;
template <class Tp>
using reduction_real_type_t = typename reduction_mean_type<Tp>::real_type;

template <class Tp>
bool reduction_less(const Tp &lhs, const Tp &rhs) {
  if constexpr (requires { lhs.real(); lhs.imag(); }) {
    const bool lhs_real_nan = std::isnan(lhs.real());
    const bool rhs_real_nan = std::isnan(rhs.real());
    if (lhs_real_nan != rhs_real_nan)
      return !lhs_real_nan;
    if (!lhs_real_nan && lhs.real() != rhs.real())
      return lhs.real() < rhs.real();

    const bool lhs_imag_nan = std::isnan(lhs.imag());
    const bool rhs_imag_nan = std::isnan(rhs.imag());
    if (lhs_imag_nan != rhs_imag_nan)
      return !lhs_imag_nan;
    return !lhs_imag_nan && lhs.imag() < rhs.imag();
  } else {
    return lhs < rhs;
  }
}

template <class Expr> typename Expr::value_type reduce_sum(const Expr& expr) {
  using value_type = typename Expr::value_type;
  value_type result{};
  if constexpr (requires { expr.data(); }) {
    for (size_type i = 0; i < expr.size(); ++i)
      result += expr.data()[i];
  } else {
    for (size_type i = 0; i < expr.size(); ++i)
      result += expr.flat_unchecked(i);
  }
  return result;
}

template <class Expr> typename Expr::value_type reduce_prod(const Expr& expr) {
  using value_type = typename Expr::value_type;
  value_type result{1};
  if constexpr (requires { expr.data(); }) {
    for (size_type i = 0; i < expr.size(); ++i)
      result *= expr.data()[i];
  } else {
    for (size_type i = 0; i < expr.size(); ++i)
      result *= expr.flat_unchecked(i);
  }
  return result;
}

template <class Expr> typename Expr::value_type reduce_min(const Expr& expr) {
  using value_type = typename Expr::value_type;
  if (expr.empty())
    return value_type{};
  if constexpr (requires { expr.data(); }) {
    return *std::min_element(expr.data(), expr.data() + expr.size());
  } else {
    value_type result = expr.flat_unchecked(0);
    for (size_type i = 1; i < expr.size(); ++i) {
      const value_type value = expr.flat_unchecked(i);
      if (value < result)
        result = value;
    }
    return result;
  }
}

template <class Expr> typename Expr::value_type reduce_max(const Expr& expr) {
  using value_type = typename Expr::value_type;
  if (expr.empty())
    return value_type{};
  if constexpr (requires { expr.data(); }) {
    return *std::max_element(expr.data(), expr.data() + expr.size());
  } else {
    value_type result = expr.flat_unchecked(0);
    for (size_type i = 1; i < expr.size(); ++i) {
      const value_type value = expr.flat_unchecked(i);
      if (result < value)
        result = value;
    }
    return result;
  }
}

template <class Expr> reduction_mean_type_t<typename Expr::value_type> reduce_mean(const Expr& expr) {
  using value_type = typename Expr::value_type;
  using result_type = reduction_mean_type_t<value_type>;
  if (expr.size() == 0)
    NUMCXX_THROW(std::runtime_error, "ndarray::mean(): cannot reduce an empty array");
  result_type total{};
  for (size_type i = 0; i < expr.size(); ++i)
    total += static_cast<result_type>(expr.flat_unchecked(i));
  return total / static_cast<result_type>(expr.size());
}

template <class Expr> reduction_real_type_t<typename Expr::value_type> reduce_var(const Expr& expr) {
  using value_type = typename Expr::value_type;
  using mean_type = reduction_mean_type_t<value_type>;
  using result_type = reduction_real_type_t<value_type>;
  if (expr.size() == 0)
    NUMCXX_THROW(std::runtime_error, "ndarray::var(): cannot reduce an empty array");
  const mean_type average = reduce_mean(expr);
  result_type total{};
  for (size_type i = 0; i < expr.size(); ++i) {
    const mean_type delta = static_cast<mean_type>(expr.flat_unchecked(i)) - average;
    const result_type magnitude = static_cast<result_type>(std::abs(delta));
    total += magnitude * magnitude;
  }
  return total / static_cast<result_type>(expr.size());
}

template <class Expr> reduction_real_type_t<typename Expr::value_type> reduce_std(const Expr& expr) {
  if (expr.size() == 0)
    NUMCXX_THROW(std::runtime_error, "ndarray::std(): cannot reduce an empty array");
  return std::sqrt(reduce_var(expr));
}

template <class Expr> bool reduce_any(const Expr& expr) {
  for (size_type i = 0; i < expr.size(); ++i) {
    const auto value = expr.flat_unchecked(i);
    if constexpr (requires {
                    value.real();
                    value.imag();
                  }) {
      if (value.real() != 0 || value.imag() != 0)
        return true;
    } else if (static_cast<bool>(value)) {
      return true;
    }
  }
  return false;
}

template <class Expr> bool reduce_all(const Expr& expr) {
  for (size_type i = 0; i < expr.size(); ++i) {
    const auto value = expr.flat_unchecked(i);
    if constexpr (requires {
                    value.real();
                    value.imag();
                  }) {
      if (value.real() == 0 && value.imag() == 0)
        return false;
    } else if (!static_cast<bool>(value)) {
      return false;
    }
  }
  return true;
}

template <class Expr> typename Expr::size_type reduce_argmin(const Expr& expr) {
  using size_type = typename Expr::size_type;
  if (expr.size() == 0)
    NUMCXX_THROW(std::runtime_error, "ndarray::argmin(): cannot reduce an empty array");
  size_type result = 0;
  for (size_type i = 1; i < expr.size(); ++i)
    if (reduction_less(expr.flat_unchecked(i), expr.flat_unchecked(result)))
      result = i;
  return result;
}

template <class Expr> typename Expr::size_type reduce_argmax(const Expr& expr) {
  using size_type = typename Expr::size_type;
  if (expr.size() == 0)
    NUMCXX_THROW(std::runtime_error, "ndarray::argmax(): cannot reduce an empty array");
  size_type result = 0;
  for (size_type i = 1; i < expr.size(); ++i)
    if (reduction_less(expr.flat_unchecked(result), expr.flat_unchecked(i)))
      result = i;
  return result;
}

} // namespace detail

// [numcxx.ndarray]
namespace detail {
template <class Ex>          struct static_extents_size;
template <size_type... Dims> struct static_extents_size<numcxx::extents<Dims...>> : std::integral_constant<size_type, (Dims * ... * size_type{1})> {};

template <class Tp, class Ex, bool = static_extents<Ex>> struct mdarray_container_selector;
template <class Tp, class Ex> struct mdarray_container_selector<Tp, Ex, true > { using type = std::array <Tp, static_extents_size<Ex>::value>; };
template <class Tp, class Ex> struct mdarray_container_selector<Tp, Ex, false> { using type = std::vector<Tp>                                ; };
template <class Tp, class Ex> using  mdarray_container_t = typename mdarray_container_selector<Tp, Ex>::type;
} // namespace detail

// Forward declarations of the indexing helpers called by the view-producing members below.
namespace detail {
namespace indexing {
template <std::size_t Rank, typename MdSpan, typename... Args>
[[nodiscard]] auto make_gslice_view_padded(MdSpan&&, Args&&...);
template <std::size_t Rank, typename MdSpan, std::size_t N, typename... Args>
[[nodiscard]] auto make_gslice_view_padded_with_reverse_dims(MdSpan&&, const std::array<bool, N>&, Args&&...);
template <std::size_t Rank, typename MdSpan, typename... Args>
[[nodiscard]] auto make_indirect_view_padded(MdSpan&&, Args&&...);
template <std::size_t Rank, typename MdSpan, std::size_t N, typename... Args>
[[nodiscard]] auto make_indirect_view_padded_with_reverse_dims(MdSpan&&, const std::array<bool, N>&, Args&&...);
template <size_type Rank, class View, class... Args>
auto make_indirect_view_from_indirect(View&, Args&&...);
} // namespace indexing
} // namespace detail

template <class ElementType, class Extents, class LayoutPolicy = default_layout>
class ndarray {
public:
  // element
  using element_type = ElementType;
  using   value_type = std::remove_cv_t<element_type>;

  // extents
  using extents_type = Extents;
  using   index_type = typename extents_type::index_type;
  using    size_type = typename extents_type::size_type;
  using    rank_type = typename extents_type::rank_type;

  // layout
  using  layout_type = LayoutPolicy;
  using mapping_type = typename layout_type::template mapping<extents_type>;

  // mdspan
  using const_mdspan_type = detail::mdspan<const element_type, extents_type, layout_type>;
  using       mdspan_type = detail::mdspan<      element_type, extents_type, layout_type>;

  // mdarray
  using mdarray_type = detail::mdarray<value_type, extents_type, layout_type,
      detail::mdarray_container_t<value_type, extents_type>>;

  // reference
  using const_reference = typename const_mdspan_type::reference;
  using       reference = typename       mdspan_type::reference;

  // pointer
  using const_pointer   = const element_type *;
  using       pointer   =       element_type *;

  // iterator: contiguous storage iterator
  using const_iterator  = const_pointer;
  using       iterator  =       pointer;

  static constexpr  rank_type  rank        (           )       noexcept { return extents_type::rank()          ; }
  static constexpr  rank_type  rank_dynamic(           )       noexcept { return extents_type::rank_dynamic()  ; }
  static constexpr  size_type static_extent(rank_type r)       noexcept { return extents_type::static_extent(r); }
         constexpr index_type        extent(rank_type r) const noexcept { return elem_.extent(r)               ; }

  //--------------------------------------------------------------------------------
  // [numcxx.ndarray.cons], ndarray constructors, destructor, and assignment

  // construct/destroy:
  constexpr ndarray() = default;
  constexpr ndarray(const ndarray &v) = default;
  constexpr ndarray(ndarray &&v) noexcept = default;
  template <class... SizeTypes> explicit constexpr ndarray(SizeTypes... dyn_exts) : elem_(Extents(dyn_exts...)) {}
  template <value_expression Expr>
    requires (!std::same_as<std::remove_cvref_t<Expr>,
                            ndarray<ElementType, Extents, LayoutPolicy>> &&
              (std::remove_cvref_t<Expr>::rank() == Extents::rank()))
  ndarray(const Expr &expr)
      : elem_(make_expression_storage(expr, std::make_index_sequence<extents_type::rank()>{})) {
    *this = expr;
  }
  ndarray(detail::nested_initializer_list_t<element_type, extents_type::rank()> list);

  ~ndarray() = default;

  // assignment:
  constexpr ndarray &operator=(const ndarray&  v)          = default;
  constexpr ndarray &operator=(      ndarray&& v) noexcept = default;
  ndarray& operator=(detail::nested_initializer_list_t<value_type, extents_type::rank()> list);

  // N-dimensional element access.
  // operator[] is unchecked and does not support negative indices.
  // without multidimensional subscripting (C++23), it is available only for rank == 1.
#if defined(__cpp_multidimensional_subscript) && __cpp_multidimensional_subscript >= 202211L
  template <class... Idxs> requires elem_access_arguments<rank(), Idxs...>
  [[nodiscard]] const_reference operator[]  (Idxs&&... idxs) const { return elem_(static_cast<size_type>(idxs)...); }
  template <class... Idxs> requires elem_access_arguments<rank(), Idxs...>
  [[nodiscard]]       reference operator[]  (Idxs&&... idxs)       { return elem_(static_cast<size_type>(idxs)...); }
#else
  [[nodiscard]] const_reference operator[]     (size_type i) const requires (rank() == 1)        { return elem_(i); }
  [[nodiscard]]       reference operator[]     (size_type i)       requires (rank() == 1)        { return elem_(i); }
#endif
  // operator() checks bounds and supports negative indices.
  template <class... Idxs> requires elem_access_arguments<rank(), Idxs...>
  [[nodiscard]] const_reference operator()  (Idxs&&... idxs) const {
    detail::indexing::check_element_indices(extents(), idxs...);
    return element_at(idxs...);
  }
  template <class... Idxs> requires elem_access_arguments<rank(), Idxs...>
  [[nodiscard]]       reference operator()  (Idxs&&... idxs) {
    detail::indexing::check_element_indices(extents(), idxs...);
    return element_at(idxs...);
  }

  // flattened element access in default_layout order, independent of physical storage layout.
  // flat_unchecked() is unchecked and does not support negative indices.
  [[nodiscard]] const_reference flat_unchecked( size_type i) const {
    if constexpr (is_flat_contiguous()) {
      return data()[i];
    } else {
      const auto indices = unravel_index<default_layout>(i, extents());
      return std::apply([this](auto... idx) -> const_reference {
        return elem_(static_cast<size_type>(idx)...);
      }, indices);
    }
  }
  [[nodiscard]]       reference flat_unchecked( size_type i) {
    if constexpr (is_flat_contiguous()) {
      return data()[i];
    } else {
      const auto indices = unravel_index<default_layout>(i, extents());
      return std::apply([this](auto... idx) -> reference {
        return elem_(static_cast<size_type>(idx)...);
      }, indices);
    }
  }
  // flat() checks bounds and supports negative indices.
  [[nodiscard]] const_reference flat          (index_type i) const { detail::indexing::check_index(i, size(), "ndarray::flat"); return flat_unchecked(detail::indexing::normalize_index(i, size()))  ; }
  [[nodiscard]]       reference flat          (index_type i)       { detail::indexing::check_index(i, size(), "ndarray::flat"); return flat_unchecked(detail::indexing::normalize_index(i, size()))  ; }

  // basic slicing using a NumCxx slice, a scalar index, or a native submdspan selector.
  template <class... Args> requires gslice_view_arguments<Extents::rank(), Args...>
  [[nodiscard]] auto operator()(Args&&... args) const {
    return detail::indexing::make_gslice_view_padded<Extents::rank()>(to_mdspan(), std::forward<Args>(args)...);
  }
  template <class... Args> requires gslice_view_arguments<Extents::rank(), Args...>
  [[nodiscard]] auto operator()(Args&&... args) {
    return detail::indexing::make_gslice_view_padded<Extents::rank()>(to_mdspan(), std::forward<Args>(args)...);
  }
  template <class... Args> requires gslice_view_arguments<Extents::rank(), Args...>
  [[nodiscard]] auto operator[](const gslice<Args...>&        gs) const { return  detail::apply_indices(*this, gs.arguments()); }
  template <class... Args> requires gslice_view_arguments<Extents::rank(), Args...>
  [[nodiscard]] auto operator[](const gslice<Args...>&        gs)       { return  detail::apply_indices(*this, gs.arguments()); }
  [[nodiscard]] auto operator[](const  slice         &         s) const { return                       (*this)[     gslice(s)]; }
  [[nodiscard]] auto operator[](const  slice         &         s)       { return                       (*this)[     gslice(s)]; }

  // fancy indexing using slice specifiers and one or more index arrays.
  template <class... Args> requires indirect_view_arguments<Extents::rank(), Args...>
  [[nodiscard]] auto operator()(Args&&... args) const {
    return detail::indexing::make_indirect_view_padded<Extents::rank()>(to_mdspan(), std::forward<Args>(args)...);
  }
  template <class... Args> requires indirect_view_arguments<Extents::rank(), Args...>
  [[nodiscard]] auto operator()(Args&&... args) {
    return detail::indexing::make_indirect_view_padded<Extents::rank()>(to_mdspan(), std::forward<Args>(args)...);
  }
  template <class... Args> requires indirect_view_arguments<Extents::rank(), Args...>
  [[nodiscard]] auto operator[](const indirect<Args...>&        ix) const { return  detail::apply_indices(*this, ix.arguments()); }
  template <class... Args> requires indirect_view_arguments<Extents::rank(), Args...>
  [[nodiscard]] auto operator[](const indirect<Args...>&        ix)       { return  detail::apply_indices(*this, ix.arguments()); }
  [[nodiscard]] auto operator[](const     uvec         &         x) const { return                       (*this)[   indirect(x)]; }
  [[nodiscard]] auto operator[](const     uvec         &         x)       { return                       (*this)[   indirect(x)]; }

  // mask indexing using a boolean expression.
  template <boolean_expression BoolExpr>
  [[nodiscard]] mask_view<const element_type> operator[](BoolExpr &&expr) const {
    if (expr.size() != size())
    NUMCXX_THROW(std::invalid_argument, "mask size must match array size");
    const auto span = to_mdspan();
    auto offsets = resolve_mask_offsets(span, expr);
    return mask_view<const element_type>(span, std::move(offsets));
  }
  template <boolean_expression BoolExpr>
  [[nodiscard]] mask_view<      element_type> operator[](BoolExpr &&expr)       {
    if (expr.size() != size())
    NUMCXX_THROW(std::invalid_argument, "mask size must match array size");
    const auto span = to_mdspan();
    auto offsets = resolve_mask_offsets(span, expr);
    return mask_view<      element_type>(span, std::move(offsets));
  }

  // unary operators:
  auto operator+() const { return apply_unary_op<detail::nc_unary_plus>(); }
  auto operator-() const { return apply_unary_op<std::negate>          (); }
  auto operator~() const { return apply_unary_op<detail::nc_bit_not>   (); }
  auto operator!() const { return apply_unary_op<std::logical_not>     (); }

  // computed assignment:
  ndarray &operator=  (const value_type &x) { return apply_scalar_op([](value_type &a, value_type b) { a = b  ; }, x); }
  ndarray &operator+= (const value_type &x) { return apply_scalar_op([](value_type &a, value_type b) { a += b ; }, x); }
  ndarray &operator-= (const value_type &x) { return apply_scalar_op([](value_type &a, value_type b) { a -= b ; }, x); }
  ndarray &operator*= (const value_type &x) { return apply_scalar_op([](value_type &a, value_type b) { a *= b ; }, x); }
  ndarray &operator/= (const value_type &x) { return apply_scalar_op([](value_type &a, value_type b) { a /= b ; }, x); }
  ndarray &operator%= (const value_type &x) { return apply_scalar_op([](value_type &a, value_type b) { a %= b ; }, x); }
  ndarray &operator&= (const value_type &x) { return apply_scalar_op([](value_type &a, value_type b) { a &= b ; }, x); }
  ndarray &operator|= (const value_type &x) { return apply_scalar_op([](value_type &a, value_type b) { a |= b ; }, x); }
  ndarray &operator^= (const value_type &x) { return apply_scalar_op([](value_type &a, value_type b) { a ^= b ; }, x); }
  ndarray &operator<<=(const value_type &x) { return apply_scalar_op([](value_type &a, value_type b) { a <<= b; }, x); }
  ndarray &operator>>=(const value_type &x) { return apply_scalar_op([](value_type &a, value_type b) { a >>= b; }, x); }

  template <value_expression Expr> ndarray &operator=  (const Expr &v) { return apply_expr_op([](value_type& a, value_type b) { a = b  ; }, v); }
  template <value_expression Expr> ndarray &operator+= (const Expr &v) { return apply_expr_op([](value_type& a, value_type b) { a += b ; }, v); }
  template <value_expression Expr> ndarray &operator-= (const Expr &v) { return apply_expr_op([](value_type& a, value_type b) { a -= b ; }, v); }
  template <value_expression Expr> ndarray &operator*= (const Expr &v) { return apply_expr_op([](value_type& a, value_type b) { a *= b ; }, v); }
  template <value_expression Expr> ndarray &operator/= (const Expr &v) { return apply_expr_op([](value_type& a, value_type b) { a /= b ; }, v); }
  template <value_expression Expr> ndarray &operator%= (const Expr &v) { return apply_expr_op([](value_type& a, value_type b) { a %= b ; }, v); }
  template <value_expression Expr> ndarray &operator&= (const Expr &v) { return apply_expr_op([](value_type& a, value_type b) { a &= b ; }, v); }
  template <value_expression Expr> ndarray &operator|= (const Expr &v) { return apply_expr_op([](value_type& a, value_type b) { a |= b ; }, v); }
  template <value_expression Expr> ndarray &operator^= (const Expr &v) { return apply_expr_op([](value_type& a, value_type b) { a ^= b ; }, v); }
  template <value_expression Expr> ndarray &operator<<=(const Expr &v) { return apply_expr_op([](value_type& a, value_type b) { a <<= b; }, v); }
  template <value_expression Expr> ndarray &operator>>=(const Expr &v) { return apply_expr_op([](value_type& a, value_type b) { a >>= b; }, v); }

  // observers
  [[nodiscard]] constexpr          size_type     size() const noexcept { return elem_.size()   ; }
  [[nodiscard]] constexpr               bool    empty() const noexcept { return size() == 0    ; }
  [[nodiscard]] constexpr const extents_type& extents() const noexcept { return elem_.extents(); }
  [[nodiscard]] constexpr      const_pointer     data() const noexcept { return elem_.data()   ; }
  [[nodiscard]] constexpr            pointer     data()       noexcept { return elem_.data()   ; }

  // Contiguous storage iteration. For the default layout this is the same order as flat();
  // for other layouts it follows physical storage order.
  [[nodiscard]] constexpr       iterator begin()       noexcept { return data(); }
  [[nodiscard]] constexpr       iterator end()         noexcept { return data() + size(); }
  [[nodiscard]] constexpr const_iterator begin() const noexcept { return data(); }
  [[nodiscard]] constexpr const_iterator end()   const noexcept { return data() + size(); }
  [[nodiscard]] constexpr const_iterator cbegin() const noexcept { return begin(); }
  [[nodiscard]] constexpr const_iterator cend()   const noexcept { return end(); }

  [[nodiscard]] static constexpr bool is_always_unique     () noexcept { return true; }
  [[nodiscard]] static constexpr bool is_always_exhaustive () noexcept { return true; }
  [[nodiscard]] static constexpr bool is_always_strided    () noexcept { return true; }
  [[nodiscard]]        constexpr bool is_unique            () const    { return true; }
  [[nodiscard]]        constexpr bool is_exhaustive        () const    { return true; }
  [[nodiscard]]        constexpr bool is_strided           () const    { return true; }
  [[nodiscard]] constexpr  index_type stride(rank_type     r) const    { return elem_.stride(r); }

  // mdspan interoperability
         constexpr  const_mdspan_type                to_mdspan() const noexcept { return elem_.to_mdspan(); }
         constexpr        mdspan_type                to_mdspan()       noexcept { return elem_.to_mdspan(); }

  // member functions:
  void swap(ndarray &v) noexcept { std::swap(elem_, v.elem_); }

  [[nodiscard]] value_type sum() const { return detail::reduce_sum(*this); }
  [[nodiscard]] value_type min() const { return detail::reduce_min(*this); }
  [[nodiscard]] value_type max() const { return detail::reduce_max(*this); }
  [[nodiscard]] value_type prod() const { return detail::reduce_prod(*this); }
  [[nodiscard]] detail::reduction_mean_type_t<value_type> mean() const { return detail::reduce_mean(*this); }
  [[nodiscard]] detail::reduction_real_type_t<value_type> var() const { return detail::reduce_var(*this); }
  [[nodiscard]] detail::reduction_real_type_t<value_type> std() const { return detail::reduce_std(*this); }
  [[nodiscard]] size_type argmin() const { return detail::reduce_argmin(*this); }
  [[nodiscard]] size_type argmax() const { return detail::reduce_argmax(*this); }
  [[nodiscard]] bool any() const { return detail::reduce_any(*this); }
  [[nodiscard]] bool all() const { return detail::reduce_all(*this); }

private:
  template <class, class, class> friend class       ndarray;
  template <class, class, class> friend class    gslice_view;
  template <class>               friend class     mask_view;
  template <class, class, class> friend class indirect_view;
  template <class>               friend class   nc_val_expr;
  // clang-format on

  [[nodiscard]] static constexpr bool is_flat_contiguous() noexcept {
    return std::same_as<layout_type, default_layout>;
  }

  template <class... Idxs>
  [[nodiscard]] const_reference element_at(Idxs... idxs) const noexcept {
    const auto helper = [&]<std::size_t... Is>(std::index_sequence<Is...>) -> const_reference {
      return elem_(detail::indexing::normalize_index(static_cast<index_type>(idxs),
                                                     static_cast<size_type>(extent(Is)))...);
    };
    return helper(std::make_index_sequence<rank()>{});
  }

  template <class... Idxs>
  [[nodiscard]] reference element_at(Idxs... idxs) noexcept {
    const auto helper = [&]<std::size_t... Is>(std::index_sequence<Is...>) -> reference {
      return elem_(detail::indexing::normalize_index(static_cast<index_type>(idxs),
                                                     static_cast<size_type>(extent(Is)))...);
    };
    return helper(std::make_index_sequence<rank()>{});
  }

  template <class MdSpan, class BoolExpr>
  std::vector<size_type> resolve_mask_offsets(const MdSpan& span, const BoolExpr& expr) const {
    std::vector<size_type> offsets;
    offsets.reserve(expr.size());
    for (size_type i = 0; i < expr.size(); ++i) {
      if (!static_cast<bool>(expr.flat_unchecked(i)))
        continue;
      if constexpr (rank() == 0) {
        offsets.push_back(0);
      } else {
        const auto indices = unravel_index<default_layout>(i, extents());
        offsets.push_back(std::apply([&span](auto... idx) {
          return span.mapping()(static_cast<index_type>(idx)...);
        }, indices));
      }
    }
    return offsets;
  }

  template <template <class> class Op> auto apply_unary_op() const {
    return detail::make_unary_op<Op<value_type>>(*this);
  }

  template <typename Op> ndarray& apply_scalar_op(Op&& op, const value_type& x) {
    auto ptr = data();
    const size_type n = size();
#pragma omp simd
    for (size_type i = 0; i < n; ++i)
      op(ptr[i], x);
    return *this;
  }

  template <class Op, class Expr> ndarray& apply_expr_op(Op&& op, const Expr& expr) {
    detail::check_shape_match(*this, expr);
    const size_type n = size();
    if constexpr (is_flat_contiguous()) {
      auto* dst = data();
#pragma omp simd
      for (size_type i = 0; i < n; ++i)
        op(dst[i], expr.flat_unchecked(i));
    } else {
#pragma omp simd
      for (size_type i = 0; i < n; ++i)
        op(flat_unchecked(i), expr.flat_unchecked(i));
    }
    return *this;
  }

  template <class Expr, size_type... Is>
  static mdarray_type make_expression_storage(const Expr& expr, std::index_sequence<Is...>) {
    if constexpr (detail::static_extents<extents_type>) {
      mdarray_type storage(extents_type{});
      for (rank_type r = 0; r < extents_type::rank(); ++r)
        if (expr.extent(r) != storage.extent(r))
          NUMCXX_THROW(std::invalid_argument, "expression shape does not match static extents");
      return storage;
    } else {
      return mdarray_type(extents_type(std::array<index_type, extents_type::rank()>{
          static_cast<index_type>(expr.extent(Is))...}));
    }
  }

private:
  mdarray_type elem_;
};

template <class Tp, class Ex, class Lp> inline void swap(ndarray<Tp, Ex, Lp>& x, ndarray<Tp, Ex, Lp>& y) noexcept {
  x.swap(y);
}

// [numcxx.array_initialization] initialization of ndarrays and slice views from nested initializer_list
namespace detail {
template <std::size_t N, typename List>
bool check_non_jagged(const List&);
template <std::size_t N, typename List>
std::array<std::size_t, N> derive_extents(const List&);
template <std::size_t N, typename I, typename List>
void add_extents(I&, const List&);

template <std::size_t N, typename List> std::array<std::size_t, N> derive_extents(const List& list) {
  std::array<std::size_t, N> a;
  auto f = a.begin();
  add_extents<N>(f, list); // add sizes (extents) to a
  return a;
}

template <std::size_t N, typename I, typename List>
void add_extents(I& first, const List& list) {
  if constexpr (N == 1) {
    *first++ = list.size();
  } else {
    if (list.size() == 0)
      NUMCXX_THROW(std::invalid_argument, "empty initializer list");
    if (!check_non_jagged<N>(list))
      NUMCXX_THROW(std::invalid_argument, "initializer list is jagged");
    *first++ = list.size(); // store this size (extent)
    add_extents<N - 1>(first, *list.begin());
  }
}

template <std::size_t N, typename List> bool check_non_jagged(const List& list) {
  auto i = list.begin();
  for (auto j = i + 1; j != list.end(); ++j) {
    if (derive_extents<N - 1>(*i) != derive_extents<N - 1>(*j))
      return false;
  }
  return true;
}

template <typename T, typename Iter> void copy_list(const T* first, const T* last, Iter& iter) {
  iter = std::copy(first, last, iter);
}

template <typename T, typename Iter>
void copy_list(const std::initializer_list<T>* first, const std::initializer_list<T>* last, Iter& it) {
  for (; first != last; ++first)
    copy_list(first->begin(), first->end(), it);
}

template <typename T, typename Iter> void copy_flat(std::initializer_list<T> list, Iter& iter) {
  copy_list(list.begin(), list.end(), iter);
}

// A nested initializer list is written in logical row-major order, independent
// of the destination's physical layout.
template <class Array, class List>
void copy_nested_list(Array& array, const List& list) {
  using value_type = typename Array::value_type;
  if constexpr (std::same_as<typename Array::layout_type, layout_right>) {
    auto it = array.data();
    copy_flat(list, it);
  } else {
    std::vector<value_type> values(array.size());
    auto it = values.begin();
    copy_flat(list, it);
    for (size_type i = 0; i < array.size(); ++i) {
      const auto indices = unravel_index<layout_right>(i, array.extents());
      std::apply([&array, &values, i](auto... idx) {
        array(static_cast<size_type>(idx)...) = values[i];
      }, indices);
    }
  }
}
} // namespace detail

template <class Tp, class Ex, class Lp>
ndarray<Tp, Ex, Lp>::ndarray(detail::nested_initializer_list_t<element_type, extents_type::rank()> list) {
  if (list.size() == 0)
    NUMCXX_THROW(std::invalid_argument, "empty initializer list not allowed");

  constexpr std::size_t Rank = extents_type::rank();
  auto derived = detail::derive_extents<Rank>(list);

  if constexpr (detail::static_extents<Ex>) {
    // static extents: validate
    Ex expected;
    for (rank_type i = 0; i < Rank; ++i) {
      if (derived[i] != expected.extent(i))
        NUMCXX_THROW(std::invalid_argument, "initializer list shape does not match static extents");
    }

    elem_ = mdarray_type{}; // already has correct size
  } else {
    // dynamic extents: use derived shape
    elem_ = mdarray_type(derived);
  }
  detail::copy_nested_list(*this, list);
}

template <class Tp, class Ex, class Lp>
ndarray<Tp, Ex, Lp>&
ndarray<Tp, Ex, Lp>::operator=(detail::nested_initializer_list_t<value_type, extents_type::rank()> list) {
  if (list.size() == 0)
    NUMCXX_THROW(std::invalid_argument, "empty initializer list not allowed");

  constexpr std::size_t Rank = extents_type::rank();
  auto derived = detail::derive_extents<Rank>(list);

  for (rank_type i = 0; i < Rank; ++i) {
    if (derived[i] != extent(i))
      NUMCXX_THROW(std::invalid_argument, "initializer list shape does not match array extents");
  }

  detail::copy_nested_list(*this, list);
  return *this;
}

namespace detail {
namespace indexing {
// Views are built from a validated descriptor; slicing factories are the only public construction path.
struct view_factory {
  template <class View, class Desc>
  static View make(Desc&& desc) {
    return View(std::forward<Desc>(desc));
  }
};
} // namespace indexing
} // namespace detail

// [numcxx.gslice_view]
template <class ElementType, class Extents, class LayoutPolicy = default_layout> class gslice_view {
public:
  // clang-format off
  // element
  using element_type = ElementType;
  using   value_type = std::remove_cv_t<element_type>;

  // extents
  using extents_type = Extents;
  using   index_type = typename extents_type::index_type;
  using    size_type = typename extents_type::size_type;
  using    rank_type = typename extents_type::rank_type;

  // layout
  using  layout_type = LayoutPolicy;
  using mapping_type = typename layout_type::template mapping<extents_type>;

  // mdspan
  using const_mdspan_type = detail::mdspan<const element_type, extents_type, layout_type>;
  using       mdspan_type = detail::mdspan<      element_type, extents_type, layout_type>;

  // reference
  using const_reference = typename const_mdspan_type::reference;
  using       reference = typename       mdspan_type::reference;

  // Constness of a view handle is shallow, like std::mdspan/std::span.
  // Use a view with const element_type for read-only access.

  // data_handle
  using const_data_handle_type = typename const_mdspan_type::data_handle_type;
  using       data_handle_type = typename       mdspan_type::data_handle_type;

  static constexpr  rank_type  rank        (           )       noexcept { return extents_type::rank()          ; }
  static constexpr  rank_type  rank_dynamic(           )       noexcept { return extents_type::rank_dynamic()  ; }
  static constexpr  size_type static_extent(rank_type r)       noexcept { return extents_type::static_extent(r); }
         constexpr index_type        extent(rank_type r) const noexcept { return desc_.source().extent(r); }

  //--------------------------------------------------------------------------------
  // [numcxx.gslice_view.cons], gslice_view constructors, destructor, and assignment

  // construct/destroy:
  gslice_view() = delete;
  gslice_view(const gslice_view &) = default;
  gslice_view(gslice_view &&) noexcept = default;
  ~gslice_view() = default;

  // assignment: assigns values into the current view, as for scalar/expression assignment
  gslice_view &operator=(const gslice_view &v) { return detail::assign_array_values(*this, v); }

  // N-dimensional element access.
  // operator[] is unchecked and does not support negative indices.
  // without multidimensional subscripting (C++23), it is available only for rank == 1.
#if defined(__cpp_multidimensional_subscript) && __cpp_multidimensional_subscript >= 202211L
  template <class... Idxs> requires elem_access_arguments<rank(), Idxs...>
  [[nodiscard]] reference operator[]  (Idxs&&... idxs) const                               { return desc_.get_element_unchecked(std::forward<Idxs>(idxs)...); }
  template <class... Idxs> requires elem_access_arguments<rank(), Idxs...>
  [[nodiscard]]       reference operator[]  (Idxs&&... idxs)                                     { return desc_.get_element_unchecked(std::forward<Idxs>(idxs)...); }
#else
  [[nodiscard]] reference operator[]     (size_type i) const requires (rank() == 1)        { return desc_.get_element_unchecked(                          i); }
  [[nodiscard]]       reference operator[]     (size_type i)       requires (rank() == 1)        { return desc_.get_element_unchecked(                          i); }
#endif
  // operator() checks bounds and supports negative indices.
  template <class... Idxs> requires elem_access_arguments<rank(), Idxs...>
  [[nodiscard]] reference operator()  (Idxs&&... idxs) const { desc_.check_indices(idxs...); return desc_.get_element          (std::forward<Idxs>(idxs)...); }
  template <class... Idxs> requires elem_access_arguments<rank(), Idxs...>
  [[nodiscard]]       reference operator()  (Idxs&&... idxs)       { desc_.check_indices(idxs...); return desc_.get_element          (std::forward<Idxs>(idxs)...); }

  // flattened element access in default_layout order, independent of physical storage layout.
  // flat_unchecked() is unchecked and does not support negative indices.
  [[nodiscard]] reference flat_unchecked( size_type i) const {                                                                return desc_.is_flat_contiguous() ? data_handle()[i] : desc_.get_flat_unchecked(i); }
  [[nodiscard]]       reference flat_unchecked( size_type i)       {                                                                return desc_.is_flat_contiguous() ? data_handle()[i] : desc_.get_flat_unchecked(i); }
  // flat() checks bounds and supports negative indices.
  [[nodiscard]] reference flat          (index_type i) const { detail::indexing::check_index(i, size(), "gslice_view::flat"); return flat_unchecked(detail::indexing::normalize_index(i, size()))               ; }
  [[nodiscard]]       reference flat          (index_type i)       { detail::indexing::check_index(i, size(), "gslice_view::flat"); return flat_unchecked(detail::indexing::normalize_index(i, size()))               ; }

  // subset operations using N-dimensional slice specifiers.
  template <class... Args> requires gslice_view_arguments<Extents::rank(), Args...>
  [[nodiscard]] auto operator()(Args&&... args) const {
    return desc_.has_reversed_dim()
               ? detail::indexing::make_gslice_view_padded_with_reverse_dims<Extents::rank()>(
                     backing_span(), desc_.reverse_dims(), std::forward<Args>(args)...)
               : detail::indexing::make_gslice_view_padded<Extents::rank()>(backing_span(), std::forward<Args>(args)...);
  }
  template <class... Args> requires gslice_view_arguments<Extents::rank(), Args...>
  [[nodiscard]] auto operator()(Args&&... args) {
    return desc_.has_reversed_dim()
               ? detail::indexing::make_gslice_view_padded_with_reverse_dims<Extents::rank()>(
                     backing_span(), desc_.reverse_dims(), std::forward<Args>(args)...)
               : detail::indexing::make_gslice_view_padded<Extents::rank()>(backing_span(), std::forward<Args>(args)...);
  }

  // subset operations using discrete (indirect) indexing via indirect arguments or direct operator().
  template <class... Args> requires indirect_view_arguments<Extents::rank(), Args...>
  [[nodiscard]] auto operator()(Args&&... args) const {
    return desc_.has_reversed_dim()
               ? detail::indexing::make_indirect_view_padded_with_reverse_dims<Extents::rank()>(
                     backing_span(), desc_.reverse_dims(), std::forward<Args>(args)...)
               : detail::indexing::make_indirect_view_padded<Extents::rank()>(backing_span(), std::forward<Args>(args)...);
  }
  template <class... Args> requires indirect_view_arguments<Extents::rank(), Args...>
  [[nodiscard]] auto operator()(Args&&... args) {
    return desc_.has_reversed_dim()
               ? detail::indexing::make_indirect_view_padded_with_reverse_dims<Extents::rank()>(
                     backing_span(), desc_.reverse_dims(), std::forward<Args>(args)...)
               : detail::indexing::make_indirect_view_padded<Extents::rank()>(backing_span(), std::forward<Args>(args)...);
  }

  // subset operations with slice.
  [[nodiscard]] auto operator[](const  slice          &selection) const { return                                  (*this)(selection); }
  [[nodiscard]] auto operator[](const  slice          &selection)       { return                                  (*this)(selection); }

  // subset operations with gslice (i.e., N-dimensional indices and slice specifiers).
  template <class... Args> requires gslice_view_arguments<Extents::rank(), Args...>
  [[nodiscard]] auto operator[](const   gslice<Args...> &selection) const { return detail::apply_indices(*this, selection.arguments()); }
  template <class... Args> requires gslice_view_arguments<Extents::rank(), Args...>
  [[nodiscard]] auto operator[](const   gslice<Args...> &selection)       { return detail::apply_indices(*this, selection.arguments()); }

  // subset operations with indirect (multidimensional indirect view).
  template <class... Args> requires indirect_view_arguments<Extents::rank(), Args...>
  [[nodiscard]] auto operator[](const indirect<Args...> &selection) const { return detail::apply_indices(*this, selection.arguments()); }
  template <class... Args> requires indirect_view_arguments<Extents::rank(), Args...>
  [[nodiscard]] auto operator[](const indirect<Args...> &selection)       { return detail::apply_indices(*this, selection.arguments()); }
  [[nodiscard]] auto operator[](const uvec& indices) const { return (*this)(indices); }
  [[nodiscard]] auto operator[](const uvec& indices)       { return (*this)(indices); }

  // subset operations with boolean mask.
  template <boolean_expression BoolExpr>
  [[nodiscard]] mask_view<element_type> operator[](BoolExpr &&expr) const {
    if (expr.size() != size())
    NUMCXX_THROW(std::invalid_argument, "mask size must match array size");
    return mask_view<element_type>(backing_span(), resolve_mask_offsets(expr));
  }
  template <boolean_expression BoolExpr>
  [[nodiscard]] mask_view<      element_type> operator[](BoolExpr &&expr)       {
    if (expr.size() != size())
    NUMCXX_THROW(std::invalid_argument, "mask size must match array size");
    return mask_view<      element_type>(backing_span(), resolve_mask_offsets(expr));
  }

  // unary operators:
  auto operator+() const { return apply_unary_op<detail::nc_unary_plus>(); }
  auto operator-() const { return apply_unary_op<std::negate>          (); }
  auto operator~() const { return apply_unary_op<detail::nc_bit_not>   (); }
  auto operator!() const { return apply_unary_op<std::logical_not>     (); }

  // computed assignment:
  gslice_view &operator=  (const value_type &x) { return apply_scalar_op([](value_type &a, value_type b) { a = b  ; }, x); }
  gslice_view &operator+= (const value_type &x) { return apply_scalar_op([](value_type &a, value_type b) { a += b ; }, x); }
  gslice_view &operator-= (const value_type &x) { return apply_scalar_op([](value_type &a, value_type b) { a -= b ; }, x); }
  gslice_view &operator*= (const value_type &x) { return apply_scalar_op([](value_type &a, value_type b) { a *= b ; }, x); }
  gslice_view &operator/= (const value_type &x) { return apply_scalar_op([](value_type &a, value_type b) { a /= b ; }, x); }
  gslice_view &operator%= (const value_type &x) { return apply_scalar_op([](value_type &a, value_type b) { a %= b ; }, x); }
  gslice_view &operator&= (const value_type &x) { return apply_scalar_op([](value_type &a, value_type b) { a &= b ; }, x); }
  gslice_view &operator|= (const value_type &x) { return apply_scalar_op([](value_type &a, value_type b) { a |= b ; }, x); }
  gslice_view &operator^= (const value_type &x) { return apply_scalar_op([](value_type &a, value_type b) { a ^= b ; }, x); }
  gslice_view &operator<<=(const value_type &x) { return apply_scalar_op([](value_type &a, value_type b) { a <<= b; }, x); }
  gslice_view &operator>>=(const value_type &x) { return apply_scalar_op([](value_type &a, value_type b) { a >>= b; }, x); }

  template <value_expression Expr> gslice_view &operator=  (const Expr& v) {
    if constexpr (nc_is_array_object_v<Expr>)
      return detail::assign_array_values(*this, v);
    return apply_expr_op([](value_type& a, value_type b) { a = b  ; }, v);
  }
  template <value_expression Expr> gslice_view &operator+= (const Expr& v) { return apply_expr_op([](value_type& a, value_type b) { a += b ; }, v); }
  template <value_expression Expr> gslice_view &operator-= (const Expr& v) { return apply_expr_op([](value_type& a, value_type b) { a -= b ; }, v); }
  template <value_expression Expr> gslice_view &operator*= (const Expr& v) { return apply_expr_op([](value_type& a, value_type b) { a *= b ; }, v); }
  template <value_expression Expr> gslice_view &operator/= (const Expr& v) { return apply_expr_op([](value_type& a, value_type b) { a /= b ; }, v); }
  template <value_expression Expr> gslice_view &operator%= (const Expr& v) { return apply_expr_op([](value_type& a, value_type b) { a %= b ; }, v); }
  template <value_expression Expr> gslice_view &operator&= (const Expr& v) { return apply_expr_op([](value_type& a, value_type b) { a &= b ; }, v); }
  template <value_expression Expr> gslice_view &operator|= (const Expr& v) { return apply_expr_op([](value_type& a, value_type b) { a |= b ; }, v); }
  template <value_expression Expr> gslice_view &operator^= (const Expr& v) { return apply_expr_op([](value_type& a, value_type b) { a ^= b ; }, v); }
  template <value_expression Expr> gslice_view &operator<<=(const Expr& v) { return apply_expr_op([](value_type& a, value_type b) { a <<= b; }, v); }
  template <value_expression Expr> gslice_view &operator>>=(const Expr& v) { return apply_expr_op([](value_type& a, value_type b) { a >>= b; }, v); }

  // observers
  [[nodiscard]] constexpr              size_type         size() const noexcept { return desc_.source().size(); }
  [[nodiscard]] constexpr                   bool        empty() const noexcept { return desc_.source().empty(); }
  [[nodiscard]] constexpr const     extents_type&     extents() const noexcept { return desc_.source().extents(); }
  [[nodiscard]] constexpr const data_handle_type& data_handle() const noexcept { return desc_.source().data_handle(); }

  [[nodiscard]] static constexpr bool is_always_unique     () noexcept { return mapping_type::is_always_unique()    ; }
  [[nodiscard]] static constexpr bool is_always_exhaustive () noexcept { return mapping_type::is_always_exhaustive(); }
  [[nodiscard]] static constexpr bool is_always_strided    () noexcept { return mapping_type::is_always_strided()   ; }
  [[nodiscard]]        constexpr bool is_unique            () const    { return desc_.source().mapping().is_unique(); }
  [[nodiscard]]        constexpr bool is_exhaustive        () const    { return desc_.source().mapping().is_exhaustive(); }
  [[nodiscard]]        constexpr bool is_strided           () const    { return desc_.source().mapping().is_strided(); }
  [[nodiscard]] constexpr  index_type stride(rank_type     r) const    { return desc_.source().stride(r); }
  [[nodiscard]] constexpr bool has_reversed_dim() const noexcept { return desc_.has_reversed_dim(); }
  [[nodiscard]] constexpr const std::array<bool, extents_type::rank()> &
  reverse_dims() const noexcept {
    return desc_.reverse_dims();
  }
  [[nodiscard]] auto eval() const {
    return ndarray<value_type, extents_type, default_layout>(*this);
  }

  [[nodiscard]] value_type sum() const { return detail::reduce_sum(*this); }
  [[nodiscard]] value_type min() const { return detail::reduce_min(*this); }
  [[nodiscard]] value_type max() const { return detail::reduce_max(*this); }
  [[nodiscard]] value_type prod() const { return detail::reduce_prod(*this); }
  [[nodiscard]] detail::reduction_mean_type_t<value_type> mean() const { return detail::reduce_mean(*this); }
  [[nodiscard]] detail::reduction_real_type_t<value_type> var() const { return detail::reduce_var(*this); }
  [[nodiscard]] detail::reduction_real_type_t<value_type> std() const { return detail::reduce_std(*this); }
  [[nodiscard]] size_type argmin() const { return detail::reduce_argmin(*this); }
  [[nodiscard]] size_type argmax() const { return detail::reduce_argmax(*this); }
  [[nodiscard]] bool any() const { return detail::reduce_any(*this); }
  [[nodiscard]] bool all() const { return detail::reduce_all(*this); }

  // clang-format on

private:
  explicit gslice_view(detail::indexing::mdspan_desc<mdspan_type> desc) : desc_(std::move(desc)) {}
  friend struct detail::indexing::view_factory;

  [[nodiscard]] mdspan_type backing_span() const noexcept { return desc_.source(); }
  [[nodiscard]] mdspan_type backing_span() noexcept { return desc_.source(); }

  template <typename BoolExpr> std::vector<size_type> resolve_mask_offsets(const BoolExpr& expr) const {
    std::vector<size_type> offsets;
    offsets.reserve(expr.size());
    for (size_type i = 0; i < expr.size(); ++i)
      if (static_cast<bool>(expr.flat_unchecked(i)))
        offsets.push_back(desc_.flat_offset(i));
    return offsets;
  }

  template <template <class> class Op> auto apply_unary_op() const {
    return detail::make_unary_op<Op<value_type>>(*this);
  }

  template <typename Op> gslice_view& apply_scalar_op(Op&& op, const value_type& x) {
#pragma omp simd
    for (size_type i = 0; i < size(); ++i)
      op(flat_unchecked(i), x);
    return *this;
  }

  template <class Op, class Expr> gslice_view& apply_expr_op(Op&& op, const Expr& expr) {
    detail::check_shape_match(*this, expr);
#pragma omp simd
    for (size_type i = 0; i < size(); ++i)
      op(flat_unchecked(i), expr.flat_unchecked(i));
    return *this;
  }

private:
  detail::indexing::mdspan_desc<mdspan_type> desc_;
};

namespace detail {
namespace indexing {
// Convert a scalar index to a submdspan index argument.
inline size_type to_submdspan_arg(index_type idx, size_type dim_len, bool& is_index, bool& reversed,
                                  bool src_reversed = false) {
  is_index = true;
  reversed = false;
  check_index(idx, dim_len, "scalar index");
  return normalize_index(idx, dim_len, src_reversed);
}

// Preserve the static extent and stride types carried by a native extent_slice.
template <class Offset, class Extent, class Stride>
auto to_submdspan_arg(const ::numcxx::extent_slice<Offset, Extent, Stride>& arg, size_type dim_len,
                      bool& is_index, bool& reversed, bool src_reversed = false) {
  is_index = false;
  const axis_selection selection = make_axis_selection(arg, dim_len, src_reversed);
  reversed = selection.reversed;
  using selector_type = ::numcxx::extent_slice<Offset, Extent, Stride>;
  return ::numcxx::detail::extent_slice<size_type, typename selector_type::extent_type,
                                       typename selector_type::stride_type>{
      selection.start, arg.extent, arg.stride};
}

// Convert a native mdspan selector or a NumCxx slice to a forward submdspan slice.
// Reversed selections are represented by a forward extent_slice plus NumCxx reverse metadata.
template <class Arg>
  requires (slice_specifier<Arg> && !scalar_index<Arg>)
auto to_submdspan_arg(const Arg& arg, size_type dim_len, bool& is_index, bool& reversed,
                      bool src_reversed = false) {
  is_index = false;
  const axis_selection selection = make_axis_selection(arg, dim_len, src_reversed);
  reversed = selection.reversed;
  if constexpr (std::same_as<std::remove_cvref_t<Arg>, ::numcxx::detail::full_extent_t>) {
    return ::numcxx::detail::full_extent;
  } else {
    return ::numcxx::detail::extent_slice<size_type, size_type, size_type>{
        selection.start, selection.extent, selection.step};
  }
}

template <typename MdSpan, std::size_t N, typename... Args>
[[nodiscard]]
auto make_submdspan_impl(MdSpan&& src, const std::array<bool, N>& src_reverse_dims, Args&&... args) {
  static_assert(N == sizeof...(Args), "src_reverse_dims must have one entry per argument");

  std::array<bool, N> is_index_arr{};
  std::array<bool, N> reversed_arr{};

  auto helper = [&]<std::size_t... Is>(std::index_sequence<Is...>) {
    const std::array<size_type, N> dims = {static_cast<size_type>(src.extent(Is))...};
    return detail::submdspan(std::forward<MdSpan>(src), to_submdspan_arg(args, dims[Is], is_index_arr[Is],
                                                                         reversed_arr[Is], src_reverse_dims[Is])...);
  };
  auto sub = helper(std::index_sequence_for<Args...>{});
  return std::tuple{sub, is_index_arr, reversed_arr};
}

template <std::size_t NewRank, std::size_t N>
[[nodiscard]]
auto make_reverse_dims(const std::array<bool, N>& is_index_arr, const std::array<bool, N>& reversed_arr) {
  static_assert(NewRank <= N, "Result rank cannot exceed source rank");
  std::array<bool, NewRank> reverse_dims{};
  std::size_t rev_idx = 0;
  // Scalar indices remove dimensions. Keep reversal flags only for
  // dimensions that remain in the resulting submdspan.
  for (std::size_t i = 0; i < N; ++i) {
    if (!is_index_arr[i]) {
      reverse_dims[rev_idx++] = reversed_arr[i];
    }
  }

  return reverse_dims;
}

template <typename MdSpan, std::size_t N, typename... Args>
[[nodiscard]]
auto make_gslice_view_impl(MdSpan&& src, const std::array<bool, N>& src_reverse_dims, Args&&... args) {
  auto [sub_mdspan, is_index_arr, reversed_arr] =
      make_submdspan_impl(std::forward<MdSpan>(src), src_reverse_dims, std::forward<Args>(args)...);
  using sub_mdspan_type = std::decay_t<decltype(sub_mdspan)>;
  constexpr std::size_t new_rank = sub_mdspan_type::rank();
  const auto reverse_dims = make_reverse_dims<new_rank>(is_index_arr, reversed_arr);
  using view_type = gslice_view<typename sub_mdspan_type::element_type, typename sub_mdspan_type::extents_type,
                                typename sub_mdspan_type::layout_type>;
  return view_factory::make<view_type>(mdspan_desc<sub_mdspan_type>(std::move(sub_mdspan), reverse_dims));
}

template <typename MdSpan, typename... Args>
[[nodiscard]]
auto make_gslice_view(MdSpan&& src, Args&&... args) {
  // ndarray (or gslice_view with has_reversed_dim_ == false)
  // has no inherited reversed dimensions.
  const std::array<bool, sizeof...(Args)> no_reverse_dims{};
  return make_gslice_view_impl(std::forward<MdSpan>(src), no_reverse_dims, std::forward<Args>(args)...);
}

template <typename MdSpan, std::size_t N, typename... Args>
[[nodiscard]]
auto make_gslice_view_with_reverse_dims(MdSpan&& src, const std::array<bool, N>& src_reverse_dims, Args&&... args) {
  return make_gslice_view_impl(std::forward<MdSpan>(src), src_reverse_dims, std::forward<Args>(args)...);
}

template <std::size_t... Is> [[nodiscard]] constexpr auto make_full_extents(std::index_sequence<Is...>) {
  return std::tuple{((void)Is, full_extent)...};
}

template <std::size_t N> [[nodiscard]] constexpr auto make_full_extents() {
  return make_full_extents(std::make_index_sequence<N>{});
}

template <std::size_t N, class... Args> [[nodiscard]] constexpr auto pad_with_full_extents(Args&&... args) {
  return std::tuple_cat(std::forward_as_tuple(std::forward<Args>(args)...), make_full_extents<N>());
}

template <std::size_t Rank, typename MdSpan, typename... Args>
[[nodiscard]]
auto make_gslice_view_padded(MdSpan&& src, Args&&... args) {
  if constexpr (sizeof...(Args) > Rank) {
    static_assert(sizeof...(Args) <= Rank, "Number of arguments cannot exceed array rank");
  } else {
    auto padded_args = pad_with_full_extents<Rank - sizeof...(Args)>(std::forward<Args>(args)...);
    return std::apply(
        [&src](auto&&... indices) {
          return make_gslice_view(std::forward<MdSpan>(src), std::forward<decltype(indices)>(indices)...);
        },
        std::move(padded_args));
  }
}

template <std::size_t Rank, typename MdSpan, std::size_t N, typename... Args>
[[nodiscard]]
auto make_gslice_view_padded_with_reverse_dims(MdSpan&& src, const std::array<bool, N>& src_reverse_dims,
                                               Args&&... args) {
  static_assert(N == Rank, "src_reverse_dims must match array rank");
  if constexpr (sizeof...(Args) > Rank) {
    static_assert(sizeof...(Args) <= Rank, "Number of arguments cannot exceed array rank");
  } else {
    auto padded_args = pad_with_full_extents<Rank - sizeof...(Args)>(std::forward<Args>(args)...);
    return std::apply(
        [&src, &src_reverse_dims](auto&&... indices) {
          return make_gslice_view_with_reverse_dims(std::forward<MdSpan>(src), src_reverse_dims,
                                                    std::forward<decltype(indices)>(indices)...);
        },
        std::move(padded_args));
  }
}

} // namespace indexing
} // namespace detail

// [numcxx.indirect_view]

namespace detail {
using indirect_index_mappings = std::vector<std::optional<std::vector<size_type>>>;

template <class Tp, size_type Rank> class indirect_accessor {
public:
  using element_type = Tp;
  using reference = element_type&;
  using data_handle_type = element_type*;
  using offset_policy = indirect_accessor;
  using index_mappings_type = indirect_index_mappings;

  indirect_accessor() = default;
  indirect_accessor(index_mappings_type index_mappings, size_type base_offset,
                    std::array<size_type, Rank> axis_offsets, std::array<size_type, Rank> view_extents,
                    std::array<size_type, Rank> strides, std::array<bool, Rank> reverse_dims = {})
      : index_mappings_(std::move(index_mappings)), base_offset_(base_offset), axis_offsets_(axis_offsets),
        view_extents_(view_extents), strides_(strides), reverse_dims_(reverse_dims) {}

  template <class Other>
    requires std::same_as<std::remove_const_t<Other>, std::remove_const_t<Tp>>
  indirect_accessor(const indirect_accessor<Other, Rank>& other)
      : index_mappings_(other.index_mappings_), base_offset_(other.base_offset_), axis_offsets_(other.axis_offsets_),
        view_extents_(other.view_extents_), strides_(other.strides_), reverse_dims_(other.reverse_dims_) {}

  template <class Other>
    requires std::same_as<std::remove_const_t<Other>, std::remove_const_t<Tp>>
  indirect_accessor(const indirect_accessor<Other, Rank>& other, std::array<bool, Rank> reverse_dims)
      : index_mappings_(other.index_mappings_), base_offset_(other.base_offset_), axis_offsets_(other.axis_offsets_),
        view_extents_(other.view_extents_), strides_(other.strides_), reverse_dims_(reverse_dims) {}

  reference access(data_handle_type p, size_type i) const noexcept { return p[physical_offset(i)]; }
  data_handle_type offset(data_handle_type p, size_type i) const noexcept { return p + physical_offset(i); }
  friend bool operator==(const indirect_accessor& a, const indirect_accessor& b) noexcept {
    return a.index_mappings_ == b.index_mappings_ && a.base_offset_ == b.base_offset_ &&
           a.axis_offsets_ == b.axis_offsets_ && a.view_extents_ == b.view_extents_ &&
           a.strides_ == b.strides_ && a.reverse_dims_ == b.reverse_dims_;
  }

  template <class, size_type> friend class indirect_accessor;
  template <class, class, class> friend class ::numcxx::indirect_view;

  [[nodiscard]] size_type axis_offset(size_type axis, size_type coordinate) const noexcept {
    if (index_mappings_[axis])
      return (*index_mappings_[axis])[coordinate];
    return axis_offsets_[axis] + coordinate * strides_[axis];
  }

  [[nodiscard]] size_type base_offset() const noexcept { return base_offset_; }
  [[nodiscard]] const index_mappings_type& index_mappings() const noexcept { return index_mappings_; }
  [[nodiscard]] const std::array<size_type, Rank>& axis_offsets() const noexcept { return axis_offsets_; }
  [[nodiscard]] const std::array<size_type, Rank>& strides() const noexcept { return strides_; }

  size_type physical_offset(size_type i) const noexcept {
    size_type offset = base_offset_;
    auto process_dim = [&](size_type r) {
      size_type coordinate = i % view_extents_[r];
      i /= view_extents_[r];
      if (reverse_dims_[r])
        coordinate = view_extents_[r] - 1 - coordinate;
      offset += axis_offset(r, coordinate);
    };
    if constexpr (std::same_as<default_layout, layout_right>) {
      for (size_type r = Rank; r-- > 0;)
        process_dim(r);
    } else {
      for (size_type r = 0; r < Rank; ++r)
        process_dim(r);
    }
    return offset;
  }

private:
  index_mappings_type index_mappings_;
  size_type base_offset_ = 0;
  std::array<size_type, Rank> axis_offsets_{};
  std::array<size_type, Rank> view_extents_{};
  std::array<size_type, Rank> strides_{};
  std::array<bool, Rank> reverse_dims_{};
};
} // namespace detail

template <class ElementType, class Extents, class LayoutPolicy = default_layout> class indirect_view {
public:
  // clang-format off
  // element
  using element_type = ElementType;
  using value_type = std::remove_cv_t<element_type>;

  // extents
  using extents_type = Extents;
  using index_type = typename extents_type::index_type;
  using size_type = typename extents_type::size_type;
  using rank_type = typename extents_type::rank_type;

  // layout
  using layout_type = LayoutPolicy;
  using mapping_type = typename layout_type::template mapping<extents_type>;

  // accessor
  using accessor_type = detail::indirect_accessor<element_type, extents_type::rank()>;
  using const_accessor_type = detail::indirect_accessor<const value_type, extents_type::rank()>;

  // mdspan
  using mdspan_type = detail::mdspan<element_type, extents_type, layout_type, accessor_type>;
  using const_mdspan_type = detail::mdspan<const value_type, extents_type, layout_type, const_accessor_type>;

  // reference
  using reference = typename mdspan_type::reference;
  using const_reference = typename const_mdspan_type::reference;

  // Constness of a view handle is shallow, like std::mdspan/std::span.
  // Use a view with const element_type for read-only access.

  // data_handle
  using data_handle_type = typename mdspan_type::data_handle_type;
  using const_data_handle_type = typename const_mdspan_type::data_handle_type;

  static constexpr rank_type rank() noexcept { return extents_type::rank(); }
  static constexpr rank_type rank_dynamic() noexcept { return extents_type::rank_dynamic(); }
  static constexpr size_type static_extent(rank_type r) noexcept { return extents_type::static_extent(r); }
  constexpr index_type extent(rank_type r) const noexcept { return desc_.source().extent(r); }
  constexpr size_type size() const noexcept { return desc_.source().size(); }
  constexpr bool empty() const noexcept { return desc_.source().empty(); }
  constexpr const extents_type& extents() const noexcept { return desc_.source().extents(); }
  constexpr const data_handle_type& data_handle() const noexcept { return desc_.source().data_handle(); }
  constexpr index_type stride(rank_type r) const noexcept { return desc_.source().stride(r); }
  [[nodiscard]] const accessor_type& accessor() const noexcept { return desc_.source().accessor(); }

  [[nodiscard]] constexpr bool has_reversed_dim() const noexcept { return desc_.has_reversed_dim(); }
  [[nodiscard]] constexpr const std::array<bool, extents_type::rank()>& reverse_dims() const noexcept {
    return desc_.reverse_dims();
  }

  indirect_view() = delete;
  indirect_view(const indirect_view&) = default;
  indirect_view(indirect_view&&) noexcept = default;
  // assignment: assigns values into the current view, as for scalar/expression assignment
  indirect_view& operator=(const indirect_view& v) { return detail::assign_array_values(*this, v); }

  ~indirect_view() = default;

  // N-dimensional element access.
  // operator[] is unchecked and does not support negative indices.
#if defined(__cpp_multidimensional_subscript) && __cpp_multidimensional_subscript >= 202211L
  template <class... Idxs> requires elem_access_arguments<rank(), Idxs...>
  [[nodiscard]] reference operator[]  (Idxs&&... idxs) const { return desc_.get_element_unchecked(std::forward<Idxs>(idxs)...); }
  template <class... Idxs> requires elem_access_arguments<rank(), Idxs...>
  [[nodiscard]]       reference operator[]  (Idxs&&... idxs)       { return desc_.get_element_unchecked(std::forward<Idxs>(idxs)...); }
#else
  [[nodiscard]] reference operator[]     (size_type i) const requires (rank() == 1) { return flat_unchecked(i); }
  [[nodiscard]]       reference operator[]     (size_type i)       requires (rank() == 1) { return flat_unchecked(i); }
#endif
  // operator() checks bounds and supports negative indices.
  template <class... Idxs> requires elem_access_arguments<rank(), Idxs...>
  [[nodiscard]] reference operator()  (Idxs&&... idxs) const { desc_.check_indices(idxs...); return desc_.get_element          (std::forward<Idxs>(idxs)...); }
  template <class... Idxs> requires elem_access_arguments<rank(), Idxs...>
  [[nodiscard]]       reference operator()  (Idxs&&... idxs)       { desc_.check_indices(idxs...); return desc_.get_element          (std::forward<Idxs>(idxs)...); }

  template <class... Args> requires gslice_view_arguments<Extents::rank(), Args...>
  [[nodiscard]] auto operator()(Args&&... args) const {
    return detail::indexing::make_indirect_view_from_indirect<Extents::rank()>(*this, std::forward<Args>(args)...);
  }
  template <class... Args> requires gslice_view_arguments<Extents::rank(), Args...>
  [[nodiscard]] auto operator()(Args&&... args) {
    return detail::indexing::make_indirect_view_from_indirect<Extents::rank()>(*this, std::forward<Args>(args)...);
  }
  template <class... Args> requires indirect_view_arguments<Extents::rank(), Args...>
  [[nodiscard]] auto operator()(Args&&... args) const {
    return detail::indexing::make_indirect_view_from_indirect<Extents::rank()>(*this, std::forward<Args>(args)...);
  }
  template <class... Args> requires indirect_view_arguments<Extents::rank(), Args...>
  [[nodiscard]] auto operator()(Args&&... args) {
    return detail::indexing::make_indirect_view_from_indirect<Extents::rank()>(*this, std::forward<Args>(args)...);
  }

  [[nodiscard]] auto operator[](const slice& selection) const { return (*this)(selection); }
  [[nodiscard]] auto operator[](const slice& selection) { return (*this)(selection); }
  [[nodiscard]] auto operator[](const uvec& indices) const { return (*this)(indices); }
  [[nodiscard]] auto operator[](const uvec& indices) { return (*this)(indices); }
  template <class... Args> requires gslice_view_arguments<rank(), Args...>
  [[nodiscard]] auto operator[](const gslice<Args...>& selection) const {
    return std::apply([this](const auto&... indices) { return (*this)(indices...); }, selection.arguments());
  }
  template <class... Args> requires gslice_view_arguments<rank(), Args...>
  [[nodiscard]] auto operator[](const gslice<Args...>& selection) {
    return std::apply([this](const auto&... indices) { return (*this)(indices...); }, selection.arguments());
  }
  template <class... Args> requires indirect_view_arguments<rank(), Args...>
  [[nodiscard]] auto operator[](const indirect<Args...>& selection) const {
    return std::apply([this](const auto&... indices) { return (*this)(indices...); }, selection.arguments());
  }
  template <class... Args> requires indirect_view_arguments<rank(), Args...>
  [[nodiscard]] auto operator[](const indirect<Args...>& selection) {
    return std::apply([this](const auto&... indices) { return (*this)(indices...); }, selection.arguments());
  }

  // flattened element access in default_layout order, independent of physical storage layout.
  // flat_unchecked() is unchecked and does not support negative indices.
  [[nodiscard]] reference flat_unchecked(size_type i) const {
    if (!desc_.has_reversed_dim()) {
      return desc_.source().data_handle()[desc_.source().accessor().physical_offset(i)];
    }
    const auto coords = unravel_index<default_layout>(i, extents());
    return std::apply([this](auto... idxs) -> decltype(auto) {
      return desc_.get_element_unchecked(idxs...);
    }, coords);
  }

  [[nodiscard]] reference flat_unchecked(size_type i) {
    if (!desc_.has_reversed_dim()) {
      return desc_.source().data_handle()[desc_.source().accessor().physical_offset(i)];
    }
    const auto coords = unravel_index<default_layout>(i, extents());
    return std::apply([this](auto... idxs) -> decltype(auto) {
      return desc_.get_element_unchecked(idxs...);
    }, coords);
  }
  // flat() checks bounds and supports negative indices.
  [[nodiscard]] reference flat          (index_type i) const { detail::indexing::check_index(i, size(), "indirect_view::flat"); return flat_unchecked(detail::indexing::normalize_index(i, size())); }
  [[nodiscard]]       reference flat          (index_type i)       { detail::indexing::check_index(i, size(), "indirect_view::flat"); return flat_unchecked(detail::indexing::normalize_index(i, size())); }

  [[nodiscard]] auto eval() const {
    return ndarray<value_type, extents_type, default_layout>(*this);
  }

  [[nodiscard]] value_type sum() const { return detail::reduce_sum(*this); }
  [[nodiscard]] value_type min() const { return detail::reduce_min(*this); }
  [[nodiscard]] value_type max() const { return detail::reduce_max(*this); }
  [[nodiscard]] value_type prod() const { return detail::reduce_prod(*this); }
  [[nodiscard]] detail::reduction_mean_type_t<value_type> mean() const { return detail::reduce_mean(*this); }
  [[nodiscard]] detail::reduction_real_type_t<value_type> var() const { return detail::reduce_var(*this); }
  [[nodiscard]] detail::reduction_real_type_t<value_type> std() const { return detail::reduce_std(*this); }
  [[nodiscard]] size_type argmin() const { return detail::reduce_argmin(*this); }
  [[nodiscard]] size_type argmax() const { return detail::reduce_argmax(*this); }
  [[nodiscard]] bool any() const { return detail::reduce_any(*this); }
  [[nodiscard]] bool all() const { return detail::reduce_all(*this); }

  auto operator+() const { return apply_unary_op<detail::nc_unary_plus>(); }
  auto operator-() const { return apply_unary_op<std::negate>(); }
  auto operator~() const { return apply_unary_op<detail::nc_bit_not>(); }
  auto operator!() const { return apply_unary_op<std::logical_not>(); }

  indirect_view& operator= (const value_type& x) { return apply_scalar_op([](value_type& a, value_type b) { a  = b; }, x); }
  indirect_view& operator+=(const value_type& x) { return apply_scalar_op([](value_type& a, value_type b) { a += b; }, x); }
  indirect_view& operator-=(const value_type& x) { return apply_scalar_op([](value_type& a, value_type b) { a -= b; }, x); }
  indirect_view& operator*=(const value_type& x) { return apply_scalar_op([](value_type& a, value_type b) { a *= b; }, x); }
  indirect_view& operator/=(const value_type& x) { return apply_scalar_op([](value_type& a, value_type b) { a /= b; }, x); }
  indirect_view& operator%=(const value_type& x) { return apply_scalar_op([](value_type& a, value_type b) { a %= b; }, x); }
  indirect_view& operator&=(const value_type& x) { return apply_scalar_op([](value_type& a, value_type b) { a &= b; }, x); }
  indirect_view& operator|=(const value_type& x) { return apply_scalar_op([](value_type& a, value_type b) { a |= b; }, x); }
  indirect_view& operator^=(const value_type& x) { return apply_scalar_op([](value_type& a, value_type b) { a ^= b; }, x); }
  indirect_view& operator<<=(const value_type& x) { return apply_scalar_op([](value_type& a, value_type b) { a <<= b; }, x); }
  indirect_view& operator>>=(const value_type& x) { return apply_scalar_op([](value_type& a, value_type b) { a >>= b; }, x); }

  template <value_expression Expr> indirect_view& operator+=(const Expr& e) { return apply_expr_op([](value_type& a, value_type b) { a += b; }, e); }
  template <value_expression Expr> indirect_view& operator-=(const Expr& e) { return apply_expr_op([](value_type& a, value_type b) { a -= b; }, e); }
  template <value_expression Expr> indirect_view& operator*=(const Expr& e) { return apply_expr_op([](value_type& a, value_type b) { a *= b; }, e); }
  template <value_expression Expr> indirect_view& operator/=(const Expr& e) { return apply_expr_op([](value_type& a, value_type b) { a /= b; }, e); }
  template <value_expression Expr> indirect_view& operator%=(const Expr& e) { return apply_expr_op([](value_type& a, value_type b) { a %= b; }, e); }
  template <value_expression Expr> indirect_view& operator&=(const Expr& e) { return apply_expr_op([](value_type& a, value_type b) { a &= b; }, e); }
  template <value_expression Expr> indirect_view& operator|=(const Expr& e) { return apply_expr_op([](value_type& a, value_type b) { a |= b; }, e); }
  template <value_expression Expr> indirect_view& operator^=(const Expr& e) { return apply_expr_op([](value_type& a, value_type b) { a ^= b; }, e); }
  template <value_expression Expr> indirect_view& operator<<=(const Expr& e) { return apply_expr_op([](value_type& a, value_type b) { a <<= b; }, e); }
  template <value_expression Expr> indirect_view& operator>>=(const Expr& e) { return apply_expr_op([](value_type& a, value_type b) { a >>= b; }, e); }
  template <value_expression Expr> indirect_view& operator=(const Expr& expr) {
    if constexpr (nc_is_array_object_v<Expr>)
      return detail::assign_array_values(*this, expr);
    return apply_expr_op([](value_type& a, value_type b) { a = b; }, expr);
  }

  // clang-format on

private:
  explicit indirect_view(detail::indexing::mdspan_desc<mdspan_type> desc) : desc_(std::move(desc)) {}
  friend struct detail::indexing::view_factory;

  template <template <class> class Op> auto apply_unary_op() const {
    return detail::make_unary_op<Op<value_type>>(*this);
  }
  template <class Op> indirect_view& apply_scalar_op(Op op, value_type x) {
    for (size_type i = 0; i < size(); ++i)
      op(flat_unchecked(i), x);
    return *this;
  }
  template <class Op, class Expr> indirect_view& apply_expr_op(Op op, const Expr& expr) {
    detail::check_shape_match(*this, expr);
    for (size_type i = 0; i < size(); ++i)
      op(flat_unchecked(i), expr.flat_unchecked(i));
    return *this;
  }
  template <class, class, class> friend class indirect_view;
  detail::indexing::mdspan_desc<mdspan_type> desc_;
};

namespace detail {
namespace indexing {

inline std::vector<size_type> to_indices_vector(const uvec& arg) {
  if (arg.empty())
    return {};
  return std::vector<size_type>(arg.data(), arg.data() + arg.size());
}

template <class PaddedTuple, std::size_t... Is> constexpr size_type count_scalars_impl(std::index_sequence<Is...>) {
  return ((scalar_index<std::remove_cvref_t<std::tuple_element_t<Is, PaddedTuple>>> ? 1 : 0) + ... + 0);
}

template <class PaddedTuple> constexpr size_type count_scalars() {
  return count_scalars_impl<PaddedTuple>(std::make_index_sequence<std::tuple_size_v<PaddedTuple>>{});
}

template <size_type I, class Tuple> decltype(auto) get_replacement_element(Tuple&& t) {
  using argument_type = std::remove_cvref_t<std::tuple_element_t<I, std::remove_cvref_t<Tuple>>>;
  if constexpr (index_array<argument_type>) {
    return ::numcxx::detail::full_extent;
  } else {
    return std::get<I>(std::forward<Tuple>(t));
  }
}

template <class Tuple, std::size_t... Is>
auto make_replacement_args_impl(Tuple&& t, std::index_sequence<Is...>) {
  return std::tuple{get_replacement_element<Is>(std::forward<Tuple>(t))...};
}

template <class Tuple> auto make_replacement_args(Tuple&& t) {
  return make_replacement_args_impl(
      std::forward<Tuple>(t), std::make_index_sequence<std::tuple_size_v<std::remove_cvref_t<Tuple>>>{});
}

template <class Tuple, std::size_t... Is>
auto collect_index_mappings(const Tuple& args, size_type result_rank, std::index_sequence<Is...>) {
  indirect_index_mappings mappings(result_rank);
  size_type result_axis = 0;
  ([&] {
    using argument_type = std::remove_cvref_t<std::tuple_element_t<Is, std::remove_cvref_t<Tuple>>>;
    if constexpr (!scalar_index<argument_type>) {
      if constexpr (index_array<argument_type>)
        mappings[result_axis] = to_indices_vector(std::get<Is>(args));
      ++result_axis;
    }
  }(), ...);
  return mappings;
}

template <class BaseView>
auto make_indirect_view_from_base(BaseView&& base_view,
                                  indirect_index_mappings mappings) {
  using base_view_type = std::decay_t<BaseView>;
  constexpr size_type ResultRank = base_view_type::rank();

  using element_type = typename base_view_type::element_type;
  using view_type = indirect_view<element_type, ::numcxx::dextents<ResultRank>, default_layout>;
  using extents_type = typename view_type::extents_type;
  using accessor_type = typename view_type::accessor_type;

  NUMCXX_ASSERT(mappings.size() == ResultRank, "indirect mapping rank mismatch");
  std::array<size_type, ResultRank> view_extents{};
  std::array<size_type, ResultRank> axis_offsets{};
  std::array<size_type, ResultRank> strides{};
  std::array<bool, ResultRank> reverse_dims = base_view.reverse_dims();
  for (size_type r = 0; r < ResultRank; ++r) {
    view_extents[r] = static_cast<size_type>(base_view.extent(r));
    strides[r] = static_cast<size_type>(base_view.stride(r));
    if (mappings[r]) {
      auto& indices = *mappings[r];
      for (auto& index : indices) {
        check_indirect_index(index, view_extents[r]);
        if (reverse_dims[r])
          index = view_extents[r] - 1 - index;
        index *= strides[r];
      }
      view_extents[r] = indices.size();
      reverse_dims[r] = false;
    }
  }

  using mdspan_type = typename view_type::mdspan_type;
  mdspan_type span(base_view.data_handle(), extents_type(view_extents),
                   accessor_type(std::move(mappings), 0, axis_offsets, view_extents, strides));
  return view_factory::make<view_type>(mdspan_desc<mdspan_type>(std::move(span), reverse_dims));
}

template <std::size_t Rank, typename MdSpan, typename... Args>
[[nodiscard]]
auto make_indirect_view_padded(MdSpan&& src, Args&&... args) {
  static_assert(sizeof...(Args) <= Rank, "Number of arguments cannot exceed array rank");

  auto padded_args = pad_with_full_extents<Rank - sizeof...(Args)>(std::forward<Args>(args)...);

  using PaddedTuple = decltype(padded_args);
  constexpr size_type NumScalars = count_scalars<PaddedTuple>();
  constexpr size_type ResultRank = Rank - NumScalars;
  static_assert(ResultRank >= 1, "Result rank must be at least 1");

  auto mappings = collect_index_mappings(padded_args, ResultRank,
                                         std::make_index_sequence<std::tuple_size_v<PaddedTuple>>{});
  auto replacement_args = make_replacement_args(padded_args);

  auto base_view = std::apply(
      [&src](auto&&... idxs) {
        return make_gslice_view(std::forward<MdSpan>(src), std::forward<decltype(idxs)>(idxs)...);
      },
      replacement_args);

  return make_indirect_view_from_base(std::move(base_view), std::move(mappings));
}

template <std::size_t Rank, typename MdSpan, std::size_t N, typename... Args>
[[nodiscard]]
auto make_indirect_view_padded_with_reverse_dims(MdSpan&& src, const std::array<bool, N>& src_reverse_dims,
                                                 Args&&... args) {
  static_assert(N == Rank, "src_reverse_dims must match array rank");
  static_assert(sizeof...(Args) <= Rank, "Number of arguments cannot exceed array rank");

  auto padded_args = pad_with_full_extents<Rank - sizeof...(Args)>(std::forward<Args>(args)...);

  using PaddedTuple = decltype(padded_args);
  constexpr size_type NumScalars = count_scalars<PaddedTuple>();
  constexpr size_type ResultRank = Rank - NumScalars;
  static_assert(ResultRank >= 1, "Result rank must be at least 1");

  auto mappings = collect_index_mappings(padded_args, ResultRank,
                                         std::make_index_sequence<std::tuple_size_v<PaddedTuple>>{});
  auto replacement_args = make_replacement_args(padded_args);

  auto base_view = std::apply(
      [&src, &src_reverse_dims](auto&&... idxs) {
        return make_gslice_view_with_reverse_dims(std::forward<MdSpan>(src), src_reverse_dims,
                                                  std::forward<decltype(idxs)>(idxs)...);
      },
      replacement_args);

  return make_indirect_view_from_base(std::move(base_view), std::move(mappings));
}

template <class View, class Tuple, std::size_t... Is>
auto make_indirect_view_from_indirect_impl(View& source, const Tuple& args, std::index_sequence<Is...>) {
  constexpr size_type Rank = std::remove_cvref_t<View>::rank();
  constexpr size_type NumScalars = count_scalars<Tuple>();
  constexpr size_type ResultRank = Rank - NumScalars;
  static_assert(ResultRank >= 1, "Result rank must be at least one");

  using view_type = indirect_view<typename std::remove_cvref_t<View>::element_type,
                                  ::numcxx::dextents<ResultRank>, default_layout>;
  using extents_type = typename view_type::extents_type;
  using accessor_type = typename view_type::accessor_type;

  const auto& source_accessor = source.accessor();
  indirect_index_mappings mappings(ResultRank);
  std::array<size_type, ResultRank> result_extents{};
  std::array<size_type, ResultRank> axis_offsets{};
  std::array<size_type, ResultRank> strides{};
  std::array<bool, ResultRank> reverse_dims{};
  size_type result_axis = 0;
  size_type base_offset = source_accessor.base_offset();

  ([&] {
    using argument_type = std::remove_cvref_t<std::tuple_element_t<Is, std::remove_cvref_t<Tuple>>>;
    const size_type dim_len = static_cast<size_type>(source.extent(Is));
    const bool src_reversed = source.reverse_dims()[Is];

    if constexpr (scalar_index<argument_type>) {
      const index_type idx = static_cast<index_type>(std::get<Is>(args));
      check_index(idx, dim_len, "scalar index");
      const size_type coordinate = normalize_index(idx, dim_len, src_reversed);
      base_offset += source_accessor.axis_offset(Is, coordinate);
    } else {
      if constexpr (index_array<argument_type>) {
        const auto indices = to_indices_vector(std::get<Is>(args));
        auto& mapping = mappings[result_axis];
        mapping.emplace();
        mapping->reserve(indices.size());
        for (auto index : indices) {
          check_indirect_index(index, dim_len);
          const size_type coordinate = src_reversed ? dim_len - 1 - index : index;
          mapping->push_back(source_accessor.axis_offset(Is, coordinate));
        }
        result_extents[result_axis] = indices.size();
      } else {
        const axis_selection selection = make_axis_selection(std::get<Is>(args), dim_len, src_reversed);
        result_extents[result_axis] = selection.extent;
        reverse_dims[result_axis] = selection.reversed;

        if (source_accessor.index_mappings()[Is]) {
          auto& mapping = mappings[result_axis];
          mapping.emplace();
          mapping->reserve(selection.extent);
          for (size_type i = 0; i < selection.extent; ++i)
            mapping->push_back(source_accessor.axis_offset(Is, selection.start + i * selection.step));
        } else {
          axis_offsets[result_axis] =
              source_accessor.axis_offsets()[Is] + selection.start * source_accessor.strides()[Is];
          strides[result_axis] = source_accessor.strides()[Is] * selection.step;
        }
      }
      ++result_axis;
    }
  }(), ...);

  using mdspan_type = typename view_type::mdspan_type;
  mdspan_type span(source.data_handle(), extents_type(result_extents),
                   accessor_type(std::move(mappings), base_offset, axis_offsets, result_extents, strides));
  return view_factory::make<view_type>(mdspan_desc<mdspan_type>(std::move(span), reverse_dims));
}

template <size_type Rank, class View, class... Args>
auto make_indirect_view_from_indirect(View& source, Args&&... args) {
  static_assert(sizeof...(Args) <= Rank, "Number of arguments cannot exceed array rank");
  auto padded_args = pad_with_full_extents<Rank - sizeof...(Args)>(std::forward<Args>(args)...);
  return make_indirect_view_from_indirect_impl(
      source, padded_args, std::make_index_sequence<std::tuple_size_v<decltype(padded_args)>>{});
}

} // namespace indexing
} // namespace detail

// [numcxx.mask_view]

namespace detail {
// clang-format off
template <class Tp> class mask_accessor {
public:
  using element_type     = Tp;
  using reference        = element_type &;
  using data_handle_type = element_type *;
  using offset_policy    = mask_accessor;

           mask_accessor() = default;
  explicit mask_accessor(std::vector<size_type> idxs) : indices_(std::move(idxs)) {}

  reference access(const data_handle_type p, const size_type i) const noexcept {
    NUMCXX_ASSERT(i < indices_.size(), "mask_accessor::access: index out of bounds");
    return p[indices_[i]];
  }

  data_handle_type offset(const data_handle_type p, const size_type i) const noexcept { return p + indices_[i]         ; }
  friend bool operator==(const mask_accessor &a, const mask_accessor &b)   noexcept { return a.indices_ == b.indices_; }

private:
  std::vector<size_type> indices_;
};
// clang-format on
} // namespace detail

template <class ElementType> class mask_view {
public:
  // clang-format off
  // element
  using element_type = ElementType;
  using   value_type = std::remove_cv_t<element_type>;

  // extents
  using extents_type = dextents<1>;
  using   index_type = typename extents_type::index_type;
  using    size_type = typename extents_type::size_type;
  using    rank_type = typename extents_type::rank_type;

  // layout and accessor
  using         layout_type = default_layout;
  using const_accessor_type = detail::mask_accessor<const element_type>;
  using       accessor_type = detail::mask_accessor<      element_type>;

  // mdspan
  using   const_mdspan_type = detail::mdspan<const element_type, extents_type, layout_type, const_accessor_type>;
  using         mdspan_type = detail::mdspan<      element_type, extents_type, layout_type,       accessor_type>;

  // reference
  using const_reference = typename const_mdspan_type::reference;
  using       reference = typename       mdspan_type::reference;

  // Constness of a view handle is shallow, like std::mdspan/std::span.
  // Use a view with const element_type for read-only access.

  // data_handle
  using const_data_handle_type = typename const_mdspan_type::data_handle_type;
  using       data_handle_type = typename       mdspan_type::data_handle_type;

  static constexpr  rank_type  rank        (           )       noexcept { return extents_type::rank()          ; }
  static constexpr  rank_type  rank_dynamic(           )       noexcept { return extents_type::rank_dynamic()  ; }
  static constexpr  size_type static_extent(rank_type r)       noexcept { return extents_type::static_extent(r); }
         constexpr index_type        extent(rank_type r) const noexcept { return desc_.source().extent(r); }

  //--------------------------------------------------------------------------------
  // [numcxx.mask_view.cons], mask_view constructors, destructor, and assignment

  // construct/destroy:
  mask_view() = delete;
  mask_view(const mask_view &) = default;
  mask_view(mask_view &&) noexcept = default;
  mask_view &operator=(const mask_view &v) { return detail::assign_array_values(*this, v); }
  ~mask_view() = default;

  [[nodiscard]] reference     operator[]( size_type i) const {                         return flat_unchecked(i); }
  [[nodiscard]]       reference     operator[]( size_type i)       {                         return flat_unchecked(i); }
  [[nodiscard]] reference     operator()(index_type i) const { desc_.check_indices(i); return flat_unchecked(detail::indexing::normalize_index(i, size())); }
  [[nodiscard]]       reference     operator()(index_type i)       { desc_.check_indices(i); return flat_unchecked(detail::indexing::normalize_index(i, size())); }

  [[nodiscard]] reference flat_unchecked( size_type i) const { return desc_.source().accessor().offset(desc_.source().data_handle(), i)[0]; }
  [[nodiscard]]       reference flat_unchecked( size_type i)       { return desc_.source().accessor().offset(desc_.source().data_handle(), i)[0]; }
  [[nodiscard]] reference flat          (index_type i) const { detail::indexing::check_index(i, size(), "mask_view::flat"); return flat_unchecked(detail::indexing::normalize_index(i, size())); }
  [[nodiscard]]       reference flat          (index_type i)       { detail::indexing::check_index(i, size(), "mask_view::flat"); return flat_unchecked(detail::indexing::normalize_index(i, size())); }

  [[nodiscard]] value_type sum() const { return detail::reduce_sum(*this); }
  [[nodiscard]] value_type min() const { return detail::reduce_min(*this); }
  [[nodiscard]] value_type max() const { return detail::reduce_max(*this); }
  [[nodiscard]] value_type prod() const { return detail::reduce_prod(*this); }
  [[nodiscard]] detail::reduction_mean_type_t<value_type> mean() const { return detail::reduce_mean(*this); }
  [[nodiscard]] detail::reduction_real_type_t<value_type> var() const { return detail::reduce_var(*this); }
  [[nodiscard]] detail::reduction_real_type_t<value_type> std() const { return detail::reduce_std(*this); }
  [[nodiscard]] size_type argmin() const { return detail::reduce_argmin(*this); }
  [[nodiscard]] size_type argmax() const { return detail::reduce_argmax(*this); }
  [[nodiscard]] bool any() const { return detail::reduce_any(*this); }
  [[nodiscard]] bool all() const { return detail::reduce_all(*this); }

  // unary operators:
  auto operator+() const { return apply_unary_op<detail::nc_unary_plus>(); }
  auto operator-() const { return apply_unary_op<std::negate>          (); }
  auto operator~() const { return apply_unary_op<detail::nc_bit_not>   (); }
  auto operator!() const { return apply_unary_op<std::logical_not>     (); }

  // computed assignment:
  mask_view &operator=  (const value_type &x) { return apply_scalar_op([](value_type &a, value_type b) { a = b  ; }, x); }
  mask_view &operator+= (const value_type &x) { return apply_scalar_op([](value_type &a, value_type b) { a += b ; }, x); }
  mask_view &operator-= (const value_type &x) { return apply_scalar_op([](value_type &a, value_type b) { a -= b ; }, x); }
  mask_view &operator*= (const value_type &x) { return apply_scalar_op([](value_type &a, value_type b) { a *= b ; }, x); }
  mask_view &operator/= (const value_type &x) { return apply_scalar_op([](value_type &a, value_type b) { a /= b ; }, x); }
  mask_view &operator%= (const value_type &x) { return apply_scalar_op([](value_type &a, value_type b) { a %= b ; }, x); }
  mask_view &operator&= (const value_type &x) { return apply_scalar_op([](value_type &a, value_type b) { a &= b ; }, x); }
  mask_view &operator|= (const value_type &x) { return apply_scalar_op([](value_type &a, value_type b) { a |= b ; }, x); }
  mask_view &operator^= (const value_type &x) { return apply_scalar_op([](value_type &a, value_type b) { a ^= b ; }, x); }
  mask_view &operator<<=(const value_type &x) { return apply_scalar_op([](value_type &a, value_type b) { a <<= b; }, x); }
  mask_view &operator>>=(const value_type &x) { return apply_scalar_op([](value_type &a, value_type b) { a >>= b; }, x); }

  template <value_expression Expr> mask_view &operator=  (const Expr& v) {
    if constexpr (nc_is_array_object_v<Expr>)
      return detail::assign_array_values(*this, v);
    return apply_expr_op([](value_type& a, value_type b) { a = b  ; }, v);
  }
  template <value_expression Expr> mask_view &operator+= (const Expr& v) { return apply_expr_op([](value_type& a, value_type b) { a += b ; }, v); }
  template <value_expression Expr> mask_view &operator-= (const Expr& v) { return apply_expr_op([](value_type& a, value_type b) { a -= b ; }, v); }
  template <value_expression Expr> mask_view &operator*= (const Expr& v) { return apply_expr_op([](value_type& a, value_type b) { a *= b ; }, v); }
  template <value_expression Expr> mask_view &operator/= (const Expr& v) { return apply_expr_op([](value_type& a, value_type b) { a /= b ; }, v); }
  template <value_expression Expr> mask_view &operator%= (const Expr& v) { return apply_expr_op([](value_type& a, value_type b) { a %= b ; }, v); }
  template <value_expression Expr> mask_view &operator&= (const Expr& v) { return apply_expr_op([](value_type& a, value_type b) { a &= b ; }, v); }
  template <value_expression Expr> mask_view &operator|= (const Expr& v) { return apply_expr_op([](value_type& a, value_type b) { a |= b ; }, v); }
  template <value_expression Expr> mask_view &operator^= (const Expr& v) { return apply_expr_op([](value_type& a, value_type b) { a ^= b ; }, v); }
  template <value_expression Expr> mask_view &operator<<=(const Expr& v) { return apply_expr_op([](value_type& a, value_type b) { a <<= b; }, v); }
  template <value_expression Expr> mask_view &operator>>=(const Expr& v) { return apply_expr_op([](value_type& a, value_type b) { a >>= b; }, v); }

  // observers
  [[nodiscard]] constexpr              size_type         size() const noexcept { return desc_.source().size(); }
  [[nodiscard]] constexpr                   bool        empty() const noexcept { return desc_.source().empty(); }
  [[nodiscard]] constexpr const     extents_type&     extents() const noexcept { return desc_.source().extents(); }
  [[nodiscard]] constexpr const data_handle_type& data_handle() const noexcept { return desc_.source().data_handle(); }

  // clang-format on

private:
  template <typename MdSpan>
  static mdspan_type make_span_from_offsets(const MdSpan& data_span, std::vector<size_type> offsets) {
    auto base = data_span.data_handle();
    extents_type ext(offsets.size());
    auto acc = detail::mask_accessor<element_type>(std::move(offsets));
    return mdspan_type(base, ext, acc);
  }

  template <typename MdSpan>
  explicit mask_view(const MdSpan& data_span, std::vector<size_type> offsets)
      : desc_(make_span_from_offsets(data_span, std::move(offsets))) {}

  template <template <class> class Op> auto apply_unary_op() const {
    return detail::make_unary_op<Op<value_type>>(*this);
  }

  template <typename Op> mask_view& apply_scalar_op(Op&& op, const value_type& x) {
    for (size_type i = 0; i < size(); ++i)
      op(flat_unchecked(i), x);
    return *this;
  }

  template <class Op, class Expr> mask_view& apply_expr_op(Op&& op, const Expr& expr) {
    detail::check_shape_match(*this, expr);
    for (size_type i = 0; i < size(); ++i)
      op(flat_unchecked(i), expr.flat_unchecked(i));
    return *this;
  }

  template <class, class, class> friend class ndarray;
  template <class, class, class> friend class gslice_view;

  detail::indexing::mdspan_desc<mdspan_type> desc_;
};

// [numcxx.expression_template]

// Expression nodes are evaluated in flat default_layout order.
//
// flat(i) accesses the element at linear index i as if the expression
// used default_layout, independent of each operand's physical layout.

// Provides evaluation and reduction APIs for a value expression.
template <class ValExpr> class nc_val_expr {
  using RmExpr = std::remove_cvref_t<ValExpr>;
  static_assert(nc_is_val_expr_v<RmExpr>, "nc_val_expr requires a value expression");

  ValExpr expr_;

public:
  // element
  using value_type = typename RmExpr::value_type;
  using element_type = value_type;

  // extents
  using extents_type = typename RmExpr::extents_type;
  using index_type = typename extents_type::index_type;
  using size_type = typename extents_type::size_type;
  using rank_type = typename extents_type::rank_type;

  // ndarray
  using ndarray_type = ndarray<value_type, extents_type, default_layout>;

  static constexpr rank_type rank() noexcept { return extents_type::rank(); }
  static constexpr rank_type rank_dynamic() noexcept { return extents_type::rank_dynamic(); }
  static constexpr size_type static_extent(rank_type r) noexcept { return extents_type::static_extent(r); }
  constexpr index_type extent(rank_type r) const noexcept { return expr_.extent(r); }

  explicit nc_val_expr(const RmExpr& e) : expr_(e) {}

  [[nodiscard]] value_type flat(size_type i) const {
    detail::indexing::check_index(i, size(), "nc_val_expr::flat");
    return flat_unchecked(i);
  }
  // Internal API (not stable): unchecked flat access; requires i < size().
  [[nodiscard]] value_type flat_unchecked(size_type i) const { return expr_.flat_unchecked(i); }

  // TODO:
  // - Support lazy slicing of expressions, e.g. (a + b)(slice(...)).
  // - Support lazy mask-based selection of expressions.
  // - Support lazy indirect indexing of expressions.

  // clang-format off
  auto operator+() const { return apply_unary_op<detail::nc_unary_plus>(); }
  auto operator-() const { return apply_unary_op<std::negate>          (); }
  auto operator~() const { return apply_unary_op<detail::nc_bit_not>   (); }
  auto operator!() const { return apply_unary_op<std::logical_not>     (); }
  // clang-format on

  [[nodiscard]] auto eval() const { return ndarray_type(*this); }

  [[nodiscard]] constexpr size_type size() const noexcept { return expr_.size(); }
  [[nodiscard]] constexpr bool empty() const noexcept { return expr_.empty(); }
  [[nodiscard]] constexpr const extents_type& extents() const noexcept { return expr_.extents(); }

  [[nodiscard]] value_type sum() const { return detail::reduce_sum(*this); }
  [[nodiscard]] value_type min() const { return detail::reduce_min(*this); }
  [[nodiscard]] value_type max() const { return detail::reduce_max(*this); }
  [[nodiscard]] value_type prod() const { return detail::reduce_prod(*this); }
  [[nodiscard]] detail::reduction_mean_type_t<value_type> mean() const { return detail::reduce_mean(*this); }
  [[nodiscard]] detail::reduction_real_type_t<value_type> var() const { return detail::reduce_var(*this); }
  [[nodiscard]] detail::reduction_real_type_t<value_type> std() const { return detail::reduce_std(*this); }
  [[nodiscard]] size_type argmin() const { return detail::reduce_argmin(*this); }
  [[nodiscard]] size_type argmax() const { return detail::reduce_argmax(*this); }
  [[nodiscard]] bool any() const { return detail::reduce_any(*this); }
  [[nodiscard]] bool all() const { return detail::reduce_all(*this); }

  template <template <class> class Op> auto apply_unary_op() const {
    return detail::make_unary_op<Op<value_type>>(*this);
  }
};

template <class Tp> class nc_scalar_expr {
public:
  // element
  using element_type = Tp;
  using value_type = std::remove_cv_t<Tp>;

  explicit nc_scalar_expr(const value_type& t) : t_(t) {}
  [[nodiscard]] value_type flat(size_type) const { return t_; }
  [[nodiscard]] value_type flat_unchecked(size_type) const { return t_; }

private:
  value_type t_;
};

namespace detail {

// Keep array-like leaves by reference; expression nodes and scalar operands
// remain inexpensive values. Contiguous default-layout ndarrays also cache
// their data pointer inside expression nodes so the fused evaluation loop sees
// an invariant source pointer and can be vectorized by the compiler.
template <class T> struct nc_operand_storage {
  using type = std::remove_cvref_t<T>;
};

template <class Array> struct nc_contiguous_operand {
  using value_type = typename Array::value_type;
  using size_type = typename Array::size_type;

  const Array* array_;
  const value_type* data_;

  constexpr explicit nc_contiguous_operand(const Array& array) noexcept : array_(&array), data_(array.data()) {}

  [[nodiscard]] constexpr const value_type& flat_unchecked(size_type i) const noexcept { return data_[i]; }
  [[nodiscard]] constexpr size_type size() const noexcept { return array_->size(); }
  [[nodiscard]] constexpr bool empty() const noexcept { return array_->empty(); }
  [[nodiscard]] constexpr const typename Array::extents_type& extents() const noexcept { return array_->extents(); }
  [[nodiscard]] constexpr typename Array::index_type extent(typename Array::rank_type r) const noexcept {
    return array_->extent(r);
  }
};

template <class Tp, class Ex, class Lp> struct nc_operand_storage<ndarray<Tp, Ex, Lp>> {
  using type = std::conditional_t<std::same_as<Lp, default_layout>, nc_contiguous_operand<ndarray<Tp, Ex, Lp>>,
                                  const ndarray<Tp, Ex, Lp>&>;
};

template <class Tp, class Ex, class Lp> struct nc_operand_storage<gslice_view<Tp, Ex, Lp>> {
  using type = const gslice_view<Tp, Ex, Lp>&;
};

template <class Tp, class Ex, class Lp> struct nc_operand_storage<indirect_view<Tp, Ex, Lp>> {
  using type = const indirect_view<Tp, Ex, Lp>&;
};

template <class Tp> struct nc_operand_storage<mask_view<Tp>> {
  using type = const mask_view<Tp>&;
};

template <class T> using nc_operand_storage_t = typename nc_operand_storage<std::remove_cvref_t<T>>::type;

} // namespace detail

template <class Op, class A0> struct nc_unary_op {
  Op op_;
  detail::nc_operand_storage_t<A0> a0_;

  using RmA0 = std::remove_cvref_t<A0>;
  static_assert(nc_has_extents_v<RmA0>, "nc_unary_op requires an array operand");

  // element
  using value_type = std::decay_t<decltype(std::declval<Op>()(std::declval<const A0&>().flat(0)))>;
  using element_type = value_type;

  // extents
  using extents_type = typename RmA0::extents_type;
  using index_type = typename extents_type::index_type;
  using size_type = typename extents_type::size_type;
  using rank_type = typename extents_type::rank_type;

  static constexpr rank_type rank() noexcept { return extents_type::rank(); }
  static constexpr rank_type rank_dynamic() noexcept { return extents_type::rank_dynamic(); }
  static constexpr size_type static_extent(rank_type r) noexcept { return extents_type::static_extent(r); }
  constexpr index_type extent(rank_type r) const noexcept { return a0_.extent(r); }

  nc_unary_op(const Op& op, const A0& a0) : op_(op), a0_(a0) {}

  [[nodiscard]] value_type flat(size_type i) const { return flat_unchecked(i); }

  [[nodiscard]] value_type flat_unchecked(size_type i) const { return op_(a0_.flat_unchecked(i)); }

  [[nodiscard]] constexpr size_type size() const noexcept { return a0_.size(); }

  [[nodiscard]] constexpr bool empty() const noexcept { return a0_.empty(); }

  [[nodiscard]] constexpr const extents_type& extents() const noexcept { return a0_.extents(); }
};

template <class Op, class A0, class A1> struct nc_binary_op {
  Op op_;
  detail::nc_operand_storage_t<A0> a0_;
  detail::nc_operand_storage_t<A1> a1_;

  using RmA0 = std::remove_cvref_t<A0>;
  using RmA1 = std::remove_cvref_t<A1>;
  static_assert(nc_has_extents_v<RmA0> || nc_has_extents_v<RmA1>, "nc_binary_op requires at least one array operand");

  // element
  using value_type =
      std::decay_t<decltype(std::declval<Op>()(std::declval<const A0&>().flat(0), std::declval<const A1&>().flat(0)))>;
  using element_type = value_type;

  // extents
  using array_operand_type = std::conditional_t<nc_has_extents_v<RmA0>, RmA0, RmA1>;
  using extents_type = typename array_operand_type::extents_type;
  using index_type = typename extents_type::index_type;
  using size_type = typename extents_type::size_type;
  using rank_type = typename extents_type::rank_type;

  static constexpr rank_type rank() noexcept { return extents_type::rank(); }
  static constexpr rank_type rank_dynamic() noexcept { return extents_type::rank_dynamic(); }
  static constexpr size_type static_extent(rank_type r) noexcept { return extents_type::static_extent(r); }
  constexpr index_type extent(rank_type r) const noexcept { return extents().extent(r); }

  nc_binary_op(const Op& op, const A0& a0, const A1& a1) : op_(op), a0_(a0), a1_(a1) {
    if constexpr (nc_has_extents_v<RmA0> && nc_has_extents_v<RmA1>)
      detail::check_shape_match(a0, a1);
  }

  [[nodiscard]] value_type flat(size_type i) const { return flat_unchecked(i); }

  [[nodiscard]] value_type flat_unchecked(size_type i) const {
    return op_(a0_.flat_unchecked(i), a1_.flat_unchecked(i));
  }

  [[nodiscard]] constexpr size_type size() const noexcept {
    if constexpr (nc_has_extents_v<RmA0>) {
      return a0_.size();
    } else {
      return a1_.size();
    }
  }

  [[nodiscard]] constexpr bool empty() const noexcept { return size() == 0; }

  [[nodiscard]] constexpr const extents_type& extents() const noexcept {
    if constexpr (nc_has_extents_v<RmA0>) {
      return a0_.extents();
    } else {
      return a1_.extents();
    }
  }
};


namespace detail {
template <class Op, class Expr> inline auto make_unary_op(const Expr& x) {
  using OpType = nc_unary_op<Op, Expr>;
  OpType node(Op{}, x);
  return nc_val_expr<OpType>(node);
}

template <class Op, class Expr1, class Expr2> inline auto make_expr_expr(const Expr1& x, const Expr2& y) {
  using OpType = nc_binary_op<Op, Expr1, Expr2>;
  OpType node(Op{}, x, y);
  return nc_val_expr<OpType>(node);
}

template <class Op, class Expr> inline auto make_expr_scalar(const Expr& x, const auto& y) {
  using scalar_type = std::remove_cvref_t<decltype(y)>;
  using OpType = nc_binary_op<Op, Expr, nc_scalar_expr<scalar_type>>;
  OpType node(Op{}, x, nc_scalar_expr<scalar_type>(y));
  return nc_val_expr<OpType>(node);
}

template <class Op, class Expr> inline auto make_scalar_expr(const auto& x, const Expr& y) {
  using scalar_type = std::remove_cvref_t<decltype(x)>;
  using OpType = nc_binary_op<Op, nc_scalar_expr<scalar_type>, Expr>;
  OpType node(Op{}, nc_scalar_expr<scalar_type>(x), y);
  return nc_val_expr<OpType>(node);
}

template <class T> struct complex_component {
  using type = T;
  static constexpr bool is_complex = false;
};

template <class T> struct complex_component<std::complex<T>> {
  using type = T;
  static constexpr bool is_complex = true;
};

template <class T> using complex_component_t = typename complex_component<std::remove_cvref_t<T>>::type;

template <class T, class U,
          bool IsComplex = complex_component<std::remove_cvref_t<T>>::is_complex ||
                           complex_component<std::remove_cvref_t<U>>::is_complex>
struct promoted_type {
  using type = std::common_type_t<std::remove_cvref_t<T>, std::remove_cvref_t<U>>;
};

template <class T, class U> struct promoted_type<T, U, true> {
  using type = std::complex<std::common_type_t<complex_component_t<T>, complex_component_t<U>>>;
};

template <class T, class U> using promoted_type_t = typename promoted_type<T, U>::type;
} // namespace detail

// Expression nodes reference array-like operands (contiguous ndarrays also cache
// their data pointer); consume them before operands go out of scope, are moved,
// or are reallocated.
// clang-format off
#define NUMCXX_MAKE_UNARY_FN(FN, FUNCTOR)                                      \
  template <value_expression E>                                                \
  [[nodiscard]] inline auto FN(const E& x) {                                   \
    return detail::make_unary_op<FUNCTOR<typename E::value_type>>(x);          \
  }

#define NUMCXX_MAKE_BINARY_OP(OP, FUNCTOR)                                     \
  template <value_expression E1, value_expression E2>                          \
  inline auto operator OP(const E1 &x, const E2 &y) {                          \
    using value_type = detail::promoted_type_t<typename E1::value_type,        \
                                               typename E2::value_type>;       \
    return detail::make_expr_expr<FUNCTOR<value_type>>(x, y);                  \
  }                                                                            \
  template <value_expression E, class S>                                       \
    requires (!value_expression<S>)                                            \
  inline auto operator OP(const E &x, const S &y) {                            \
    using value_type = detail::promoted_type_t<typename E::value_type, S>;     \
    return detail::make_expr_scalar<FUNCTOR<value_type>>(x, y);                \
  }                                                                            \
  template <class S, value_expression E>                                       \
    requires (!value_expression<S>)                                            \
  inline auto operator OP(const S &x, const E &y) {                            \
    using value_type = detail::promoted_type_t<S, typename E::value_type>;     \
    return detail::make_scalar_expr<FUNCTOR<value_type>>(x, y);                \
  }

#define NUMCXX_MAKE_BINARY_FN(FN, FUNCTOR)                                     \
  template <value_expression E1, value_expression E2>                          \
  inline auto FN(const E1 &x, const E2 &y) {                                   \
    using value_type = detail::promoted_type_t<typename E1::value_type,        \
                                               typename E2::value_type>;       \
    return detail::make_expr_expr<FUNCTOR<value_type>>(x, y);                  \
  }                                                                            \
  template <value_expression E, class S>                                       \
    requires (!value_expression<S>)                                            \
  inline auto FN(const E &x, const S &y) {                                     \
    using value_type = detail::promoted_type_t<typename E::value_type, S>;     \
    return detail::make_expr_scalar<FUNCTOR<value_type>>(x, y);                \
  }                                                                            \
  template <class S, value_expression E>                                       \
    requires (!value_expression<S>)                                            \
  inline auto FN(const S &x, const E &y) {                                     \
    using value_type = detail::promoted_type_t<S, typename E::value_type>;     \
    return detail::make_scalar_expr<FUNCTOR<value_type>>(x, y);                \
  }

template <class Tp> struct nc_bit_shift_left  { Tp operator()(const Tp &x, const Tp &y) const { return x << y; } };
template <class Tp> struct nc_bit_shift_right { Tp operator()(const Tp &x, const Tp &y) const { return x >> y; } };

template <class Tp> struct nc_abs_expr   { Tp operator()(const Tp& x) const { return std::abs  (x); } };
template <class Tp> struct nc_acos_expr  { Tp operator()(const Tp& x) const { return std::acos (x); } };
template <class Tp> struct nc_asin_expr  { Tp operator()(const Tp& x) const { return std::asin (x); } };
template <class Tp> struct nc_atan_expr  { Tp operator()(const Tp& x) const { return std::atan (x); } };
template <class Tp> struct nc_cos_expr   { Tp operator()(const Tp& x) const { return std::cos  (x); } };
template <class Tp> struct nc_cosh_expr  { Tp operator()(const Tp& x) const { return std::cosh (x); } };
template <class Tp> struct nc_exp_expr   { Tp operator()(const Tp& x) const { return std::exp  (x); } };
template <class Tp> struct nc_log_expr   { Tp operator()(const Tp& x) const { return std::log  (x); } };
template <class Tp> struct nc_log10_expr { Tp operator()(const Tp& x) const { return std::log10(x); } };
template <class Tp> struct nc_sin_expr   { Tp operator()(const Tp& x) const { return std::sin  (x); } };
template <class Tp> struct nc_sinh_expr  { Tp operator()(const Tp& x) const { return std::sinh (x); } };
template <class Tp> struct nc_sqrt_expr  { Tp operator()(const Tp& x) const { return std::sqrt (x); } };
template <class Tp> struct nc_tan_expr   { Tp operator()(const Tp& x) const { return std::tan  (x); } };
template <class Tp> struct nc_tanh_expr  { Tp operator()(const Tp& x) const { return std::tanh (x); } };

template <class Tp> struct nc_atan2_expr { Tp operator()(const Tp& x, const Tp& y) const { return std::atan2(x, y); } };
template <class Tp> struct nc_pow_expr   { Tp operator()(const Tp& x, const Tp& y) const { return std::pow  (x, y); } };

// Real-valued defaults.
template <class Tp> struct nc_conj_expr  { Tp operator()(const Tp& x) const { return x   ; } };
template <class Tp> struct nc_real_expr  { Tp operator()(const Tp& x) const { return x   ; } };
template <class Tp> struct nc_imag_expr  { Tp operator()(const Tp& x) const { return Tp{}; } };
template <class Tp> struct nc_arg_expr   { Tp operator()(const Tp& x) const { return std::arg(std::complex<Tp>(x)); } };
template <class Tp> struct nc_less_expr          { bool operator()(const Tp& x, const Tp& y) const { return detail::reduction_less(x, y); } };
template <class Tp> struct nc_less_equal_expr    { bool operator()(const Tp& x, const Tp& y) const { return x <= y; } };
template <class Tp> struct nc_greater_expr       { bool operator()(const Tp& x, const Tp& y) const { return x > y; } };
template <class Tp> struct nc_greater_equal_expr { bool operator()(const Tp& x, const Tp& y) const { return x >= y; } };

// Complex specializations.
template <class Tp> struct nc_abs_expr          <std::complex<Tp>> { Tp operator()(const std::complex<Tp>& x) const { return std::abs(x); } };
template <class Tp> struct nc_conj_expr         <std::complex<Tp>> { std::complex<Tp> operator()(const std::complex<Tp>& x) const { return std::conj(x); } };
template <class Tp> struct nc_real_expr         <std::complex<Tp>> { Tp operator()(const std::complex<Tp>& x) const { return x.real(); } };
template <class Tp> struct nc_imag_expr         <std::complex<Tp>> { Tp operator()(const std::complex<Tp>& x) const { return x.imag(); } };
template <class Tp> struct nc_arg_expr          <std::complex<Tp>> { Tp operator()(const std::complex<Tp>& x) const { return std::arg(x); } };
template <class Tp> struct nc_less_equal_expr   <std::complex<Tp>> { bool operator()(const std::complex<Tp>& x, const std::complex<Tp>& y) const { return detail::reduction_less(x, y) || x == y; } };
template <class Tp> struct nc_greater_expr      <std::complex<Tp>> { bool operator()(const std::complex<Tp>& x, const std::complex<Tp>& y) const { return detail::reduction_less(y, x)          ; } };
template <class Tp> struct nc_greater_equal_expr<std::complex<Tp>> { bool operator()(const std::complex<Tp>& x, const std::complex<Tp>& y) const { return detail::reduction_less(y, x) || x == y; } };

// applies binary operators to each element of two ndarrays, or a ndarray and a value
NUMCXX_MAKE_BINARY_OP( +, std::plus         )
NUMCXX_MAKE_BINARY_OP( -, std::minus        )
NUMCXX_MAKE_BINARY_OP( *, std::multiplies   )
NUMCXX_MAKE_BINARY_OP( /, std::divides      )
NUMCXX_MAKE_BINARY_OP( %, std::modulus      )
NUMCXX_MAKE_BINARY_OP( &, std::bit_and      )
NUMCXX_MAKE_BINARY_OP( |, std::bit_or       )
NUMCXX_MAKE_BINARY_OP( ^, std::bit_xor      )
NUMCXX_MAKE_BINARY_OP(<<, nc_bit_shift_left )
NUMCXX_MAKE_BINARY_OP(>>, nc_bit_shift_right)
NUMCXX_MAKE_BINARY_OP(&&, std::logical_and  )
NUMCXX_MAKE_BINARY_OP(||, std::logical_or   )

// compares two ndarrays or a ndarray with a value
NUMCXX_MAKE_BINARY_OP(==, std::equal_to     )
NUMCXX_MAKE_BINARY_OP(!=, std::not_equal_to )
NUMCXX_MAKE_BINARY_OP( <, nc_less_expr         )
NUMCXX_MAKE_BINARY_OP(<=, nc_less_equal_expr   )
NUMCXX_MAKE_BINARY_OP( >, nc_greater_expr      )
NUMCXX_MAKE_BINARY_OP(>=, nc_greater_equal_expr)

// absolute function
NUMCXX_MAKE_UNARY_FN( abs, nc_abs_expr )
NUMCXX_MAKE_UNARY_FN(conj, nc_conj_expr)
NUMCXX_MAKE_UNARY_FN(real, nc_real_expr)
NUMCXX_MAKE_UNARY_FN(imag, nc_imag_expr)
NUMCXX_MAKE_UNARY_FN( arg, nc_arg_expr )
NUMCXX_MAKE_UNARY_FN(angle, nc_arg_expr)

// exponential functions
NUMCXX_MAKE_UNARY_FN( exp, nc_exp_expr )
NUMCXX_MAKE_UNARY_FN( log, nc_log_expr )
NUMCXX_MAKE_UNARY_FN(log10,nc_log10_expr)

// power function
NUMCXX_MAKE_BINARY_FN(pow, nc_pow_expr )
NUMCXX_MAKE_UNARY_FN(sqrt, nc_sqrt_expr)

// trigonometric functions
NUMCXX_MAKE_UNARY_FN( sin, nc_sin_expr )
NUMCXX_MAKE_UNARY_FN( cos, nc_cos_expr )
NUMCXX_MAKE_UNARY_FN( tan, nc_tan_expr )
NUMCXX_MAKE_UNARY_FN(asin, nc_asin_expr)
NUMCXX_MAKE_UNARY_FN(acos, nc_acos_expr)
NUMCXX_MAKE_UNARY_FN(atan, nc_atan_expr)
NUMCXX_MAKE_BINARY_FN(atan2, nc_atan2_expr)

// hyperbolic functions
NUMCXX_MAKE_UNARY_FN(sinh, nc_sinh_expr)
NUMCXX_MAKE_UNARY_FN(cosh, nc_cosh_expr)
NUMCXX_MAKE_UNARY_FN(tanh, nc_tanh_expr)
// clang-format on

} // namespace numcxx

#endif // NUMCXX_H_
