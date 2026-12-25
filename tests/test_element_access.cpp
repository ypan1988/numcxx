#include <gtest/gtest.h>
#include <type_traits>

#include "numcxx.h"

using numcxx::slice;

template <class View>
concept HasToMdspan = requires(View& view) { view.to_mdspan(); };

/* ------------------------------------------------------------
 * Helper: fill a 2D ndarray with predictable values
 * a(i, j) = 10*i + j
 * ------------------------------------------------------------ */
static void fill_2d(numcxx::imat& a) {
  for (int i = 0; i < static_cast<int>(a.extent(0)); ++i) {
    for (int j = 0; j < static_cast<int>(a.extent(1)); ++j) {
      a(i, j) = i * 10 + j;
    }
  }
}

/* ============================================================
 * ndarray element access
 * ============================================================ */

TEST(ElementAccess, NdarrayDirectElement) {
  numcxx::imat a(3, 4);
  fill_2d(a);

  EXPECT_EQ(a(0, 0), 0);
  EXPECT_EQ(a(1, 2), 12);
  EXPECT_EQ(a(2, 3), 23);
}

template <class Layout> static void check_partial_indexing() {
  numcxx::ndarray<int, numcxx::dextents<3>, Layout> a(2, 3, 4);
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 3; ++j)
      for (int k = 0; k < 4; ++k)
        a(i, j, k) = i * 100 + j * 10 + k;

  auto plane = a(1);
  static_assert(std::decay_t<decltype(plane)>::extents_type::rank() == 2);
  EXPECT_EQ(plane.extent(0), 3);
  EXPECT_EQ(plane.extent(1), 4);
  EXPECT_EQ(plane(2, 3), 123);

  auto line = a(1, 2);
  static_assert(std::decay_t<decltype(line)>::extents_type::rank() == 1);
  EXPECT_EQ(line.extent(0), 4);
  EXPECT_EQ(line(3), 123);

  auto sliced_line = a(1, slice{1, 3});
  static_assert(std::decay_t<decltype(sliced_line)>::extents_type::rank() == 2);
  EXPECT_EQ(sliced_line.extent(0), 2);
  EXPECT_EQ(sliced_line.extent(1), 4);
  EXPECT_EQ(sliced_line(1, 0), 120);

  auto slice_with_omitted_axes = a(slice{0, 2}, 1);
  static_assert(std::decay_t<decltype(slice_with_omitted_axes)>::extents_type::rank() == 2);
  EXPECT_EQ(slice_with_omitted_axes.extent(0), 2);
  EXPECT_EQ(slice_with_omitted_axes.extent(1), 4);
  EXPECT_EQ(slice_with_omitted_axes(1, 3), 113);

  plane(2, 3) = 900;
  EXPECT_EQ(a(1, 2, 3), 900);
  EXPECT_EQ(a(1)(2, 3), 900);
  EXPECT_EQ(a(1, 2)(3), 900);

  const auto& const_a = a;
  auto const_plane = const_a(1);
  static_assert(std::is_const_v<typename std::decay_t<decltype(const_plane)>::element_type>);
  EXPECT_EQ(const_plane(2, 3), 900);

  auto reversed_plane = a(slice({}, {}, -1))(0);
  EXPECT_EQ(reversed_plane(1, 2), 112);
}

TEST(ElementAccess, PartialIndexingFillsTrailingAxesInRowMajor) { check_partial_indexing<numcxx::layout_right>(); }

TEST(ElementAccess, PartialIndexingFillsTrailingAxesInColumnMajor) { check_partial_indexing<numcxx::layout_left>(); }

TEST(ElementAccess, SliceAndGsliceSubscripts) {
  numcxx::imat a(3, 4);
  fill_2d(a);

  auto call_view = a(slice{1, 3}, slice{1, 4});
  auto gslice_view = a[numcxx::gslice(slice{1, 3}, slice{1, 4})];
  static_assert(std::decay_t<decltype(gslice_view)>::extents_type::rank() == 2);
  EXPECT_EQ(gslice_view.extent(0), call_view.extent(0));
  EXPECT_EQ(gslice_view.extent(1), call_view.extent(1));
  EXPECT_EQ(gslice_view(1, 2), call_view(1, 2));
  gslice_view(1, 2) = 99;
  EXPECT_EQ(a(2, 3), 99);

  auto nested_view = gslice_view[numcxx::gslice(1, slice{1, 3})];
  static_assert(std::decay_t<decltype(nested_view)>::extents_type::rank() == 1);
  EXPECT_EQ(nested_view(0), 22);
  EXPECT_EQ(nested_view(1), 99);

  auto one_slice = a[slice{0, 2}];
  EXPECT_EQ(one_slice.extent(0), 2);
  EXPECT_EQ(one_slice.extent(1), 4);

  auto row = a[numcxx::gslice(1)];
  static_assert(std::decay_t<decltype(row)>::extents_type::rank() == 1);
  EXPECT_EQ(row(3), 13);

  a(1, 2) = 42;
  EXPECT_EQ(a(1, 2), 42);

  const auto& const_a = a;
  auto const_view = const_a[numcxx::gslice(slice{0, 2}, numcxx::full_extent)];
  static_assert(std::is_const_v<typename std::decay_t<decltype(const_view)>::element_type>);
  EXPECT_EQ(const_view(1, 2), 42);
}

TEST(ElementAccess, NdarrayScalarReturnType) {
  numcxx::imat a(3, 4);
  fill_2d(a);

  auto x = a(1, 2);

  static_assert(std::is_same_v<decltype(x), numcxx::index_type>);
  EXPECT_EQ(x, 12);
}

TEST(ElementAccess, ConstNdarrayElementAccess) {
  numcxx::imat tmp(2, 2);
  tmp(0, 0) = 1;
  tmp(0, 1) = 2;
  tmp(1, 0) = 3;
  tmp(1, 1) = 4;

  const auto& a = tmp;

  static_assert(std::is_same_v<decltype(tmp(1, 1)), numcxx::imat::value_type&>);
  static_assert(std::is_same_v<decltype(a(1, 1)), const numcxx::imat::value_type&>);
  const numcxx::imat::value_type& r = a(1, 1);
  EXPECT_EQ(r, 4);
  EXPECT_EQ(&r, &tmp(1, 1));
}

TEST(ElementAccess, CheckedLinearAccessUsesStandardizedOutOfRangeErrors) {
  numcxx::ivec a(3);

  try {
    (void)a.flat(a.size());
    FAIL() << "Expected ndarray::flat to throw";
  } catch (const std::out_of_range& e) {
    EXPECT_STREQ(e.what(), "ndarray::flat: index 3 out of bounds for size 3");
  }

  auto view = a(slice{0, 2});
  try {
    (void)view.flat(view.size());
    FAIL() << "Expected gslice_view::flat to throw";
  } catch (const std::out_of_range& e) {
    EXPECT_STREQ(e.what(), "gslice_view::flat: index 2 out of bounds for size 2");
  }
}

/* ============================================================
 * gslice_view element access
 * ============================================================ */

TEST(ElementAccess, GsliceViewDirectElement) {
  numcxx::imat a(3, 4);
  fill_2d(a);

  // view shape: 2 x 3
  auto v = a(slice{1, 3}, slice{1, 4});

  EXPECT_EQ(v(0, 0), 11);
  EXPECT_EQ(v(1, 2), 23);
  EXPECT_THROW((void)v.flat(v.size()), std::out_of_range);
}

TEST(ElementAccess, ConstGsliceViewElementAccess) {
  numcxx::imat a(2, 2);
  a(0, 0) = 5;
  a(0, 1) = 6;
  a(1, 0) = 7;
  a(1, 1) = 8;

  const auto v = a(slice{0, 2}, slice{0, 2});

  const int& r = v(1, 1);
  EXPECT_EQ(r, 8);
}

/* ============================================================
 * Rank / dimension semantics
 * ============================================================ */

TEST(ElementAccess, RankReduction) {
  numcxx::imat a(3, 4);
  fill_2d(a);

  auto v = a(1, slice{});

  static_assert(std::decay_t<decltype(v)>::extents_type::rank() == 1);
  EXPECT_EQ(v.extent(0), 4);
}

TEST(ElementAccess, PreserveRankWithSlices) {
  numcxx::imat a(3, 4);
  fill_2d(a);

  auto v = a(slice{}, slice{});

  static_assert(std::decay_t<decltype(v)>::extents_type::rank() == 2);
  EXPECT_EQ(v.extent(0), 3);
  EXPECT_EQ(v.extent(1), 4);
}

TEST(ElementAccess, SingletonSliceKeepsDimension) {
  numcxx::imat a(3, 4);
  fill_2d(a);

  auto v = a(slice{1, 2}, slice{2, 3});

  EXPECT_EQ(v.extent(0), 1);
  EXPECT_EQ(v.extent(1), 1);
  EXPECT_EQ(v(0, 0), 12);
}

/* ============================================================
 * Chained slicing (critical regression coverage)
 * ============================================================ */

TEST(ElementAccess, ChainedSlicingToElement) {
  numcxx::imat a(3, 4);
  fill_2d(a);

  // ndarray -> gslice_view -> element
  EXPECT_EQ(a(slice{1, 3}, slice{0, 4})(1, 2), 22);

  // ndarray -> gslice_view -> rank-1 view -> scalar via [0]
  EXPECT_EQ(a(slice{1, 3}, slice{0, 4})(slice{0, 1}, 3)[0], 13);
}

/* ============================================================
 * Linear access for rank-1 views
 * ============================================================ */

TEST(ElementAccess, Rank1LinearAccess) {
  numcxx::imat a(3, 4);
  fill_2d(a);

  auto v = a(1, slice{});

  EXPECT_EQ(v[0], 10);
  EXPECT_EQ(v[2], 12);
  v.flat(1) = 42;
  EXPECT_EQ(a(1, 1), 42);
  EXPECT_THROW((void)v.flat(v.size()), std::out_of_range);
}

/* ============================================================
 * Negative indexing
 * ============================================================ */

TEST(ElementAccess, NegativeIndex) {
  numcxx::imat a(3, 4);
  fill_2d(a);

  EXPECT_EQ(a(-1, -1), 23);
  EXPECT_EQ(a(-2, -3), 11);
}

/* ============================================================
 * Step slicing
 * ============================================================ */

TEST(ElementAccess, StepSlice) {
  numcxx::imat a(3, 4);
  fill_2d(a);

  auto v = a(1, slice{0, 4, 2});

  EXPECT_EQ(v.extent(0), 2);
  EXPECT_EQ(v(0), 10);
  EXPECT_EQ(v(1), 12);
}

TEST(ElementAccess, MdspanInteropIsOnlyExposedByOwningNdarray) {
  numcxx::dmat a = {{1, 2}, {3, 4}};
  auto gview = a(slice{0, 2}, numcxx::full_extent);
  auto iview = a[numcxx::indirect(numcxx::full_extent, numcxx::uvec{0, 1})];

  numcxx::dvec values = {1, 2, 3};
  auto mask = values[values > 1];

  static_assert(HasToMdspan<numcxx::dmat>);
  static_assert(!HasToMdspan<decltype(gview)>);
  static_assert(!HasToMdspan<decltype(iview)>);
  static_assert(!HasToMdspan<decltype(mask)>);

  auto span = a.to_mdspan();
  EXPECT_EQ(span(1, 0), a(1, 0));
  span(1, 0) = 9;
  EXPECT_EQ(a(1, 0), 9);

  numcxx::dmat gcopy = gview;
  numcxx::dmat icopy = iview;
  numcxx::dvec mcopy = mask;
  EXPECT_EQ(gcopy(1, 1), 4);
  EXPECT_EQ(icopy(1, 1), 4);
  EXPECT_EQ(mcopy(0), 2);
  EXPECT_EQ(mcopy(1), 3);
}

TEST(ElementAccess, ConstGsliceViewHandleUsesShallowConst) {
  numcxx::dmat a = {{1, 2}, {3, 4}};
  auto view = a(numcxx::full_extent, numcxx::full_extent);
  const auto& cv = view;

  static_assert(std::is_same_v<decltype(cv(0, 0)), double&>);
  static_assert(std::is_same_v<decltype(cv.flat(0)), double&>);
  static_assert(std::is_same_v<decltype(cv.flat_unchecked(0)), double&>);
  static_assert(std::is_same_v<decltype(*cv.data_handle()), double&>);

  cv(0, 0) = 10.0;
  EXPECT_EQ(a(0, 0), 10.0);
  cv.flat_unchecked(1) = 20.0;
  EXPECT_EQ(cv.flat(1), 20.0);

  auto sub = cv(numcxx::slice{0, 1}, numcxx::full_extent);
  static_assert(!std::is_const_v<typename decltype(sub)::element_type>);
  sub(0, 1) = 30.0;
  EXPECT_EQ(a(0, 1), 30.0);

  auto masked = cv[cv > 25.0];
  static_assert(!std::is_const_v<typename decltype(masked)::element_type>);
  masked(0) = 31.0;
  EXPECT_EQ(a(0, 1), 31.0);
}

TEST(ElementAccess, ConstIndirectViewHandleUsesShallowConst) {
  numcxx::dmat a = {{1, 2, 3}, {4, 5, 6}};
  auto view = a(numcxx::full_extent, numcxx::uvec{0, 2});
  const auto& cv = view;

  static_assert(std::is_same_v<decltype(cv(0, 0)), double&>);
  static_assert(std::is_same_v<decltype(cv.flat(0)), double&>);
  static_assert(std::is_same_v<decltype(cv.flat_unchecked(0)), double&>);

  cv(0, 0) = 10.0;
  EXPECT_EQ(a(0, 0), 10.0);
  cv.flat_unchecked(1) = 20.0;
  EXPECT_EQ(cv.flat(1), 20.0);

  auto sub = cv(numcxx::slice{0, 1}, numcxx::full_extent);
  static_assert(!std::is_const_v<typename decltype(sub)::element_type>);
  sub(0, 0) = 99.0;
  EXPECT_EQ(a(0, 0), 99.0);
}

TEST(ElementAccess, ConstMaskViewHandleUsesShallowConst) {
  numcxx::dvec x = {1, 2, 3, 4};
  auto masked = x[x > 2.0];
  const auto& cm = masked;

  static_assert(std::is_same_v<decltype(cm(0)), double&>);
  static_assert(std::is_same_v<decltype(cm.flat(0)), double&>);
  static_assert(std::is_same_v<decltype(cm.flat_unchecked(0)), double&>);

  cm(0) = 30.0;
  EXPECT_EQ(x(2), 30.0);
  cm.flat_unchecked(1) = 40.0;
  EXPECT_EQ(x(3), 40.0);
}

TEST(ElementAccess, ConstElementViewsRemainReadOnly) {
  const numcxx::dmat a = {{1, 2}, {3, 4}};
  auto g = a(numcxx::full_extent, numcxx::full_extent);
  auto i = a(numcxx::full_extent, numcxx::uvec{0, 1});
  static_assert(std::is_const_v<typename decltype(g)::element_type>);
  static_assert(std::is_const_v<typename decltype(i)::element_type>);
  static_assert(std::is_same_v<decltype(g(0, 0)), const double&>);
  static_assert(std::is_same_v<decltype(i(0, 0)), const double&>);
  EXPECT_EQ(g(1, 1), 4.0);
  EXPECT_EQ(i(1, 1), 4.0);

  const numcxx::dvec b = {1, 2, 3};
  auto m = b[b > 1.0];
  static_assert(std::is_const_v<typename decltype(m)::element_type>);
  static_assert(std::is_same_v<decltype(m(0)), const double&>);
  EXPECT_EQ(m(0), 2.0);
}
