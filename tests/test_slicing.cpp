//===----------------------------------------------------------------------===//
// test_slicing.cpp
//===----------------------------------------------------------------------===//

#include "numcxx.h"

#include <gtest/gtest.h>

using namespace numcxx;

// ----------------------------------------------------------------------------
// Compile-time checks
// ----------------------------------------------------------------------------

static_assert(slice_specifier<int>);
static_assert(slice_specifier<long>);
static_assert(scalar_index<char>);
static_assert(scalar_index<const int&>);
static_assert(slice_specifier<slice>);
static_assert(slice_specifier<detail::full_extent_t>);
static_assert(slice_specifier<std::pair<int, int>>);
static_assert(slice_specifier<std::pair<unsigned, unsigned>>);
static_assert(slice_specifier<std::pair<long, unsigned>>);

static_assert(!slice_specifier<double>);
static_assert(!slice_specifier<std::pair<double, double>>);
static_assert(!scalar_index<bool>);
static_assert(!scalar_index<const bool&>);
static_assert(!slice_specifier<bool>);
static_assert(!slice_specifier<std::pair<bool, int>>);
static_assert(!slice_specifier<std::integral_constant<bool, true>>);
static_assert(!elem_access_arguments<1, bool>);
static_assert(!gslice_view_arguments<1, bool>);

// Views expose logical indexing and shape, not the enhanced mdspan that backs them.
template <class View>
concept ExposesMdspanFacade = requires {
  typename View::mdspan_type;
  typename View::const_mdspan_type;
  typename View::layout_type;
  typename View::data_handle_type;
};

template <class View>
concept ExposesRawTraversal = requires(View& view) {
  view.data_handle();
  view.stride(0);
  view.accessor();
  view.reverse_dims();
  view.has_reversed_dim();
};

// ----------------------------------------------------------------------------
// Test fixture
// ----------------------------------------------------------------------------

class SlicingTest : public ::testing::Test {
protected:
  dmat a{{0, 1, 2, 3, 4}, {5, 6, 7, 8, 9}, {10, 11, 12, 13, 14}, {15, 16, 17, 18, 19}};
};

TEST(ViewConstructionTest, ViewsHideTheirMdspanRepresentation) {
  numcxx::dmat a = {{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}};
  auto sliced = a(numcxx::full_extent, numcxx::full_extent);
  auto indirect = a(numcxx::full_extent, numcxx::uvec{0, 2});
  auto masked = a[a > 0.0];

  static_assert(!ExposesMdspanFacade<decltype(sliced)>);
  static_assert(!ExposesMdspanFacade<decltype(indirect)>);
  static_assert(!ExposesMdspanFacade<decltype(masked)>);
  static_assert(!ExposesRawTraversal<decltype(sliced)>);
  static_assert(!ExposesRawTraversal<decltype(indirect)>);
  static_assert(!ExposesRawTraversal<decltype(masked)>);
  EXPECT_EQ(sliced(1, 2), 6.0);
  EXPECT_EQ(indirect(0, 1), 3.0);
  EXPECT_EQ(masked(0), 1.0);
}

// ----------------------------------------------------------------------------
// Scalar indexing
// ----------------------------------------------------------------------------

TEST_F(SlicingTest, ScalarIndexReturnsElement) {
  EXPECT_EQ(a(1, 2), 7);
  EXPECT_EQ(a(3, 4), 19);
}

TEST_F(SlicingTest, NegativeScalarIndex) {
  EXPECT_EQ(a(-1, -1), 19);
  EXPECT_EQ(a(-1, 0), 15);
  EXPECT_EQ(a(0, -1), 4);
}

// ----------------------------------------------------------------------------
// full_extent
// ----------------------------------------------------------------------------

TEST_F(SlicingTest, FullExtentPreservesShape) {
  auto v = a(full_extent, full_extent);

  EXPECT_EQ(v.extent(0), 4);
  EXPECT_EQ(v.extent(1), 5);

  EXPECT_EQ(v.flat(0), 0);
  EXPECT_EQ(v.flat(19), 19);
}

TEST_F(SlicingTest, FullExtentWithScalarIndexReducesRank) {
  auto v = a(full_extent, 1);

  static_assert(std::decay_t<decltype(v)>::rank() == 1);

  EXPECT_EQ(v.extent(0), 4);

  EXPECT_EQ(v[0], 1);
  EXPECT_EQ(v[1], 6);
  EXPECT_EQ(v[2], 11);
  EXPECT_EQ(v[3], 16);
}

// ----------------------------------------------------------------------------
// Pair ranges
// ----------------------------------------------------------------------------

TEST_F(SlicingTest, PairRange) {
  auto v = a(std::pair{1, 3}, full_extent);

  EXPECT_EQ(v.extent(0), 2);
  EXPECT_EQ(v.extent(1), 5);

  EXPECT_EQ(v(0, 0), 5);
  EXPECT_EQ(v(1, 4), 14);
}

TEST_F(SlicingTest, PairRangeSecondDimension) {
  auto v = a(full_extent, std::pair{1, 4});

  EXPECT_EQ(v.extent(0), 4);
  EXPECT_EQ(v.extent(1), 3);

  EXPECT_EQ(v(0, 0), 1);
  EXPECT_EQ(v(3, 2), 18);
}

TEST_F(SlicingTest, PairRangeWithScalarIndex) {
  auto v = a(std::pair{1, 4}, 2);

  static_assert(std::decay_t<decltype(v)>::rank() == 1);

  EXPECT_EQ(v.extent(0), 3);

  EXPECT_EQ(v[0], 7);
  EXPECT_EQ(v[1], 12);
  EXPECT_EQ(v[2], 17);
}

TEST_F(SlicingTest, PairDifferentIntegralTypes) {
  auto v = a(std::pair<long, unsigned>{1, 3}, full_extent);

  EXPECT_EQ(v.extent(0), 2);
  EXPECT_EQ(v.extent(1), 5);
}

// ----------------------------------------------------------------------------
// Forward slices
// ----------------------------------------------------------------------------

TEST_F(SlicingTest, SliceForward) {
  auto v = a(slice(1, 3), full_extent);

  EXPECT_EQ(v.extent(0), 2);
  EXPECT_EQ(v.extent(1), 5);

  EXPECT_EQ(v(0, 0), 5);
  EXPECT_EQ(v(1, 4), 14);
}

TEST_F(SlicingTest, SliceStride) {
  auto v = a(full_extent, slice({}, {}, 2));

  EXPECT_EQ(v.extent(0), 4);
  EXPECT_EQ(v.extent(1), 3);

  EXPECT_EQ(v(0, 0), 0);
  EXPECT_EQ(v(0, 1), 2);
  EXPECT_EQ(v(0, 2), 4);
}

// ----------------------------------------------------------------------------
// Reverse slices
// ----------------------------------------------------------------------------

TEST_F(SlicingTest, ReverseColumns) {
  auto v = a(full_extent, slice({}, {}, -1));

  EXPECT_EQ(v(0, 0), 4);
  EXPECT_EQ(v(0, 1), 3);
  EXPECT_EQ(v(0, 2), 2);
  EXPECT_EQ(v(0, 3), 1);
  EXPECT_EQ(v(0, 4), 0);
}

TEST_F(SlicingTest, ReverseRows) {
  auto v = a(slice({}, {}, -1), full_extent);

  EXPECT_EQ(v(0, 0), 15);
  EXPECT_EQ(v(1, 0), 10);
  EXPECT_EQ(v(2, 0), 5);
  EXPECT_EQ(v(3, 0), 0);
}

TEST_F(SlicingTest, ReverseStrideTwo) {
  auto v = a(full_extent, slice({}, {}, -2));

  EXPECT_EQ(v(0, 0), 4);
  EXPECT_EQ(v(0, 1), 2);
  EXPECT_EQ(v(0, 2), 0);
}

TEST(NegativeSliceSemanticsTest, NumPyStartStopStepExamples) {
  dvec a = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};

  auto forward = a(slice(2, 8, 2));
  ASSERT_EQ(forward.size(), 3);
  EXPECT_EQ(forward(0), 2);
  EXPECT_EQ(forward(1), 4);
  EXPECT_EQ(forward(2), 6);

  auto reverse = a(slice(8, 2, -2));
  ASSERT_EQ(reverse.size(), 3);
  EXPECT_EQ(reverse(0), 8);
  EXPECT_EQ(reverse(1), 6);
  EXPECT_EQ(reverse(2), 4);

  EXPECT_TRUE(a(slice(2, 8, -2)).empty());
  EXPECT_TRUE(a(slice(8, 2, 1)).empty());
  EXPECT_TRUE(a(slice(5, 5, 1)).empty());
  EXPECT_TRUE(a(slice(5, 5, -1)).empty());

  auto long_reverse = a(slice(9, 0, -1));
  ASSERT_EQ(long_reverse.size(), 9);
  for (size_type i = 0; i < long_reverse.size(); ++i)
    EXPECT_EQ(long_reverse(i), 9 - static_cast<int>(i));
}

TEST(NegativeSliceSemanticsTest, NegativeIndicesAndOmittedBounds) {
  dvec a = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};

  auto negative_start = a(slice(-2, 2, -2));
  ASSERT_EQ(negative_start.size(), 3);
  EXPECT_EQ(negative_start(0), 8);
  EXPECT_EQ(negative_start(1), 6);
  EXPECT_EQ(negative_start(2), 4);

  auto negative_bounds = a(slice(-1, -8, -2));
  ASSERT_EQ(negative_bounds.size(), 4);
  EXPECT_EQ(negative_bounds(0), 9);
  EXPECT_EQ(negative_bounds(1), 7);
  EXPECT_EQ(negative_bounds(2), 5);
  EXPECT_EQ(negative_bounds(3), 3);

  auto full_reverse = a(slice({}, {}, -1));
  ASSERT_EQ(full_reverse.size(), 10);
  EXPECT_EQ(full_reverse(0), 9);
  EXPECT_EQ(full_reverse(9), 0);

  auto full_reverse_stride = a(slice({}, {}, -2));
  ASSERT_EQ(full_reverse_stride.size(), 5);
  EXPECT_EQ(full_reverse_stride(0), 9);
  EXPECT_EQ(full_reverse_stride(4), 1);

  EXPECT_TRUE(a(slice({}, -1, -1)).empty());
  EXPECT_TRUE(a(slice(0, 9, -1)).empty());
}

TEST(NegativeSliceSemanticsTest, SliceCompositionAndMultidimensionalSelection) {
  dvec a = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
  auto reversed = a(slice({}, {}, -1));
  auto reversed_twice = reversed(slice({}, {}, -1));
  ASSERT_EQ(reversed_twice.size(), 10);
  for (size_type i = 0; i < reversed_twice.size(); ++i)
    EXPECT_EQ(reversed_twice(i), i);
  EXPECT_TRUE(reversed(slice(2, 8, -2)).empty());

  dmat m = {{0, 1, 2, 3, 4},
            {5, 6, 7, 8, 9},
            {10, 11, 12, 13, 14},
            {15, 16, 17, 18, 19}};
  auto sub = m(slice(3, 0, -2), slice(4, 0, -2));
  ASSERT_EQ(sub.extent(0), 2);
  ASSERT_EQ(sub.extent(1), 2);
  EXPECT_EQ(sub(0, 0), 19);
  EXPECT_EQ(sub(0, 1), 17);
  EXPECT_EQ(sub(1, 0), 9);
  EXPECT_EQ(sub(1, 1), 7);
}

// ----------------------------------------------------------------------------
// Mixed slicing
// ----------------------------------------------------------------------------

TEST_F(SlicingTest, PairAndSlice) {
  auto v = a(std::pair{1, 4}, slice(1, 5, 2));

  EXPECT_EQ(v.extent(0), 3);
  EXPECT_EQ(v.extent(1), 2);

  EXPECT_EQ(v(0, 0), 6);
  EXPECT_EQ(v(0, 1), 8);

  EXPECT_EQ(v(2, 0), 16);
  EXPECT_EQ(v(2, 1), 18);
}

TEST_F(SlicingTest, ScalarPairSlice) {
  auto v = a(2, std::pair{1, 4});

  static_assert(std::decay_t<decltype(v)>::rank() == 1);

  EXPECT_EQ(v.extent(0), 3);

  EXPECT_EQ(v[0], 11);
  EXPECT_EQ(v[1], 12);
  EXPECT_EQ(v[2], 13);
}

// ----------------------------------------------------------------------------
// Empty slices
// ----------------------------------------------------------------------------

TEST_F(SlicingTest, EmptyForwardSlice) {
  auto v = a(slice(2, 2), full_extent);

  EXPECT_TRUE(v.empty());
  EXPECT_EQ(v.size(), 0);
}

TEST_F(SlicingTest, EmptyReverseSlice) {
  auto v = a(slice(1, 3, -1), full_extent);

  EXPECT_TRUE(v.empty());
}

// ----------------------------------------------------------------------------
// Rank reduction
// ----------------------------------------------------------------------------

TEST_F(SlicingTest, RankReductionOneDimension) {
  auto v = a(0, full_extent);

  static_assert(std::decay_t<decltype(v)>::rank() == 1);
}

TEST_F(SlicingTest, RankReductionAllDimensions) {
  auto x = a(1, 2);

  EXPECT_EQ(x, 7);
}

TEST_F(SlicingTest, ReverseColumnsLinearAccess) {
  auto v = a(full_extent, slice({}, {}, -1));

  EXPECT_EQ(v.flat(0), 4);
  for (numcxx::size_type i = 0; i < v.size(); ++i) {
    const auto coordinates = numcxx::unravel_index<numcxx::default_layout>(i, v.extents());
    EXPECT_EQ(v.flat(i), v(coordinates[0], coordinates[1]));
  }

  v.flat(0) = 40;
  EXPECT_EQ(a(0, 4), 40);

  const auto& const_view = v;
  EXPECT_EQ(const_view.flat(0), 40);
}

TEST_F(SlicingTest, ReverseViewMaskUsesLogicalOffsets) {
  auto v = a(full_extent, slice({}, {}, -1));
  auto selected = v[v > 10];

  ASSERT_EQ(selected.size(), 9);
  numcxx::size_type selected_index = 0;
  for (numcxx::size_type i = 0; i < v.size(); ++i) {
    const auto coordinates = numcxx::unravel_index<numcxx::default_layout>(i, v.extents());
    const int value = v(coordinates[0], coordinates[1]);
    if (value > 10)
      EXPECT_EQ(selected(selected_index++), value);
  }
  EXPECT_EQ(selected_index, selected.size());

  const auto& const_view = v;
  auto const_selected = const_view[v > 10];
  for (numcxx::size_type i = 0; i < selected.size(); ++i)
    EXPECT_EQ(const_selected(i), selected(i));

  selected = -1;
  EXPECT_EQ(a(2, 4), -1);
  EXPECT_EQ(a(2, 1), -1);
  EXPECT_EQ(a(2, 0), 10);
  EXPECT_EQ(a(3, 0), -1);
}

TEST_F(SlicingTest, ReverseViewOffsetsMapThroughView) {
  // v is the array with columns reversed. a(0, 4) is 4, so v(0, 0) is 4.
  auto v = a(full_extent, slice({}, {}, -1));

  // 1. Select row 0 and row 1 along Axis 0 using initializer_list.
  auto selected = v[indirect(uvec{0, 1})];

  // Verify shape: (2, 5)
  ASSERT_EQ(selected.extent(0), 2);
  ASSERT_EQ(selected.extent(1), 5);

  // Verify content: v's row 0 is a's row 0 reversed.
  EXPECT_EQ(selected(0, 0), 4);
  EXPECT_EQ(selected(0, 1), 3);
  EXPECT_EQ(selected(0, 4), 0);

  // Verify content: v's row 1 is a's row 1 reversed.
  EXPECT_EQ(selected(1, 0), 9);
  EXPECT_EQ(selected(1, 4), 5);

  // 2. Verify write-through: modifying selected(0, 0) affects a(0, 4).
  selected(0, 0) = 104;
  EXPECT_EQ(a(0, 4), 104);
}

TEST_F(SlicingTest, PartialScalarIndexingIsBoundsChecked) {
  // Valid boundary indices still work.
  EXPECT_EQ(a(-4, 0), 0);
  EXPECT_EQ(a(3, 0), 15);

  // A partial scalar index is a slicing operation, so it must check the axis.
  EXPECT_THROW((void)a(4), std::out_of_range);
  EXPECT_THROW((void)a(-5), std::out_of_range);
  EXPECT_THROW((void)a(4, full_extent), std::out_of_range);
  EXPECT_THROW((void)a(-5, full_extent), std::out_of_range);

  auto view = a(slice{0, 2}, full_extent);
  EXPECT_EQ(view(1, 0), 5);
  EXPECT_THROW((void)view(2), std::out_of_range);
  EXPECT_THROW((void)view(-3), std::out_of_range);
  EXPECT_THROW((void)view(2, full_extent), std::out_of_range);

  dmat empty(2, 0);
  EXPECT_EQ(empty(1).extent(0), 0);
  EXPECT_THROW((void)empty(full_extent, 0), std::out_of_range);
}

TEST_F(SlicingTest, ReverseSliceStartBelowBeginningIsEmpty) {
  auto v = a(slice(-100, {}, -1), full_extent);
  EXPECT_TRUE(v.empty());
  EXPECT_EQ(v.extent(0), 0);

  auto strided = a(slice(-100, {}, -2), full_extent);
  EXPECT_TRUE(strided.empty());

  auto below = a(slice(-5, {}, -1), full_extent);
  EXPECT_TRUE(below.empty());

  auto first_only = a(slice(-4, {}, -1), full_extent);
  ASSERT_EQ(first_only.extent(0), 1);
  EXPECT_EQ(first_only(0, 0), a(0, 0));
}
