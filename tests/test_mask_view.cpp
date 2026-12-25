#include "numcxx.h"
#include <gtest/gtest.h>

#include <array>
#include <type_traits>
#include <vector>

// ==================== mask_view Construction Tests ====================

TEST(MaskViewConstructionTest, FromNdarrayWithBoolExpr) {
  numcxx::dvec arr(10);
  for (numcxx::size_type i = 0; i < arr.size(); ++i) {
    arr[i] = static_cast<double>(i);
  }
  auto mask = arr > 5.0;
  auto masked = arr[mask];

  EXPECT_EQ(masked.size(), 4); // elements >5: 6,7,8,9
  EXPECT_EQ(masked.extent(0), 4);
  EXPECT_FALSE(masked.empty());

  EXPECT_DOUBLE_EQ(masked[0], 6.0);
  EXPECT_DOUBLE_EQ(masked[1], 7.0);
  EXPECT_DOUBLE_EQ(masked[2], 8.0);
  EXPECT_DOUBLE_EQ(masked[3], 9.0);
  EXPECT_THROW((void)masked.flat(masked.size()), std::out_of_range);
}

TEST(MaskViewConstructionTest, FromNdarrayWithComplexBoolExpr) {
  numcxx::ivec arr(10);
  for (numcxx::size_type i = 0; i < arr.size(); ++i)
    arr[i] = static_cast<int>(2 * i);

  // Complex boolean expression
  auto mask = (arr > 5) && (arr < 14);
  auto masked = arr[mask];

  EXPECT_EQ(masked.size(), 4); // elements: 6,8,10,12
  EXPECT_EQ(masked[0], 6);
  EXPECT_EQ(masked[1], 8);
  EXPECT_EQ(masked[2], 10);
  EXPECT_EQ(masked[3], 12);
}

TEST(MaskViewExpressionTest, MaskViewSupportsUncheckedFlatEvaluation) {
  numcxx::ivec arr(6);
  for (numcxx::size_type i = 0; i < arr.size(); ++i)
    arr[i] = static_cast<int>(i);

  auto masked = arr[arr > 2];
  EXPECT_EQ(masked.flat_unchecked(1), 4);
  masked = masked + 10;
  EXPECT_EQ(arr[3], 13);
  EXPECT_EQ(arr[5], 15);
  masked += 10;
  EXPECT_EQ(arr[3], 23);
  EXPECT_EQ(arr[5], 25);}

TEST(MaskViewConstructionTest, FromNdarrayRank2UsesLogicalFlatOrder) {
  using size_type = numcxx::size_type;
  numcxx::dmat a = {{1, 2, 3}, {4, 5, 6}};

  std::vector<double> expected;
  std::array<size_type, 2> first{};
  bool found_first = false;
  for (size_type i = 0; i < a.size(); ++i) {
    const auto coordinates = numcxx::unravel_index<numcxx::default_layout>(i, a.extents());
    const double value = 3.0 * static_cast<double>(coordinates[0]) + static_cast<double>(coordinates[1]) + 1.0;
    if (value > 2.0) {
      expected.push_back(value);
      if (!found_first) {
        first = coordinates;
        found_first = true;
      }
    }
  }

  auto selected = a[a > 2.0];
  ASSERT_EQ(selected.size(), expected.size());
  for (size_type i = 0; i < selected.size(); ++i)
    EXPECT_EQ(selected(i), expected[i]);

  selected(0) = 30.0;
  EXPECT_EQ(a(first[0], first[1]), 30.0);
  expected[0] = 30.0;

  const auto& const_a = a;
  auto const_selected = const_a[const_a > 2.0];
  static_assert(std::is_const_v<typename decltype(const_selected)::element_type>);
  ASSERT_EQ(const_selected.size(), expected.size());
  for (size_type i = 0; i < const_selected.size(); ++i)
    EXPECT_EQ(const_selected(i), expected[i]);

  auto none = a[a < 0.0];
  EXPECT_TRUE(none.empty());
  auto all = a[a > 0.0];
  EXPECT_EQ(all.size(), a.size());
  EXPECT_EQ(all(5), 6.0);
}

TEST(MaskViewConstructionTest, FromNdarrayRank2UsesLogicalOrderForLayoutLeft) {
  using size_type = numcxx::size_type;
  numcxx::ndarray<int, numcxx::dextents<2>, numcxx::layout_left> a(2, 3);
  for (size_type i = 0; i < 2; ++i)
    for (size_type j = 0; j < 3; ++j)
      a(i, j) = static_cast<int>(3 * i + j + 1);

  std::vector<int> expected;
  std::array<size_type, 2> first{};
  for (size_type i = 0; i < a.size(); ++i) {
    const auto coordinates = numcxx::unravel_index<numcxx::default_layout>(i, a.extents());
    const int value = 3 * static_cast<int>(coordinates[0]) + static_cast<int>(coordinates[1]) + 1;
    if (value > 2) {
      if (expected.empty())
        first = coordinates;
      expected.push_back(value);
    }
  }

  auto selected = a[a > 2];
  ASSERT_EQ(selected.size(), expected.size());
  for (size_type i = 0; i < selected.size(); ++i)
    EXPECT_EQ(selected(i), expected[i]);

  selected(0) = 30;
  EXPECT_EQ(a(first[0], first[1]), 30);
}

TEST(MaskViewConstructionTest, FromNdarrayBooleanArrayAndRank3) {
  numcxx::dmat a = {{1, 2, 3}, {4, 5, 6}};
  numcxx::bmat mask(2, 3);
  for (numcxx::size_type i = 0; i < a.extent(0); ++i)
    for (numcxx::size_type j = 0; j < a.extent(1); ++j)
      mask(i, j) = 0;
  mask(0, 0) = 1;
  mask(0, 2) = 1;
  mask(1, 2) = 1;

  auto selected = a[mask];
  ASSERT_EQ(selected.size(), 3);
  EXPECT_EQ(selected(0), 1.0);
  EXPECT_EQ(selected(1), 3.0);
  EXPECT_EQ(selected(2), 6.0);

  numcxx::dcube cube(2, 2, 2);
  for (numcxx::size_type i = 0; i < cube.size(); ++i)
    cube.flat(i) = static_cast<double>(i);
  auto tail = cube[cube >= 5.0];
  ASSERT_EQ(tail.size(), 3);
  EXPECT_EQ(tail(0), 5.0);
  EXPECT_EQ(tail(1), 6.0);
  EXPECT_EQ(tail(2), 7.0);
}

namespace {
template <class View>
std::vector<typename View::value_type> logical_mask_values(const View& view,
                                                           typename View::value_type threshold) {
  std::vector<typename View::value_type> result;
  for (numcxx::size_type i = 0; i < view.size(); ++i) {
    const auto coords = numcxx::unravel_index<numcxx::default_layout>(i, view.extents());
    const auto value = view(coords[0], coords[1]);
    if (value > threshold)
      result.push_back(value);
  }
  return result;
}
} // namespace

TEST(MaskViewConstructionTest, ReversedAndStridedViewMasksUseLogicalFlatOrder) {
  numcxx::dmat a = {{0, 1, 2, 3, 4}, {10, 11, 12, 13, 14}, {20, 21, 22, 23, 24}};
  auto reversed = a(numcxx::slice{{}, {}, -1}, numcxx::full_extent);
  auto reversed_mask = reversed > 10.0;
  auto reversed_selected = reversed[reversed_mask];
  const auto expected_reversed = logical_mask_values(reversed, 10.0);
  ASSERT_EQ(reversed_selected.size(), expected_reversed.size());
  for (numcxx::size_type i = 0; i < reversed_selected.size(); ++i)
    EXPECT_EQ(reversed_selected(i), expected_reversed[i]);

  numcxx::dmat b = {{0, 1, 2, 3, 4}, {10, 11, 12, 13, 14}, {20, 21, 22, 23, 24}};
  auto strided = b(numcxx::full_extent, numcxx::slice{0, 5, 2});
  auto strided_mask = strided > 5.0;
  auto strided_selected = strided[strided_mask];
  const auto expected_strided = logical_mask_values(strided, 5.0);
  ASSERT_EQ(strided_selected.size(), expected_strided.size());
  for (numcxx::size_type i = 0; i < strided_selected.size(); ++i)
    EXPECT_EQ(strided_selected(i), expected_strided[i]);
}

TEST(MaskViewConstructionTest, ExplicitLayoutLeftReversedStridedMaskUsesLogicalFlatOrder) {
  using left_matrix = numcxx::ndarray<double, numcxx::dextents<2>, numcxx::layout_left>;
  left_matrix a(3, 4);
  for (numcxx::size_type i = 0; i < 3; ++i)
    for (numcxx::size_type j = 0; j < 4; ++j)
      a(i, j) = static_cast<double>(10 * i + j);

  auto view = a(numcxx::slice{{}, {}, -1}, numcxx::slice{0, 4, 2});
  auto mask = view > 10.0;
  auto selected = view[mask];
  const auto expected = logical_mask_values(view, 10.0);
  ASSERT_EQ(selected.size(), expected.size());
  for (numcxx::size_type i = 0; i < selected.size(); ++i)
    EXPECT_EQ(selected(i), expected[i]);
}

TEST(MaskViewConstructionTest, IndirectViewSupportsMaskInLogicalOrderAndWritesThrough) {
  numcxx::dmat a = {{0, 1, 2, 3}, {10, 11, 12, 13}};
  auto view = a(numcxx::full_extent, numcxx::uvec{3, 1}); // logical [[3,1],[13,11]]

  auto selected = view[view > 2.0];
  static_assert(std::is_same_v<decltype(selected), numcxx::mask_view<double>>);
  ASSERT_EQ(selected.size(), 3);
  EXPECT_EQ(selected(0), 3.0);
  EXPECT_EQ(selected(1), 13.0);
  EXPECT_EQ(selected(2), 11.0);

  selected(1) = 130.0;
  EXPECT_EQ(a(1, 3), 130.0);
}

TEST(MaskViewConstructionTest, IndirectViewMaskMismatchThrows) {
  numcxx::dmat a = {{1, 2}, {3, 4}};
  auto view = a(numcxx::full_extent, numcxx::uvec{1, 0});
  numcxx::bvec wrong_size(5);
  EXPECT_THROW((void)view[wrong_size], std::invalid_argument);
}

TEST(MaskViewConstructionTest, MaskViewEvalReturnsOwningCopy) {
  numcxx::dvec a = {1, 2, 3, 4};
  auto selected = a[a > 2.0];
  auto owning = selected.eval();
  static_assert(std::is_same_v<decltype(owning), numcxx::dvec>);
  ASSERT_EQ(owning.size(), 2);
  EXPECT_EQ(owning(0), 3.0);
  EXPECT_EQ(owning(1), 4.0);

  owning(0) = 30.0;
  EXPECT_EQ(a(2), 3.0);
  EXPECT_EQ(selected(0), 3.0);
}

TEST(MaskViewConstructionTest, ReversedIndirectViewMaskUsesLogicalOffsets) {
  numcxx::dmat a = {{0, 1, 2, 3}, {10, 11, 12, 13}, {20, 21, 22, 23}};
  auto reversed = a(numcxx::full_extent, numcxx::slice{{}, {}, -1});
  auto view = reversed(numcxx::full_extent, numcxx::uvec{0, 3}); // logical columns 3, 0

  auto selected = view[view > 10.0];
  ASSERT_EQ(selected.size(), 3);
  EXPECT_EQ(selected(0), 13.0);
  EXPECT_EQ(selected(1), 23.0);
  EXPECT_EQ(selected(2), 20.0);

  selected(2) = 200.0;
  EXPECT_EQ(a(2, 0), 200.0);
}

TEST(MaskViewConstructionTest, CheckedIndexAcceptsScalarIndicesOnly) {
  numcxx::dvec a = {1, 2, 3, 4};
  auto masked = a[a > 2.0]; // [3, 4]

  static_assert(std::is_invocable_v<decltype(masked)&, int>);
  static_assert(std::is_invocable_v<const decltype(masked)&, unsigned>);
  static_assert(!std::is_invocable_v<decltype(masked)&, bool>);
  static_assert(!std::is_invocable_v<const decltype(masked)&, bool>);
  static_assert(!std::is_invocable_v<decltype(masked)&, double>);
  static_assert(!std::is_invocable_v<const decltype(masked)&, double>);

  EXPECT_EQ(masked(1), 4.0);
  EXPECT_EQ(masked(1u), 4.0);
  EXPECT_EQ(masked(-1), 4.0);
  EXPECT_EQ(masked(-2), 3.0);
  EXPECT_EQ(masked.flat(-1), 4.0);
  EXPECT_EQ(masked.flat(-2), 3.0);
  EXPECT_THROW((void)masked(-3), std::out_of_range);
  EXPECT_THROW((void)masked.flat(-3), std::out_of_range);
}

TEST(MaskViewConstructionTest, MaskViewCanBeMaskedAgainInLogicalOrder) {
  numcxx::dvec a = {0, 10, 20, 30, 40};
  auto selected = a[a >= 10]; // [10, 20, 30, 40]
  const auto& cselected = selected;
  auto filtered = cselected[cselected < 40]; // [10, 20, 30]
  static_assert(std::is_same_v<decltype(filtered), numcxx::mask_view<double>>);
  static_assert(!std::is_const_v<typename decltype(filtered)::element_type>);
  ASSERT_EQ(filtered.size(), 3);
  EXPECT_EQ(filtered(0), 10);
  EXPECT_EQ(filtered(1), 20);
  EXPECT_EQ(filtered(2), 30);

  filtered(1) = 200;
  EXPECT_EQ(a(2), 200);
  EXPECT_EQ(selected(1), 200);
}

TEST(MaskViewConstructionTest, ReversedMaskRemainsMappedToOriginalOffsets) {
  numcxx::dvec a = {0, 1, 2, 3, 4};
  auto reversed = a(numcxx::slice{{}, {}, -1}); // [4, 3, 2, 1, 0]
  auto selected = reversed[reversed >= 2];          // [4, 3, 2]
  auto filtered = selected[selected < 4];           // [3, 2]
  ASSERT_EQ(filtered.size(), 2);
  EXPECT_EQ(filtered(0), 3);
  EXPECT_EQ(filtered(1), 2);

  filtered(0) = 30;
  EXPECT_EQ(a(3), 30);
  EXPECT_EQ(reversed(1), 30);
  EXPECT_EQ(selected(1), 30);
}

TEST(MaskViewConstructionTest, MaskViewRemaskSizeMismatchThrows) {
  numcxx::dvec a = {1, 2, 3};
  auto selected = a[a > 1]; // [2, 3]
  numcxx::bvec wrong_size(1);
  EXPECT_THROW((void)selected[wrong_size], std::invalid_argument);
}

TEST(MaskViewConstructionTest, EmptyMaskReductionSemantics) {
  numcxx::dvec a = {1, 2, 3};
  auto empty = a[a > 10.0];
  ASSERT_EQ(empty.size(), 0);

  EXPECT_EQ(empty.sum(), 0.0);
  EXPECT_EQ(empty.prod(), 1.0);
  EXPECT_EQ(empty.min(), 0.0);
  EXPECT_EQ(empty.max(), 0.0);
  EXPECT_FALSE(empty.any());
  EXPECT_TRUE(empty.all());

  EXPECT_THROW((void)empty.mean(), std::runtime_error);
  EXPECT_THROW((void)empty.var(), std::runtime_error);
  EXPECT_THROW((void)empty.std(), std::runtime_error);
  EXPECT_THROW((void)empty.argmin(), std::runtime_error);
  EXPECT_THROW((void)empty.argmax(), std::runtime_error);
}

TEST(MaskViewConstructionTest, ExplicitLayoutLeftIndirectViewMaskUsesLogicalOrder) {
  using left_matrix = numcxx::ndarray<double, numcxx::dextents<2>, numcxx::layout_left>;
  left_matrix a(3, 4);
  for (numcxx::size_type i = 0; i < 3; ++i)
    for (numcxx::size_type j = 0; j < 4; ++j)
      a(i, j) = static_cast<double>(10 * i + j);

  auto view = a(numcxx::full_extent, numcxx::uvec{3, 0});
  auto selected = view[view > 10.0];
  const auto expected = logical_mask_values(view, 10.0);
  ASSERT_EQ(selected.size(), expected.size());
  for (numcxx::size_type i = 0; i < selected.size(); ++i)
    EXPECT_EQ(selected(i), expected[i]);
}
