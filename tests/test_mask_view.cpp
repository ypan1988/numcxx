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
