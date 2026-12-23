#include "numcxx.h"

#include <algorithm>
#include <concepts>
#include <iterator>
#include <numeric>
#include <ranges>
#include <type_traits>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

TEST(NdarrayIteratorTest, ExposesContiguousRandomAccessRange) {
  using array = numcxx::imat;
  static_assert(std::same_as<array::iterator, array::pointer>);
  static_assert(std::same_as<array::const_iterator, array::const_pointer>);
  static_assert(std::same_as<decltype(std::declval<array&>().begin()), array::iterator>);
  static_assert(std::same_as<decltype(std::declval<array&>().end()), array::iterator>);
  static_assert(std::same_as<decltype(std::declval<const array&>().begin()), array::const_iterator>);
  static_assert(std::same_as<decltype(std::declval<const array&>().end()), array::const_iterator>);
  static_assert(std::same_as<decltype(std::declval<const array&>().cbegin()), array::const_iterator>);
  static_assert(std::same_as<decltype(std::declval<const array&>().cend()), array::const_iterator>);
  static_assert(std::ranges::contiguous_range<array&>);
  static_assert(std::ranges::contiguous_range<const array&>);
  static_assert(std::ranges::sized_range<array&>);
}

TEST(NdarrayIteratorTest, MutableIterationFollowsStorageOrder) {
  numcxx::mat<int> a(2, 3);
  int value = 0;
  for (int& x : a)
    x = value++;

  const std::vector<int> expected{0, 1, 2, 3, 4, 5};
  EXPECT_EQ(std::vector<int>(a.begin(), a.end()), expected);
  EXPECT_EQ(a.cbegin(), a.begin());
  EXPECT_EQ(a.cend(), a.end());
  EXPECT_EQ(a.end() - a.begin(), 6);
  EXPECT_EQ(*a.begin(), 0);
  EXPECT_EQ(*(a.end() - 1), 5);
}

TEST(NdarrayIteratorTest, WorksWithStandardAlgorithmsAndRanges) {
  numcxx::vec<int> values = {4, 2, 5, 1, 3};

  std::ranges::sort(values);
  EXPECT_EQ(std::vector<int>(values.begin(), values.end()), (std::vector<int>{1, 2, 3, 4, 5}));

  std::iota(values.begin(), values.end(), 10);
  EXPECT_EQ(std::accumulate(values.cbegin(), values.cend(), 0), 60);

  const auto it = std::find(values.begin(), values.end(), 13);
  ASSERT_NE(it, values.end());
  EXPECT_EQ(it - values.begin(), 3);
  *it = -1;
  EXPECT_EQ(values(3), -1);
}

TEST(NdarrayIteratorTest, ConstIteratorsAreReadOnlyContiguous) {
  using value_type = numcxx::imat::value_type;
  const numcxx::imat a = {{1, 2, 3}, {4, 5, 6}};
  static_assert(std::same_as<decltype(*a.begin()), const value_type&>);
  static_assert(std::same_as<decltype(*a.cbegin()), const value_type&>);

  EXPECT_EQ(a.begin(), a.data());
  EXPECT_EQ(a.end(), a.data() + a.size());
  EXPECT_EQ(std::distance(a.begin(), a.end()), 6);
  EXPECT_EQ(*a.begin(), 1);
  EXPECT_EQ(*(a.end() - 1), 6);
  EXPECT_EQ(std::accumulate(a.cbegin(), a.cend(), value_type{0}), 21);
}

TEST(NdarrayIteratorTest, IterationFollowsPhysicalStorageOrderForLayoutLeft) {
  numcxx::ndarray<int, numcxx::dextents<2>, numcxx::layout_left> a(2, 3);
  for (numcxx::size_type i = 0; i < 2; ++i)
    for (numcxx::size_type j = 0; j < 3; ++j)
      a(i, j) = 10 * static_cast<int>(i) + static_cast<int>(j);

  const std::vector<int> expected{0, 10, 1, 11, 2, 12};
  EXPECT_EQ(std::vector<int>(a.begin(), a.end()), expected);
  EXPECT_EQ(a.flat(0), 0);
  for (numcxx::size_type i = 0; i < a.size(); ++i) {
    const auto coordinates = numcxx::unravel_index<numcxx::default_layout>(i, a.extents());
    EXPECT_EQ(a.flat(i), a(coordinates[0], coordinates[1]));
  }
}

TEST(NdarrayIteratorTest, EmptyArrayHasEmptyRange) {
  numcxx::vec<int> v(0);
  EXPECT_EQ(v.begin(), v.end());
  EXPECT_EQ(v.cbegin(), v.cend());
  EXPECT_EQ(v.end() - v.begin(), 0);
}
