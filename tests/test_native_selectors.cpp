#include "numcxx.h"
#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <tuple>
#include <type_traits>
#include <utility>

namespace {
using size_type = numcxx::size_type;
using extent_selector = numcxx::extent_slice<size_type, size_type, size_type>;
using range_selector = numcxx::range_slice<size_type, size_type, size_type>;

numcxx::dvec sequence(size_type n) {
  numcxx::dvec result(n);
  for (size_type i = 0; i < n; ++i)
    result.flat_unchecked(i) = static_cast<double>(i);
  return result;
}

void expect_values(const auto& view, std::initializer_list<double> expected) {
  ASSERT_EQ(view.size(), expected.size());
  size_type i = 0;
  for (double value : expected) {
    EXPECT_EQ(view.flat(i), value);
    ++i;
  }
}
} // namespace

TEST(NativeSelectorsTest, PublicTypesAndConcepts) {
  static_assert(numcxx::slice_specifier<extent_selector>);
  static_assert(numcxx::slice_specifier<range_selector>);
  static_assert(numcxx::slice_specifier<std::array<int, 2>>);
  static_assert(numcxx::slice_specifier<std::pair<int, long>>);
  static_assert(numcxx::slice_specifier<std::tuple<int, int>>);
  static_assert(numcxx::slice_specifier<std::integral_constant<int, 1>>);
  static_assert(!numcxx::slice_specifier<std::tuple<int, int, int>>);
  static_assert(!numcxx::slice_specifier<std::pair<double, double>>);
  static_assert(!numcxx::slice_specifier<int*>);
  EXPECT_TRUE(true);
}

TEST(NativeSelectorsTest, ExtentSliceSelectsForwardStridedRange) {
  auto a = sequence(10);
  auto view = a(extent_selector{1, 5, 2});
  ASSERT_EQ(view.rank(), 1);
  ASSERT_EQ(view.extent(0), 5);
  expect_values(view, {1, 3, 5, 7, 9});
}

TEST(NativeSelectorsTest, RangeSliceSelectsForwardStridedRange) {
  auto a = sequence(10);
  auto view = a(range_selector{1, 9, 2});
  ASSERT_EQ(view.rank(), 1);
  ASSERT_EQ(view.extent(0), 4);
  expect_values(view, {1, 3, 5, 7});
}

TEST(NativeSelectorsTest, PairLikeSelectors) {
  auto a = sequence(8);
  expect_values(a(std::array<int, 2>{2, 5}), {2, 3, 4});
  expect_values(a(std::pair<long, size_type>{1, 4}), {1, 2, 3});
  expect_values(a(std::tuple<size_type, size_type>{4, 7}), {4, 5, 6});
}

TEST(NativeSelectorsTest, IntegralConstantsAreAccepted) {
  numcxx::dmat a = {{0, 1, 2}, {3, 4, 5}};
  auto row = a(std::integral_constant<int, 1>{}, numcxx::full_extent);
  ASSERT_EQ(row.rank(), 1);
  expect_values(row, {3, 4, 5});

  const auto b = sequence(10);
  using Offset = std::integral_constant<size_type, 1>;
  using Extent = std::integral_constant<size_type, 3>;
  using Stride = std::integral_constant<size_type, 2>;
  auto e = b(numcxx::extent_slice<Offset, Extent, Stride>{Offset{}, Extent{}, Stride{}});
  static_assert(std::remove_cvref_t<decltype(e)>::extents_type::static_extent(0) == 3);
  expect_values(e, {1, 3, 5});

  using First = std::integral_constant<size_type, 1>;
  using Last = std::integral_constant<size_type, 6>;
  auto r = b(numcxx::range_slice<First, Last, Stride>{First{}, Last{}, Stride{}});
  expect_values(r, {1, 3, 5});

  using PairFirst = std::integral_constant<int, 1>;
  using PairLast = std::integral_constant<int, 4>;
  auto p = b(std::pair<PairFirst, PairLast>{PairFirst{}, PairLast{}});
  expect_values(p, {1, 2, 3});
}

TEST(NativeSelectorsTest, NativeSelectorsComposeWithReversedViews) {
  auto a = sequence(10);
  auto reversed = a(numcxx::slice{{}, {}, -1});
  ASSERT_EQ(reversed.flat(0), 9);

  auto e = reversed(extent_selector{1, 2, 2});
  ASSERT_EQ(e.extent(0), 2);
  EXPECT_TRUE(e.reverse_dims()[0]);
  expect_values(e, {8, 6});

  auto r = reversed(range_selector{1, 4, 2});
  ASSERT_EQ(r.extent(0), 2);
  EXPECT_TRUE(r.reverse_dims()[0]);
  expect_values(r, {8, 6});

  auto p = reversed(std::array<int, 2>{1, 4});
  ASSERT_EQ(p.extent(0), 3);
  EXPECT_TRUE(p.reverse_dims()[0]);
  expect_values(p, {8, 7, 6});
}

TEST(NativeSelectorsTest, NativeSelectorsOnIndirectView) {
  numcxx::dmat a = {{0, 1, 2, 3}, {10, 11, 12, 13}, {20, 21, 22, 23}};
  auto indirect = a(numcxx::full_extent, numcxx::uvec{1, 3});

  auto e = indirect(extent_selector{0, 2, 2}, numcxx::full_extent);
  ASSERT_EQ(e.extent(0), 2);
  ASSERT_EQ(e.extent(1), 2);
  EXPECT_EQ(e(0, 0), 1);
  EXPECT_EQ(e(0, 1), 3);
  EXPECT_EQ(e(1, 0), 21);
  EXPECT_EQ(e(1, 1), 23);

  auto p = indirect(std::array<int, 2>{1, 3}, range_selector{0, 2, 1});
  ASSERT_EQ(p.extent(0), 2);
  ASSERT_EQ(p.extent(1), 2);
  EXPECT_EQ(p(0, 0), 11);
  EXPECT_EQ(p(0, 1), 13);
  EXPECT_EQ(p(1, 0), 21);
  EXPECT_EQ(p(1, 1), 23);
}
