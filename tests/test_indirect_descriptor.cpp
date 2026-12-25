#include "numcxx.h"
#include <gtest/gtest.h>

#include <array>
#include <tuple>
#include <type_traits>

using namespace numcxx;

namespace {
template <class View>
void expect_flat_matches_logical(const View& view) {
  for (size_type i = 0; i < view.size(); ++i) {
    const auto coords = unravel_index<default_layout>(i, view.extents());
    const auto value = std::apply(
        [&view](auto... idx) { return view(static_cast<index_type>(idx)...); }, coords);
    EXPECT_EQ(view.flat_unchecked(i), value);
  }
}
} // namespace

TEST(IndirectDescriptorTest, NestedIndexArraysComposePhysicalMappings) {
  ndarray<int, dextents<3>> a(4, 6, 8);
  for (size_type i = 0; i < 4; ++i)
    for (size_type j = 0; j < 6; ++j)
      for (size_type k = 0; k < 8; ++k)
        a(i, j, k) = static_cast<int>(100 * i + 10 * j + k);

  auto first = a(full_extent, full_extent, uvec{2, 4, 5});
  auto nested = first(full_extent, full_extent, uvec{2, 0});
  ASSERT_EQ(nested.extent(0), 4);
  ASSERT_EQ(nested.extent(1), 6);
  ASSERT_EQ(nested.extent(2), 2);
  EXPECT_EQ(nested(1, 3, 0), a(1, 3, 5));
  EXPECT_EQ(nested(2, 5, 1), a(2, 5, 2));
  expect_flat_matches_logical(nested);

  auto reversed = first(full_extent, full_extent, slice{{}, {}, -1});
  EXPECT_EQ(reversed(0, 0, 0), a(0, 0, 5));
  EXPECT_EQ(reversed(0, 0, 1), a(0, 0, 4));
  EXPECT_EQ(reversed(0, 0, 2), a(0, 0, 2));
  expect_flat_matches_logical(reversed);

  auto reversed_nested = reversed(full_extent, full_extent, uvec{2, 0});
  EXPECT_EQ(reversed_nested(1, 2, 0), a(1, 2, 2));
  EXPECT_EQ(reversed_nested(1, 2, 1), a(1, 2, 5));
  expect_flat_matches_logical(reversed_nested);
}

TEST(IndirectDescriptorTest, RemovingMappedAxisLeavesUsableAffineIndirectView) {
  imat a(4, 5);
  for (size_type i = 0; i < 4; ++i)
    for (size_type j = 0; j < 5; ++j)
      a(i, j) = static_cast<index_type>(10 * i + j);

  auto rows = a(uvec{3, 1}, full_extent);
  auto row = rows(1, full_extent);
  static_assert(std::is_same_v<decltype(row), indirect_view<index_type, dextents<1>, default_layout>>);
  ASSERT_EQ(row.extent(0), 5);
  for (size_type j = 0; j < 5; ++j)
    EXPECT_EQ(row(j), a(1, j));
  expect_flat_matches_logical(row);
  row(2) = 200;
  EXPECT_EQ(a(1, 2), 200);

  auto cols = a(full_extent, uvec{4, 1});
  auto col = cols(full_extent, 0);
  static_assert(std::is_same_v<decltype(col), indirect_view<index_type, dextents<1>, default_layout>>);
  ASSERT_EQ(col.extent(0), 4);
  for (size_type i = 0; i < 4; ++i)
    EXPECT_EQ(col(i), a(i, 4));
  expect_flat_matches_logical(col);
  col(2) = 240;
  EXPECT_EQ(a(2, 4), 240);
}

TEST(IndirectDescriptorTest, ReversedIndirectSelectionKeepsLogicalCoordinates) {
  ivec a = {0, 10, 20, 30, 40, 50, 60, 70};
  auto picked = a(uvec{2, 4, 5});
  EXPECT_EQ(picked(0), 20);
  EXPECT_EQ(picked(1), 40);
  EXPECT_EQ(picked(2), 50);
  expect_flat_matches_logical(picked);

  auto reversed = picked(slice{{}, {}, -1});
  EXPECT_EQ(reversed(0), 50);
  EXPECT_EQ(reversed(1), 40);
  EXPECT_EQ(reversed(2), 20);
  expect_flat_matches_logical(reversed);

  auto nested = reversed(uvec{2, 0});
  EXPECT_EQ(nested(0), 20);
  EXPECT_EQ(nested(1), 50);
  expect_flat_matches_logical(nested);
}

TEST(IndirectDescriptorTest, ViewMappingsOutliveIntermediateViews) {
  imat a(3, 4);
  for (size_type i = 0; i < 3; ++i)
    for (size_type j = 0; j < 4; ++j)
      a(i, j) = static_cast<index_type>(10 * i + j);

  auto make_view = [&] {
    auto rows = a(full_extent, uvec{3, 1, 0});
    return rows(full_extent, slice{{}, {}, -1});
  };

  auto view = make_view();
  ASSERT_EQ(view.extent(0), 3);
  ASSERT_EQ(view.extent(1), 3);
  EXPECT_EQ(view(0, 0), a(0, 0));
  EXPECT_EQ(view(0, 2), a(0, 3));
  EXPECT_EQ(view(2, 0), a(2, 0));
  EXPECT_EQ(view(2, 2), a(2, 3));
  expect_flat_matches_logical(view);

  auto copied = view;
  copied(0, 0) = 333;
  EXPECT_EQ(a(0, 0), 333);
  EXPECT_EQ(view(0, 0), 333);
}

TEST(IndirectDescriptorTest, MappedAxisDoubleReverseAndReverseStride) {
  ivec a = {0, 10, 20, 30, 40, 50, 60, 70};
  auto picked = a(uvec{2, 4, 5}); // logical [20, 40, 50]

  auto reversed_once = picked(slice{{}, {}, -1});
  auto reversed_twice = reversed_once(slice{{}, {}, -1});
  ASSERT_EQ(reversed_twice.size(), 3);
  EXPECT_EQ(reversed_twice(0), 20);
  EXPECT_EQ(reversed_twice(1), 40);
  EXPECT_EQ(reversed_twice(2), 50);
  expect_flat_matches_logical(reversed_twice);

  auto reverse_stride = picked(slice{{}, {}, -2});
  ASSERT_EQ(reverse_stride.size(), 2);
  EXPECT_EQ(reverse_stride(0), 50);
  EXPECT_EQ(reverse_stride(1), 20);
  expect_flat_matches_logical(reverse_stride);
}

TEST(IndirectDescriptorTest, NestedSelectionsAcrossMultipleMappedAxes) {
  imat m = {{0, 1, 2}, {10, 11, 12}, {20, 21, 22}};
  auto rows = m(uvec{2, 0}, full_extent);
  auto view = rows(full_extent, uvec{2, 1}); // logical [[22, 21], [2, 1]]
  ASSERT_EQ(view.extent(0), 2);
  ASSERT_EQ(view.extent(1), 2);
  EXPECT_EQ(view(0, 0), 22);
  EXPECT_EQ(view(0, 1), 21);
  EXPECT_EQ(view(1, 0), 2);
  EXPECT_EQ(view(1, 1), 1);
  expect_flat_matches_logical(view);

  auto reversed = view(full_extent, slice{{}, {}, -1}); // [[21, 22], [1, 2]]
  EXPECT_EQ(reversed(0, 0), 21);
  EXPECT_EQ(reversed(0, 1), 22);
  EXPECT_EQ(reversed(1, 0), 1);
  EXPECT_EQ(reversed(1, 1), 2);
  expect_flat_matches_logical(reversed);

  auto nested = view(uvec{1, 0}, full_extent); // [[2, 1], [22, 21]]
  EXPECT_EQ(nested(0, 0), 2);
  EXPECT_EQ(nested(0, 1), 1);
  EXPECT_EQ(nested(1, 0), 22);
  EXPECT_EQ(nested(1, 1), 21);
  expect_flat_matches_logical(nested);
}
