#include "numcxx.h"
#include <gtest/gtest.h>

TEST(ViewMaterializationTest, GsliceViewForwardStridedAndReversed) {
  numcxx::dmat a = {{0, 1, 2, 3, 4},
                    {10, 11, 12, 13, 14},
                    {20, 21, 22, 23, 24}};

  auto forward = a(numcxx::full_extent, numcxx::slice{0, 5, 2});
  numcxx::dmat forward_copy(forward);
  ASSERT_EQ(forward_copy.extent(0), 3);
  ASSERT_EQ(forward_copy.extent(1), 3);
  for (numcxx::size_type i = 0; i < 3; ++i)
    for (numcxx::size_type j = 0; j < 3; ++j)
      EXPECT_EQ(forward_copy(i, j), forward(i, j));

  auto reversed = a(numcxx::slice{{}, {}, -1}, numcxx::slice{{}, {}, -1});
  numcxx::dmat reversed_copy(reversed);
  ASSERT_EQ(reversed_copy.extent(0), 3);
  ASSERT_EQ(reversed_copy.extent(1), 5);
  for (numcxx::size_type i = 0; i < 3; ++i)
    for (numcxx::size_type j = 0; j < 5; ++j)
      EXPECT_EQ(reversed_copy(i, j), reversed(i, j));

  reversed_copy(0, 0) = 777.0;
  EXPECT_NE(a(2, 4), 777.0);
  EXPECT_EQ(reversed(0, 0), 24.0);
}

TEST(ViewMaterializationTest, IndirectViewMaterializesLogicalOrder) {
  numcxx::imat a(4, 5);
  for (numcxx::size_type i = 0; i < 4; ++i)
    for (numcxx::size_type j = 0; j < 5; ++j)
      a(i, j) = static_cast<numcxx::index_type>(10 * i + j);

  auto indirect = a(numcxx::uvec{3, 1}, numcxx::slice{0, 5, 2});
  numcxx::imat copy(indirect);
  ASSERT_EQ(copy.extent(0), 2);
  ASSERT_EQ(copy.extent(1), 3);
  for (numcxx::size_type i = 0; i < 2; ++i)
    for (numcxx::size_type j = 0; j < 3; ++j)
      EXPECT_EQ(copy(i, j), indirect(i, j));

  copy(0, 0) = 999;
  EXPECT_EQ(a(3, 0), 30);
  EXPECT_EQ(indirect(0, 0), 30);
}

TEST(ViewMaterializationTest, MaskViewMaterializesSelectedValues) {
  numcxx::dvec values = {1, 2, 3, 4, 5};
  auto selected = values[values > 2.0];
  numcxx::dvec copy(selected);
  ASSERT_EQ(copy.size(), 3);
  EXPECT_EQ(copy(0), 3.0);
  EXPECT_EQ(copy(1), 4.0);
  EXPECT_EQ(copy(2), 5.0);

  copy(0) = 300.0;
  EXPECT_EQ(values(2), 3.0);
  EXPECT_EQ(selected(0), 3.0);
}
