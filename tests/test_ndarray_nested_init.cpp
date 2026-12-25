#include "numcxx.h"
#include <gtest/gtest.h>

// ============================================================================
// Nested Initializer List Constructor Tests
// ============================================================================

// 1. 1D array tests
TEST(NdarrayNestedInitTest, Vec1D) {
  // Dynamic 1D array
  numcxx::dvec v = {1.0, 2.0, 3.0, 4.0};

  EXPECT_EQ(v.rank(), 1);
  EXPECT_EQ(v.extent(0), 4);
  EXPECT_EQ(v.size(), 4);

  EXPECT_DOUBLE_EQ(v[0], 1.0);
  EXPECT_DOUBLE_EQ(v[1], 2.0);
  EXPECT_DOUBLE_EQ(v[2], 3.0);
  EXPECT_DOUBLE_EQ(v[3], 4.0);
}

TEST(NdarrayNestedInitTest, Vec1DStatic) {
  // Static 1D array (fixed size)
  numcxx::dvec4 v = {1.0, 2.0, 3.0, 4.0};

  EXPECT_EQ(v.rank(), 1);
  EXPECT_EQ(v.extent(0), 4);
  EXPECT_EQ(v.size(), 4);

  EXPECT_DOUBLE_EQ(v[0], 1.0);
  EXPECT_DOUBLE_EQ(v[1], 2.0);
  EXPECT_DOUBLE_EQ(v[2], 3.0);
  EXPECT_DOUBLE_EQ(v[3], 4.0);
}

// 2. 2D array tests
TEST(NdarrayNestedInitTest, Mat2D) {
  // Dynamic 2D array 2x3
  numcxx::dmat a = {{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}};

  EXPECT_EQ(a.rank(), 2);
  EXPECT_EQ(a.extent(0), 2);
  EXPECT_EQ(a.extent(1), 3);
  EXPECT_EQ(a.size(), 6);

  // Nested lists describe logical rows, independent of physical layout.
  EXPECT_DOUBLE_EQ(a(0, 0), 1.0);
  EXPECT_DOUBLE_EQ(a(0, 1), 2.0);
  EXPECT_DOUBLE_EQ(a(0, 2), 3.0);
  EXPECT_DOUBLE_EQ(a(1, 0), 4.0);
  EXPECT_DOUBLE_EQ(a(1, 1), 5.0);
  EXPECT_DOUBLE_EQ(a(1, 2), 6.0);
}

TEST(NdarrayNestedInitTest, Mat2DStatic) {
  // Static 2D array 2x3
  numcxx::mat_fixed<double, 2, 3> a = {{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}};

  EXPECT_EQ(a.rank(), 2);
  EXPECT_EQ(a.extent(0), 2);
  EXPECT_EQ(a.extent(1), 3);
  EXPECT_EQ(a.size(), 6);

  EXPECT_DOUBLE_EQ(a(0, 0), 1.0);
  EXPECT_DOUBLE_EQ(a(0, 1), 2.0);
  EXPECT_DOUBLE_EQ(a(0, 2), 3.0);
  EXPECT_DOUBLE_EQ(a(1, 0), 4.0);
  EXPECT_DOUBLE_EQ(a(1, 1), 5.0);
  EXPECT_DOUBLE_EQ(a(1, 2), 6.0);
}

// 3. 3D array tests
TEST(NdarrayNestedInitTest, Cube3D) {
  // Dynamic 3D array 2x2x2
  numcxx::dcube a = {{{1.0, 2.0}, {3.0, 4.0}}, {{5.0, 6.0}, {7.0, 8.0}}};

  EXPECT_EQ(a.rank(), 3);
  EXPECT_EQ(a.extent(0), 2);
  EXPECT_EQ(a.extent(1), 2);
  EXPECT_EQ(a.extent(2), 2);
  EXPECT_EQ(a.size(), 8);

  EXPECT_DOUBLE_EQ(a(0, 0, 0), 1.0);
  EXPECT_DOUBLE_EQ(a(0, 0, 1), 2.0);
  EXPECT_DOUBLE_EQ(a(0, 1, 0), 3.0);
  EXPECT_DOUBLE_EQ(a(0, 1, 1), 4.0);
  EXPECT_DOUBLE_EQ(a(1, 0, 0), 5.0);
  EXPECT_DOUBLE_EQ(a(1, 0, 1), 6.0);
  EXPECT_DOUBLE_EQ(a(1, 1, 0), 7.0);
  EXPECT_DOUBLE_EQ(a(1, 1, 1), 8.0);
}

TEST(NdarrayNestedInitTest, Cube3DStatic) {
  // Static 3D array 2x2x2
  numcxx::dcube222 a = {{{1.0, 2.0}, {3.0, 4.0}}, {{5.0, 6.0}, {7.0, 8.0}}};

  EXPECT_EQ(a.rank(), 3);
  EXPECT_EQ(a.extent(0), 2);
  EXPECT_EQ(a.extent(1), 2);
  EXPECT_EQ(a.extent(2), 2);
  EXPECT_EQ(a.size(), 8);

  EXPECT_DOUBLE_EQ(a(0, 0, 0), 1.0);
  EXPECT_DOUBLE_EQ(a(0, 0, 1), 2.0);
  EXPECT_DOUBLE_EQ(a(0, 1, 0), 3.0);
  EXPECT_DOUBLE_EQ(a(0, 1, 1), 4.0);
  EXPECT_DOUBLE_EQ(a(1, 0, 0), 5.0);
  EXPECT_DOUBLE_EQ(a(1, 0, 1), 6.0);
  EXPECT_DOUBLE_EQ(a(1, 1, 0), 7.0);
  EXPECT_DOUBLE_EQ(a(1, 1, 1), 8.0);
}

// 4. Different numeric types
TEST(NdarrayNestedInitTest, DifferentTypes) {
  // int
  numcxx::imat im = {{1, 2, 3}, {4, 5, 6}};
  EXPECT_EQ(im(0, 0), 1);
  EXPECT_EQ(im(1, 1), 5);

  // unsigned int
  numcxx::umat um = {{1u, 2u, 3u}, {4u, 5u, 6u}};
  EXPECT_EQ(um(0, 0), 1u);
  EXPECT_EQ(um(1, 1), 5u);

  // float
  numcxx::fmat fm = {{1.0f, 2.0f, 3.0f}, {4.0f, 5.0f, 6.0f}};
  EXPECT_FLOAT_EQ(fm(0, 0), 1.0f);
  EXPECT_FLOAT_EQ(fm(1, 1), 5.0f);

  // double
  numcxx::dmat dm = {{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}};
  EXPECT_DOUBLE_EQ(dm(0, 0), 1.0);
  EXPECT_DOUBLE_EQ(dm(1, 1), 5.0);
}

TEST(NdarrayNestedInitTest, ExplicitLayoutLeftUsesLogicalRowsForConstructionAndAssignment) {
  numcxx::ndarray<int, numcxx::dextents<2>, numcxx::layout_left> a = {{1, 2, 3}, {4, 5, 6}};
  EXPECT_EQ(a(0, 0), 1);
  EXPECT_EQ(a(0, 2), 3);
  EXPECT_EQ(a(1, 0), 4);
  EXPECT_EQ(a(1, 2), 6);
  const int storage[] = {1, 4, 2, 5, 3, 6};
  for (numcxx::size_type i = 0; i < a.size(); ++i)
    EXPECT_EQ(a.data()[i], storage[i]);

  a = {{10, 20, 30}, {40, 50, 60}};
  EXPECT_EQ(a(0, 1), 20);
  EXPECT_EQ(a(1, 0), 40);
  EXPECT_EQ(a(1, 2), 60);
  const int assigned_storage[] = {10, 40, 20, 50, 30, 60};
  for (numcxx::size_type i = 0; i < a.size(); ++i)
    EXPECT_EQ(a.data()[i], assigned_storage[i]);
}

TEST(NdarrayNestedInitTest, NonCubic3DRespectsLogicalAxesAndPhysicalLayouts) {
  using right_type = numcxx::ndarray<int, numcxx::dextents<3>, numcxx::layout_right>;
  using left_type = numcxx::ndarray<int, numcxx::dextents<3>, numcxx::layout_left>;
  right_type right = {{{0, 1, 2, 3}, {10, 11, 12, 13}, {20, 21, 22, 23}},
                      {{100, 101, 102, 103}, {110, 111, 112, 113}, {120, 121, 122, 123}}};
  left_type left = {{{0, 1, 2, 3}, {10, 11, 12, 13}, {20, 21, 22, 23}},
                    {{100, 101, 102, 103}, {110, 111, 112, 113}, {120, 121, 122, 123}}};

  ASSERT_EQ(right.extent(0), 2);
  ASSERT_EQ(right.extent(1), 3);
  ASSERT_EQ(right.extent(2), 4);
  EXPECT_EQ(left.extents(), right.extents());
  for (numcxx::size_type i = 0; i < 2; ++i)
    for (numcxx::size_type j = 0; j < 3; ++j)
      for (numcxx::size_type k = 0; k < 4; ++k) {
        const int expected = static_cast<int>(100 * i + 10 * j + k);
        EXPECT_EQ(right(i, j, k), expected);
        EXPECT_EQ(left(i, j, k), expected);
      }

  for (numcxx::size_type p = 0; p < right.size(); ++p) {
    const auto rc = numcxx::unravel_index<numcxx::layout_right>(p, right.extents());
    EXPECT_EQ(right.data()[p], static_cast<int>(100 * rc[0] + 10 * rc[1] + rc[2]));
    const auto lc = numcxx::unravel_index<numcxx::layout_left>(p, left.extents());
    EXPECT_EQ(left.data()[p], static_cast<int>(100 * lc[0] + 10 * lc[1] + lc[2]));
  }
}

TEST(NdarrayNestedInitTest, Rank4NestedInitialization) {
  numcxx::ndarray<int, numcxx::dextents<4>, numcxx::layout_left> a = {{{{1, 2}, {3, 4}, {5, 6}}},
                                                                      {{{7, 8}, {9, 10}, {11, 12}}}};

  ASSERT_EQ(a.rank(), 4);
  EXPECT_EQ(a.extent(0), 2);
  EXPECT_EQ(a.extent(1), 1);
  EXPECT_EQ(a.extent(2), 3);
  EXPECT_EQ(a.extent(3), 2);
  for (numcxx::size_type i = 0; i < 2; ++i)
    for (numcxx::size_type j = 0; j < 3; ++j)
      for (numcxx::size_type k = 0; k < 2; ++k) {
        const int expected = static_cast<int>(1 + 6 * i + 2 * j + k);
        EXPECT_EQ(a(i, 0, j, k), expected);
      }
}
