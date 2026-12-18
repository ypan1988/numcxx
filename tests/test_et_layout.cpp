#include "numcxx.h"
#include <gtest/gtest.h>

// ============================================================
// Layout correctness tests for ET system
// These tests verify that flat(i) makes operations
// independent of physical storage layout.
// ============================================================

// ------------------------------------------------------------
// Row-major vs Column-major
// ------------------------------------------------------------
TEST(NdarrayETLayoutTest, RowVsColumnMajor) {
  numcxx::ndarray<double, numcxx::dextents<2>, numcxx::layout_right> A(2, 2);
  numcxx::ndarray<double, numcxx::dextents<2>, numcxx::layout_left> B(2, 2);
  numcxx::dmat C(2, 2);

  // A
  A(0, 0) = 1;
  A(0, 1) = 2;
  A(1, 0) = 3;
  A(1, 1) = 4;

  // B
  B(0, 0) = 10;
  B(0, 1) = 20;
  B(1, 0) = 30;
  B(1, 1) = 40;

  C = A + B;

  EXPECT_DOUBLE_EQ(C(0, 0), 11);
  EXPECT_DOUBLE_EQ(C(0, 1), 22);
  EXPECT_DOUBLE_EQ(C(1, 0), 33);
  EXPECT_DOUBLE_EQ(C(1, 1), 44);
}

// ------------------------------------------------------------
// Mixed layout inside expression tree
// ------------------------------------------------------------
TEST(NdarrayETLayoutTest, MixedLayoutExpression) {
  numcxx::ndarray<double, numcxx::dextents<2>, numcxx::layout_right> A(2, 2);
  numcxx::ndarray<double, numcxx::dextents<2>, numcxx::layout_left> B(2, 2);
  numcxx::dmat C(2, 2);

  A(0, 0) = 1;
  A(0, 1) = 2;
  A(1, 0) = 3;
  A(1, 1) = 4;
  B(0, 0) = 5;
  B(0, 1) = 6;
  B(1, 0) = 7;
  B(1, 1) = 8;

  // composed ET expression
  C = A * A + B;

  EXPECT_DOUBLE_EQ(C(0, 0), 1 * 1 + 5);
  EXPECT_DOUBLE_EQ(C(0, 1), 2 * 2 + 6);
  EXPECT_DOUBLE_EQ(C(1, 0), 3 * 3 + 7);
  EXPECT_DOUBLE_EQ(C(1, 1), 4 * 4 + 8);
}

// ------------------------------------------------------------
// Scalar + non-default layout
// ------------------------------------------------------------
TEST(NdarrayETLayoutTest, ScalarWithColumnMajor) {
  numcxx::ndarray<double, numcxx::dextents<2>, numcxx::layout_left> A(2, 2);
  numcxx::dmat C(2, 2);

  A(0, 0) = 1;
  A(0, 1) = 2;
  A(1, 0) = 3;
  A(1, 1) = 4;

  C = A + 1.0;

  EXPECT_DOUBLE_EQ(C(0, 0), 2);
  EXPECT_DOUBLE_EQ(C(0, 1), 3);
  EXPECT_DOUBLE_EQ(C(1, 0), 4);
  EXPECT_DOUBLE_EQ(C(1, 1), 5);
}

TEST(NdarrayETLayoutTest, FlatAccessIsMutableAndLayoutIndependent) {
  numcxx::ndarray<int, numcxx::dextents<2>, numcxx::layout_left> A(2, 2);
  A(0, 0) = 1;
  A(0, 1) = 2;
  A(1, 0) = 3;
  A(1, 1) = 4;

  static_assert(std::is_same_v<decltype(A.flat(0)), int&>);
  A.flat(1) = 20;
  EXPECT_EQ(A(0, 1), 20);
  EXPECT_EQ(A.flat(2), 3);
  static_assert(std::is_same_v<decltype(A.flat_unchecked(0)), int&>);
  A.flat_unchecked(2) = 30;
  EXPECT_EQ(A(1, 0), 30);
  EXPECT_EQ(A.flat(2), A.flat_unchecked(2));

  const auto& const_A = A;
  static_assert(std::is_same_v<decltype(const_A.flat(0)), const int&>);
  static_assert(std::is_same_v<decltype(const_A.flat_unchecked(0)), const int&>);
  EXPECT_EQ(const_A.flat(1), 20);
  EXPECT_EQ(const_A.flat_unchecked(2), 30);
}

// ------------------------------------------------------------
// Gslice view + layout
// ------------------------------------------------------------
TEST(NdarrayETLayoutTest, GsliceViewWithLayout) {
  numcxx::dmat A(2, 3);

  A(0, 0) = 1;
  A(0, 1) = 2;
  A(0, 2) = 3;
  A(1, 0) = 4;
  A(1, 1) = 5;
  A(1, 2) = 6;

  auto s = A(0, numcxx::slice());

  numcxx::dvec B(3);
  B = s + 1.0;

  EXPECT_DOUBLE_EQ(B(0), 2);
  EXPECT_DOUBLE_EQ(B(1), 3);
  EXPECT_DOUBLE_EQ(B(2), 4);
}

TEST(NdarrayETLayoutTest, GsliceViewScalarCompoundAssignmentUsesLogicalOrder) {
  numcxx::ivec values(6);
  for (numcxx::size_type i = 0; i < values.size(); ++i)
    values[i] = static_cast<int>(i);
  auto view = values(numcxx::slice(1, 5, 2));

  view += 10;

  EXPECT_EQ(values[0], 0);
  EXPECT_EQ(values[1], 11);
  EXPECT_EQ(values[2], 2);
  EXPECT_EQ(values[3], 13);
  EXPECT_EQ(values[4], 4);
  EXPECT_EQ(values[5], 5);
}

TEST(NdarrayETLayoutTest, StridedSliceExpressionAssignmentUsesLogicalOrder) {
  numcxx::ndarray<int, numcxx::dextents<2>, numcxx::layout_right> A(3, 4);
  for (numcxx::size_type i = 0; i < A.extent(0); ++i)
    for (numcxx::size_type j = 0; j < A.extent(1); ++j)
      A(i, j) = static_cast<int>(10 * i + j);

  auto view = A(numcxx::full_extent, numcxx::slice(0, 4, 2));
  view = view + 100;

  for (numcxx::size_type i = 0; i < A.extent(0); ++i) {
    EXPECT_EQ(A(i, 0), static_cast<int>(10 * i + 100));
    EXPECT_EQ(A(i, 2), static_cast<int>(10 * i + 102));
    EXPECT_EQ(A(i, 1), static_cast<int>(10 * i + 1));
    EXPECT_EQ(A(i, 3), static_cast<int>(10 * i + 3));
  }
}

TEST(NdarrayETLayoutTest, GsliceViewFlatUsesDefaultOrderForReversedStrides) {
  numcxx::ndarray<int, numcxx::dextents<2>, numcxx::layout_left> A(3, 5);
  for (numcxx::size_type i = 0; i < A.extent(0); ++i)
    for (numcxx::size_type j = 0; j < A.extent(1); ++j)
      A(i, j) = static_cast<int>(10 * i + j);

  auto view = A(numcxx::slice({}, {}, -1), numcxx::slice(0, 5, 2));
  for (numcxx::size_type i = 0; i < view.size(); ++i) {
    const auto index = numcxx::unravel_index<numcxx::default_layout>(i, view.extents());
    EXPECT_EQ(view.flat(i), view(index[0], index[1]));
    EXPECT_EQ(view.flat_unchecked(i), view.flat(i));
    view.flat(i) = static_cast<int>(100 + i);
    EXPECT_EQ(view.flat_unchecked(i), static_cast<int>(100 + i));
    EXPECT_EQ(view(index[0], index[1]), static_cast<int>(100 + i));
  }
}

TEST(NdarrayETLayoutTest, ExpressionUncheckedFlatUsesDefaultLayoutOrder) {
  numcxx::ndarray<int, numcxx::dextents<2>, numcxx::layout_left> A(2, 3);
  numcxx::ndarray<int, numcxx::dextents<2>, numcxx::layout_right> B(2, 3);
  for (numcxx::size_type i = 0; i < A.extent(0); ++i) {
    for (numcxx::size_type j = 0; j < A.extent(1); ++j) {
      A(i, j) = static_cast<int>(10 * i + j);
      B(i, j) = static_cast<int>(100 * i + j);
    }
  }

  const auto expression = A + B;
  for (numcxx::size_type i = 0; i < expression.size(); ++i)
    EXPECT_EQ(expression.flat_unchecked(i), A.flat(i) + B.flat(i));
  EXPECT_THROW((void)expression.flat(expression.size()), std::out_of_range);
}

TEST(NdarrayETLayoutTest, NonDefaultLayoutExpressionAssignmentUsesLogicalOrder) {
  numcxx::ndarray<int, numcxx::dextents<2>, numcxx::layout_left> A(2, 3);
  numcxx::ndarray<int, numcxx::dextents<2>, numcxx::layout_left> B(2, 3);
  for (numcxx::size_type i = 0; i < A.extent(0); ++i) {
    for (numcxx::size_type j = 0; j < A.extent(1); ++j) {
      A(i, j) = static_cast<int>(10 * i + j);
      B(i, j) = static_cast<int>(100 * i + j);
    }
  }

  A = A + B;

  for (numcxx::size_type i = 0; i < A.extent(0); ++i)
    for (numcxx::size_type j = 0; j < A.extent(1); ++j)
      EXPECT_EQ(A(i, j), static_cast<int>(110 * i + 2 * j));
}

//// ------------------------------------------------------------
//// mask view + expression + layout
//// ------------------------------------------------------------
//test(ndarrayetlayouttest, maskwithexpression) {
//  numcxx::ivec a(5);
//
//  a(0) = 1;
//  a(1) = 2;
//  a(2) = 3;
//  a(3) = 4;
//  a(4) = 5;
//
//  // et boolean expression
//  auto mask = (a > 2);
//
//  auto filtered = a[mask];
//
//  assert_eq(filtered.size(), 3);
//
//  expect_eq(filtered[0], 3);
//  expect_eq(filtered[1], 4);
//  expect_eq(filtered[2], 5);
//}
//
//// ------------------------------------------------------------
//// Nested ET + layout + scalar
//// ------------------------------------------------------------
//TEST(NdarrayETLayoutTest, NestedExpressionWithLayout) {
//  numcxx::ndarray<double, numcxx::dextents<2>, numcxx::layout_right> A(2, 2);
//  numcxx::ndarray<double, numcxx::dextents<2>, numcxx::layout_left> B(2, 2);
//  numcxx::dmat C(2, 2);
//
//  A(0, 0) = 1;
//  A(0, 1) = 2;
//  A(1, 0) = 3;
//  A(1, 1) = 4;
//
//  B(0, 0) = 10;
//  B(0, 1) = 20;
//  B(1, 0) = 30;
//  B(1, 1) = 40;
//
//  // more complex ET chain
//  C = 2.0 * A + B * A;
//
//  EXPECT_DOUBLE_EQ(C(0, 0), 2 * 1 + 10 * 1);
//  EXPECT_DOUBLE_EQ(C(0, 1), 2 * 2 + 20 * 2);
//  EXPECT_DOUBLE_EQ(C(1, 0), 2 * 3 + 30 * 3);
//  EXPECT_DOUBLE_EQ(C(1, 1), 2 * 4 + 40 * 4);
//}