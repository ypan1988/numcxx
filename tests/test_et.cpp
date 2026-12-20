
#include "numcxx.h"
#include <gtest/gtest.h>

TEST(NdarrayETTest, SimpleArithmetic) {
  numcxx::dvec a(3), b(3), c(3);

  a(0) = 1.0;
  a(1) = 2.0;
  a(2) = 3.0;
  b(0) = 5.0;
  b(1) = 7.0;
  b(2) = 11.0;

  // test: c = 2*a + b
  c = 2.0 * a + b;

  EXPECT_DOUBLE_EQ(c(0), 2 * 1.0 + 5.0);
  EXPECT_DOUBLE_EQ(c(1), 2 * 2.0 + 7.0);
  EXPECT_DOUBLE_EQ(c(2), 2 * 3.0 + 11.0);
}

TEST(NdarrayETTest, BinaryMulAdd) {
  numcxx::dmat A(2, 2), B(2, 2), C(2, 2);

  A(0, 0) = 1;
  A(0, 1) = 2;
  A(1, 0) = 3;
  A(1, 1) = 4;
  B(0, 0) = 3;
  B(0, 1) = 5;
  B(1, 0) = 7;
  B(1, 1) = 11;

  // C = A*A + B
  C = A * A + B; // elementwise: good ET test

  EXPECT_DOUBLE_EQ(C(0, 0), 1 * 1 + 3);
  EXPECT_DOUBLE_EQ(C(0, 1), 2 * 2 + 5);
  EXPECT_DOUBLE_EQ(C(1, 0), 3 * 3 + 7);
  EXPECT_DOUBLE_EQ(C(1, 1), 4 * 4 + 11);
}

TEST(NdarrayETTest, ExpressionReadsUpdatedOperands) {
  numcxx::dvec a(2), b(2);
  a(0) = 1.0;
  a(1) = 2.0;
  b(0) = 10.0;
  b(1) = 20.0;

  auto expr = a + b;
  a(0) = 42.0;

  const auto result = expr.eval();
  EXPECT_DOUBLE_EQ(result(0), 52.0);
  EXPECT_DOUBLE_EQ(result(1), 22.0);
}

TEST(NdarrayETTest, InPlaceAssignmentSupportsAliasedOperands) {
  constexpr numcxx::size_type n = 4097;
  numcxx::dvec a(n), b(n);
  for (numcxx::size_type i = 0; i < n; ++i) {
    a(i) = static_cast<double>(i % 17) + 1.0;
    b(i) = static_cast<double>(i % 13) - 6.0;
  }

  numcxx::dvec expected(n);
  for (numcxx::size_type i = 0; i < n; ++i)
    expected(i) = a(i) * b(i) + a(i);

  // The destination pointer aliases a leaf of the cached expression.
  a = a * b + a;

  for (numcxx::size_type i = 0; i < n; ++i)
    EXPECT_DOUBLE_EQ(a(i), expected(i));
}
