#include "numcxx.h"
#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <type_traits>

namespace {

template <class Array> void fill_matrix(Array& array) {
  array(0, 0) = 1;
  array(0, 1) = 2;
  array(0, 2) = 2;
  array(1, 0) = 4;
  array(1, 1) = 5;
  array(1, 2) = 6;
}

} // namespace

TEST(NdarrayReductionTest, WholeArrayOperationsRespectStorageLayout) {
  numcxx::ndarray<int, numcxx::dextents<2>, numcxx::layout_right> right(2, 3);
  numcxx::ndarray<int, numcxx::dextents<2>, numcxx::layout_left> left(2, 3);
  fill_matrix(right);
  fill_matrix(left);

  EXPECT_EQ(right.sum(), 20);
  EXPECT_EQ(right.min(), 1);
  EXPECT_EQ(right.max(), 6);
  EXPECT_EQ(right.prod(), 480);
  EXPECT_DOUBLE_EQ(right.mean(), 10.0 / 3.0);
  EXPECT_DOUBLE_EQ(right.var(), 29.0 / 9.0);
  EXPECT_EQ(right.sum(), left.sum());
  EXPECT_EQ(right.min(), left.min());
  EXPECT_EQ(right.max(), left.max());
  EXPECT_EQ(right.argmin(), left.argmin());
  EXPECT_EQ(right.argmax(), left.argmax());
}

TEST(NdarrayReductionTest, AxisOperationsRespectStorageLayoutAndSemantics) {
  numcxx::ndarray<int, numcxx::dextents<2>, numcxx::layout_right> right(2, 3);
  numcxx::ndarray<int, numcxx::dextents<2>, numcxx::layout_left> left(2, 3);
  fill_matrix(right);
  fill_matrix(left);

  const auto sum0 = right.sum(0);
  const auto sum1 = right.sum(-1);
  EXPECT_EQ(sum0.flat(0), 5);
  EXPECT_EQ(sum0.flat(1), 7);
  EXPECT_EQ(sum0.flat(2), 8);
  EXPECT_EQ(sum1.flat(0), 5);
  EXPECT_EQ(sum1.flat(1), 15);
  EXPECT_EQ(right.min(0).flat(2), 2);
  EXPECT_EQ(right.max(0).flat(0), 4);
  EXPECT_EQ(right.prod(1).flat(1), 120);
  EXPECT_DOUBLE_EQ(right.mean(1).flat(0), 5.0 / 3.0);
  EXPECT_NEAR(right.var(1).flat(0), 2.0 / 9.0, 1e-12);
  EXPECT_NEAR(right.std(1).flat(1), std::sqrt(2.0 / 3.0), 1e-12);
  EXPECT_EQ(right.argmin(1).flat(0), 0);
  EXPECT_EQ(right.argmax(1).flat(0), 1);
  EXPECT_EQ(right.argmax(1).flat(1), 2);

  EXPECT_EQ(right.sum(0).flat(1), left.sum(0).flat(1));
  EXPECT_EQ(right.min(1).flat(0), left.min(1).flat(0));
  EXPECT_EQ(right.argmax(0).flat(2), left.argmax(0).flat(2));

  const auto any0 = right.any(0);
  static_assert(std::is_same_v<typename decltype(any0)::value_type, unsigned char>);
  EXPECT_EQ(any0.flat(0), 1);
  EXPECT_EQ(right.all(1).flat(1), 1);

  EXPECT_THROW(static_cast<void>(right.sum(2)), std::out_of_range);
  EXPECT_THROW(static_cast<void>(right.max(-3)), std::out_of_range);
}

TEST(NdarrayReductionTest, AxisReductionsHandleEmptyAxesAndForwarding) {
  numcxx::ndarray<int, numcxx::dextents<2>> empty(2, 0);
  EXPECT_EQ(empty.sum(1).flat(0), 0);
  EXPECT_EQ(empty.prod(1).flat(1), 1);
  EXPECT_EQ(empty.min(1).flat(0), 0);
  EXPECT_EQ(empty.max(1).flat(1), 0);
  EXPECT_EQ(empty.any(1).flat(0), 0);
  EXPECT_EQ(empty.all(1).flat(0), 1);
  EXPECT_THROW(static_cast<void>(empty.mean(1)), std::runtime_error);
  EXPECT_THROW(static_cast<void>(empty.argmin(1)), std::runtime_error);

  numcxx::imat matrix(2, 3);
  fill_matrix(matrix);
  auto sliced = matrix(numcxx::slice({}, {}, -1), numcxx::full_extent);
  EXPECT_EQ(sliced.sum(0).flat(0), matrix.sum(0).flat(0));
  EXPECT_EQ((matrix + matrix).sum(1).flat(1), 30);
  EXPECT_DOUBLE_EQ((matrix * 2).mean(0).flat(2), 8.0);
}

TEST(NdarrayReductionTest, ArgIndicesFollowDefaultLayoutForNestedIndirectViews) {
  numcxx::ndarray<int, numcxx::dextents<2>, numcxx::layout_left> values(2, 3);
  values(0, 0) = 5;
  values(0, 1) = 6;
  values(0, 2) = 1;
  values(1, 0) = 10;
  values(1, 1) = 4;
  values(1, 2) = 3;

  constexpr bool row_major = std::is_same_v<numcxx::default_layout, numcxx::layout_right>;
  EXPECT_EQ(values.argmin(), row_major ? 2 : 4);
  EXPECT_EQ(values.argmax(), row_major ? 3 : 1);

  numcxx::ndarray<int, numcxx::dextents<2>, numcxx::layout_left> nested_source(2, 3);
  nested_source(0, 0) = 1;
  nested_source(0, 1) = 6;
  nested_source(0, 2) = 5;
  nested_source(1, 0) = 3;
  nested_source(1, 1) = 4;
  nested_source(1, 2) = 10;
  numcxx::uvec reversed_rows(2);
  reversed_rows[0] = 1;
  reversed_rows[1] = 0;
  auto reversed = nested_source(numcxx::full_extent, numcxx::slice({}, {}, -1));
  auto selected = reversed(reversed_rows, numcxx::full_extent);
  auto nested = selected(reversed_rows, numcxx::full_extent);
  EXPECT_EQ(nested.argmin(), row_major ? 2 : 4);
  EXPECT_EQ(nested.argmax(), row_major ? 3 : 1);
}

TEST(NdarrayReductionTest, RankOneAndFullOperations) {
  numcxx::ivec values(3);
  values[0] = 4;
  values[1] = 1;
  values[2] = 1;

  EXPECT_EQ(values.sum(), 6);
  EXPECT_EQ(values.min(), 1);
  EXPECT_EQ(values.max(), 4);
  EXPECT_EQ(values.prod(), 4);
  EXPECT_DOUBLE_EQ(values.mean(), 2.0);
  EXPECT_DOUBLE_EQ(values.var(), 2.0);
  EXPECT_DOUBLE_EQ(values.std(), std::sqrt(2.0));
  EXPECT_EQ(values.argmin(), 1);
  EXPECT_EQ(values.argmax(), 0);
}

TEST(NdarrayReductionTest, ComplexStatistics) {
  numcxx::ndarray<std::complex<double>, numcxx::dextents<1>> values(2);
  values[0] = {1.0, 1.0};
  values[1] = {3.0, 3.0};
  EXPECT_EQ(values.mean(), std::complex<double>(2.0, 2.0));
  EXPECT_DOUBLE_EQ(values.var(), 2.0);
  EXPECT_DOUBLE_EQ(values.std(), std::sqrt(2.0));
  EXPECT_EQ(values.mean(0).flat(0), std::complex<double>(2.0, 2.0));
  EXPECT_DOUBLE_EQ(values.var(0).flat(0), 2.0);
  EXPECT_EQ(values.min(0).flat(0), values[0]);
  EXPECT_EQ(values.max(0).flat(0), values[1]);
  EXPECT_EQ(values.argmin(0).flat(0), 0);
  EXPECT_EQ(values.argmax(0).flat(0), 1);
  EXPECT_EQ(values.argmin(), 0);
  EXPECT_EQ(values.argmax(), 1);
}

TEST(NdarrayReductionTest, EmptyReductionIdentitiesAndErrors) {
  numcxx::ndarray<int, numcxx::dextents<2>> values(2, 0);
  EXPECT_EQ(values.sum(), 0);
  EXPECT_EQ(values.min(), 0);
  EXPECT_EQ(values.max(), 0);
  EXPECT_EQ(values.prod(), 1);

  EXPECT_THROW(static_cast<void>(values.mean()), std::runtime_error);
  EXPECT_THROW(static_cast<void>(values.var()), std::runtime_error);
  EXPECT_THROW(static_cast<void>(values.std()), std::runtime_error);
  EXPECT_THROW(static_cast<void>(values.argmin()), std::runtime_error);
  EXPECT_THROW(static_cast<void>(values.argmax()), std::runtime_error);

  numcxx::ivec empty(0);
  EXPECT_EQ(empty.prod(), 1);
  EXPECT_THROW(static_cast<void>(empty.mean()), std::runtime_error);
  EXPECT_THROW(static_cast<void>(empty.var()), std::runtime_error);
  EXPECT_THROW(static_cast<void>(empty.std()), std::runtime_error);
  EXPECT_THROW(static_cast<void>(empty.argmin()), std::runtime_error);
  EXPECT_THROW(static_cast<void>(empty.argmax()), std::runtime_error);
}

TEST(NdarrayReductionTest, AnyAllFullReduction) {
  numcxx::imat values(2, 3);
  for (numcxx::size_type i = 0; i < values.size(); ++i)
    values.flat(i) = 0;
  EXPECT_FALSE(values.any());
  EXPECT_FALSE(values.all());

  values(1, 2) = 5;
  EXPECT_TRUE(values.any());
  EXPECT_FALSE(values.all());

  values(0, 0) = -1;
  values(0, 1) = 1;
  values(0, 2) = 2;
  values(1, 0) = 3;
  values(1, 1) = 4;
  EXPECT_TRUE(values.all());

  numcxx::imat empty(0, 3);
  EXPECT_FALSE(empty.any());
  EXPECT_TRUE(empty.all());

  numcxx::cx_fvec complex_values(2);
  complex_values[0] = {0.0f, 0.0f};
  complex_values[1] = {0.0f, 1.0f};
  EXPECT_TRUE(complex_values.any());
  EXPECT_FALSE(complex_values.all());
}

TEST(NdarrayReductionTest, AnyAllForwardingAndAliases) {
  numcxx::imat matrix(2, 3);
  fill_matrix(matrix);
  auto sliced = matrix(numcxx::slice({}, {}, -1), numcxx::full_extent);
  EXPECT_EQ(sliced.any(), sliced.eval().any());
  EXPECT_EQ(sliced.all(), sliced.eval().all());
  EXPECT_EQ((matrix + matrix).any(), (matrix + matrix).eval().any());
  EXPECT_FALSE((matrix * 0).any());
  EXPECT_TRUE((matrix * 0 + 1).all());

  numcxx::bvec flags(3);
  flags[0] = 0;
  flags[1] = 1;
  flags[2] = 0;
  EXPECT_TRUE(flags.any());
  EXPECT_FALSE(flags.all());
  EXPECT_EQ(flags[1], 1);
}

TEST(NdarrayReductionTest, HigherRankAndViewExpressionForwarding) {
  numcxx::ndarray<int, numcxx::dextents<3>> cube(2, 2, 2);
  for (numcxx::size_type i = 0; i < cube.size(); ++i)
    cube.flat(i) = static_cast<int>(i + 1);
  EXPECT_EQ(cube.sum(), 36);
  EXPECT_EQ(cube.sum(1).flat(0), 4);
  EXPECT_EQ(cube.sum(-2).flat(3), 14);

  numcxx::imat matrix(2, 3);
  fill_matrix(matrix);
  auto sliced = matrix(numcxx::slice({}, {}, -1), numcxx::full_extent);
  EXPECT_EQ(sliced.sum(), 20);
  EXPECT_EQ((matrix + matrix).sum(), 40);
  EXPECT_DOUBLE_EQ((matrix * 2).mean(), 20.0 / 3.0);
  EXPECT_EQ((matrix * 2).min(), 2);
  EXPECT_EQ((matrix * 2).max(), 12);
  EXPECT_EQ((matrix * 2).prod(), 30720);
  EXPECT_DOUBLE_EQ((matrix * 2).var(), 116.0 / 9.0);
  EXPECT_DOUBLE_EQ((matrix * 2).std(), std::sqrt(116.0 / 9.0));
  EXPECT_EQ((matrix * 2).argmin(), 0);
  EXPECT_EQ((matrix * 2).argmax(), 5);
}

TEST(NdarrayReductionTest, IndirectAndMaskViewsReduceWithoutEvaluation) {
  numcxx::imat matrix(2, 3);
  fill_matrix(matrix);
  numcxx::uvec columns(2);
  columns[0] = 0;
  columns[1] = 2;
  auto indirect = matrix[numcxx::indirect(numcxx::full_extent, columns)];
  EXPECT_EQ(indirect.sum(), 13);
  EXPECT_EQ(indirect.min(), 1);
  EXPECT_EQ(indirect.max(), 6);
  EXPECT_EQ(indirect.prod(), 48);
  EXPECT_EQ(indirect.argmin(), 0);
  EXPECT_EQ(indirect.argmax(), 3);
  EXPECT_DOUBLE_EQ(indirect.mean(), 3.25);
  EXPECT_DOUBLE_EQ(indirect.var(), 3.6875);

  numcxx::ivec mask_source(6);
  for (numcxx::size_type i = 0; i < mask_source.size(); ++i)
    mask_source[i] = static_cast<int>(i + 1);
  auto masked = mask_source[mask_source > 3];
  EXPECT_EQ(masked.sum(), 15);
  EXPECT_EQ(masked.min(), 4);
  EXPECT_EQ(masked.max(), 6);
  EXPECT_EQ(masked.prod(), 120);
  EXPECT_EQ(masked.argmin(), 0);
  EXPECT_EQ(masked.argmax(), 2);
  EXPECT_DOUBLE_EQ(masked.mean(), 5.0);
  EXPECT_DOUBLE_EQ(masked.var(), 2.0 / 3.0);
  EXPECT_TRUE(masked.any());
  EXPECT_TRUE(masked.all());

  auto empty_masked = mask_source[mask_source > 10];
  EXPECT_EQ(empty_masked.sum(), 0);
  EXPECT_EQ(empty_masked.prod(), 1);
  EXPECT_FALSE(empty_masked.any());
  EXPECT_TRUE(empty_masked.all());
}
