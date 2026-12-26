
#include "numcxx.h"
#include <gtest/gtest.h>
#include <type_traits>
#include <utility>

TEST(NdarrayAssignmentTest, DynamicToDynamic) {
  numcxx::dmat A(2, 2);
  A(0, 0) = 1.0;
  A(0, 1) = 2.0;
  A(1, 0) = 3.0;
  A(1, 1) = 4.0;

  numcxx::dmat B(2, 2);
  B = A;

  EXPECT_DOUBLE_EQ(B(0, 0), 1.0);
  EXPECT_DOUBLE_EQ(B(0, 1), 2.0);
  EXPECT_DOUBLE_EQ(B(1, 0), 3.0);
  EXPECT_DOUBLE_EQ(B(1, 1), 4.0);
}

TEST(NdarrayAssignmentTest, FixedToFixed) {
  numcxx::imat33 A;
  A(0, 0) = 1;
  A(0, 1) = 2;
  A(0, 2) = 3;
  A(1, 0) = 4;
  A(1, 1) = 5;
  A(1, 2) = 6;
  A(2, 0) = 7;
  A(2, 1) = 8;
  A(2, 2) = 9;

  numcxx::imat33 B;
  B = A;

  EXPECT_EQ(B(1, 2), 6);
  EXPECT_EQ(B(2, 0), 7);
}

TEST(ViewAssignmentTest, GsliceCopyAssignmentWritesThrough) {
  numcxx::dmat a = {{1, 2, 3}, {4, 5, 6}, {7, 8, 9}};
  numcxx::dmat b = {{10, 11, 12}, {13, 14, 15}, {16, 17, 18}};

  auto dst = a(numcxx::slice{0, 2}, numcxx::full_extent);
  auto src = b(numcxx::slice{0, 2}, numcxx::full_extent);
  dst = src;

  EXPECT_EQ(a(0, 0), 10.0);
  EXPECT_EQ(a(1, 2), 15.0);
  EXPECT_EQ(a(2, 0), 7.0);
  EXPECT_EQ(dst(0, 0), 10.0);
  EXPECT_EQ(b(0, 0), 10.0);

  dst(0, 0) = 99.0;
  EXPECT_EQ(a(0, 0), 99.0);
  EXPECT_EQ(b(0, 0), 10.0);
}

TEST(ViewAssignmentTest, GsliceMoveAssignmentWritesThrough) {
  numcxx::dmat a = {{1, 2}, {3, 4}};
  numcxx::dmat b = {{10, 20}, {30, 40}};
  auto dst = a(numcxx::full_extent, numcxx::full_extent);
  auto src = b(numcxx::full_extent, numcxx::full_extent);

  dst = std::move(src);

  EXPECT_EQ(a(0, 0), 10.0);
  EXPECT_EQ(a(1, 1), 40.0);
  EXPECT_EQ(b(0, 0), 10.0);
  EXPECT_EQ(src(0, 0), 10.0);

  dst(1, 1) = 99.0;
  EXPECT_EQ(a(1, 1), 99.0);
  EXPECT_EQ(b(1, 1), 40.0);
}

TEST(ViewAssignmentTest, GsliceCrossTypeAndLayoutAssignmentWritesThrough) {
  numcxx::dmat target = {{0, 0, 0}, {0, 0, 0}};
  auto dst = target(numcxx::full_extent, numcxx::full_extent);

  const numcxx::dmat const_source = {{1, 2, 3}, {4, 5, 6}};
  auto const_view = const_source(numcxx::full_extent, numcxx::full_extent);
  dst = const_view;
  EXPECT_EQ(target(0, 0), 1.0);
  EXPECT_EQ(target(1, 2), 6.0);

  numcxx::ndarray<double, numcxx::dextents<2>, numcxx::layout_left> left(2, 3);
  for (numcxx::size_type i = 0; i < 2; ++i)
    for (numcxx::size_type j = 0; j < 3; ++j)
      left(i, j) = static_cast<double>(10 * i + j);
  auto left_view = left(numcxx::full_extent, numcxx::full_extent);
  dst = left_view;
  EXPECT_EQ(target(0, 2), 2.0);
  EXPECT_EQ(target(1, 0), 10.0);
  EXPECT_EQ(target(1, 2), 12.0);
}

TEST(ViewAssignmentTest, OverlappingAndReversedAssignmentsReadOriginalSource) {
  numcxx::dvec a = {1, 2, 3, 4, 5};
  auto dst = a(numcxx::slice{1, 5});
  auto src = a(numcxx::slice{0, 4});
  dst = src;

  const double expected[] = {1, 1, 2, 3, 4};
  for (numcxx::size_type i = 0; i < a.size(); ++i)
    EXPECT_EQ(a(i), expected[i]);

  numcxx::dvec b = {1, 2, 3, 4, 5};
  auto reversed = b(numcxx::slice{{}, {}, -1});
  reversed = b;
  const double expected_reversed[] = {5, 4, 3, 2, 1};
  for (numcxx::size_type i = 0; i < b.size(); ++i)
    EXPECT_EQ(b(i), expected_reversed[i]);
}

TEST(ViewAssignmentTest, IndirectAndMaskCopyAssignmentWritesThrough) {
  numcxx::dmat a = {{1, 2, 3}, {4, 5, 6}};
  numcxx::dmat b = {{10, 20, 30}, {40, 50, 60}};
  auto dst = a(numcxx::full_extent, numcxx::uvec{0, 2});
  auto src = b(numcxx::full_extent, numcxx::uvec{0, 2});
  dst = src;

  EXPECT_EQ(a(0, 0), 10.0);
  EXPECT_EQ(a(0, 2), 30.0);
  EXPECT_EQ(a(1, 0), 40.0);
  EXPECT_EQ(a(1, 1), 5.0);
  EXPECT_EQ(a(1, 2), 60.0);
  dst(0, 0) = 99.0;
  EXPECT_EQ(a(0, 0), 99.0);
  EXPECT_EQ(b(0, 0), 10.0);

  numcxx::dvec x = {1, 2, 3, 4};
  numcxx::dvec y = {10, 20, 30, 40};
  auto mask_dst = x[x > 2];
  auto mask_src = y[y > 20];
  mask_dst = mask_src;

  EXPECT_EQ(x(0), 1.0);
  EXPECT_EQ(x(1), 2.0);
  EXPECT_EQ(x(2), 30.0);
  EXPECT_EQ(x(3), 40.0);
  EXPECT_EQ(mask_dst(0), 30.0);
  mask_dst(0) = 99.0;
  EXPECT_EQ(x(2), 99.0);
  EXPECT_EQ(y(2), 30.0);
}

TEST(ViewAssignmentTest, ShapeMismatchThrowsWithoutModifyingDestination) {
  numcxx::dmat a = {{1, 2, 3}, {4, 5, 6}};
  numcxx::dmat b(3, 2);
  for (numcxx::size_type i = 0; i < 3; ++i)
    for (numcxx::size_type j = 0; j < 2; ++j)
      b(i, j) = static_cast<double>(10 * i + j);

  auto dst = a(numcxx::full_extent, numcxx::full_extent);
  auto wrong_src = b(numcxx::full_extent, numcxx::full_extent);
  EXPECT_THROW(dst = wrong_src, std::invalid_argument);
  EXPECT_EQ(a(0, 0), 1.0);
  EXPECT_EQ(a(1, 2), 6.0);

  numcxx::dvec x = {1, 2, 3, 4};
  numcxx::dvec y = {10, 20, 30};
  auto mask_dst = x[x > 2];
  auto wrong_mask = y[y > 20];
  EXPECT_THROW(mask_dst = wrong_mask, std::invalid_argument);
  EXPECT_EQ(x(2), 3.0);
  EXPECT_EQ(x(3), 4.0);
}

TEST(ViewAssignmentTest, DirectReversedViewAssignmentReadsOriginalSource) {
  numcxx::dvec a = {1, 2, 3, 4};
  auto dst = a[numcxx::uvec{1, 2}];
  auto reversed = dst(numcxx::slice{{}, {}, -1});
  dst = reversed;

  const double expected[] = {1, 3, 2, 4};
  for (numcxx::size_type i = 0; i < a.size(); ++i)
    EXPECT_EQ(a(i), expected[i]);
}

TEST(ViewAssignmentTest, AliasedLazyExpressionIsSafeAfterExplicitEvaluation) {
  numcxx::dvec a = {1, 2, 3, 4};
  auto dst = a[numcxx::uvec{1, 2}];
  auto reversed = dst(numcxx::slice{{}, {}, -1});

  dst = (dst + 2.0 * reversed).eval();

  const double expected[] = {1, 8, 7, 4};
  for (numcxx::size_type i = 0; i < a.size(); ++i)
    EXPECT_EQ(a(i), expected[i]);
}

TEST(ViewAssignmentTest, SameIndexAliasedExpressionIsSafeWithoutEvaluation) {
  numcxx::dvec a = {1, 2, 3, 4};
  auto view = a[numcxx::uvec{1, 2}];

  view = 2.0 * view + 1.0;

  const double expected[] = {1, 5, 7, 4};
  for (numcxx::size_type i = 0; i < a.size(); ++i)
    EXPECT_EQ(a(i), expected[i]);
}

TEST(ViewAssignmentTest, RepeatedIndirectDestinationFollowsLogicalOrder) {
  numcxx::dvec a = {1, 2, 3};
  auto view = a[numcxx::uvec{0, 0}];

  view = 5.0;
  EXPECT_EQ(a(0), 5.0);

  view += 1.0;
  EXPECT_EQ(a(0), 7.0);
  EXPECT_EQ(a(1), 2.0);
}

TEST(ViewAssignmentTest, IndirectViewSelfAssignmentPreservesValues) {
  numcxx::imat a = {{1, 2, 3}, {4, 5, 6}};
  auto view = a(numcxx::full_extent, numcxx::uvec{2, 0});
  auto& alias = view;

  view = alias;

  EXPECT_EQ(a(0, 0), 1);
  EXPECT_EQ(a(0, 2), 3);
  EXPECT_EQ(a(1, 0), 4);
  EXPECT_EQ(a(1, 2), 6);
  EXPECT_EQ(a(1, 1), 5);
}

TEST(ViewAssignmentTest, MaskViewMoveSyntaxAssignmentWritesThroughInsteadOfRebinding) {
  numcxx::dvec x = {1, 2, 3, 4};
  numcxx::dvec y = {10, 20, 30, 40};
  auto dst = x[x > 2.0];  // values [3, 4]
  auto src = y[y > 20.0]; // values [30, 40]

  dst = std::move(src);

  EXPECT_EQ(x(0), 1.0);
  EXPECT_EQ(x(1), 2.0);
  EXPECT_EQ(x(2), 30.0);
  EXPECT_EQ(x(3), 40.0);
  EXPECT_EQ(y(2), 30.0);
  EXPECT_EQ(src(0), 30.0);

  dst(0) = 99.0;
  EXPECT_EQ(x(2), 99.0);
  EXPECT_EQ(y(2), 30.0);
}

TEST(ViewAssignmentTest, MaskViewSelfAssignmentPreservesValues) {
  numcxx::dvec v = {1, 2, 3, 4};
  auto view = v[v > 2.0]; // values [3, 4]
  auto& alias = view;

  view = alias;

  EXPECT_EQ(v(0), 1.0);
  EXPECT_EQ(v(1), 2.0);
  EXPECT_EQ(v(2), 3.0);
  EXPECT_EQ(v(3), 4.0);
}

TEST(ViewAssignmentTest, OverlappingMaskAssignmentsReadOriginalSource) {
  numcxx::dvec v = {1, 2, 3, 4, 5, 6};
  auto dst = v[v <= 4.0]; // original positions [0, 1, 2, 3] -> [1, 2, 3, 4]
  auto src = v[v > 2.0];  // original positions [2, 3, 4, 5] -> [3, 4, 5, 6]

  dst = src;

  const double expected[] = {3, 4, 5, 6, 5, 6};
  for (numcxx::size_type i = 0; i < v.size(); ++i)
    EXPECT_EQ(v(i), expected[i]);
}

TEST(NdarrayAssignmentTest, ReversedViewRhsReadsOriginalSource) {
  numcxx::dvec a = {1, 2, 3, 4};
  auto reversed = a(numcxx::slice{{}, {}, -1});

  a = reversed;

  const double expected[] = {4, 3, 2, 1};
  for (numcxx::size_type i = 0; i < a.size(); ++i)
    EXPECT_EQ(a(i), expected[i]);
}

TEST(NdarrayAssignmentTest, PermutedIndirectViewRhsReadsOriginalSource) {
  numcxx::dvec a = {1, 2, 3, 4};
  auto permuted = a[numcxx::uvec{1, 0, 3, 2}];

  a = permuted;

  const double expected[] = {2, 1, 4, 3};
  for (numcxx::size_type i = 0; i < a.size(); ++i)
    EXPECT_EQ(a(i), expected[i]);
}

TEST(NdarrayAssignmentTest, AliasedLazyExpressionIsSafeAfterExplicitEvaluation) {
  numcxx::dvec a = {1, 2, 3, 4};
  auto reversed = a(numcxx::slice{{}, {}, -1});

  a = (a + 2.0 * reversed).eval();

  const double expected[] = {9, 8, 7, 6};
  for (numcxx::size_type i = 0; i < a.size(); ++i)
    EXPECT_EQ(a(i), expected[i]);
}

TEST(NdarrayAssignmentTest, CompoundAssignmentFromAliasedViewUsesExplicitEvaluation) {
  numcxx::dvec a = {1, 2, 3, 4};
  auto reversed = a(numcxx::slice{{}, {}, -1});

  a += reversed.eval();

  for (numcxx::size_type i = 0; i < a.size(); ++i)
    EXPECT_EQ(a(i), 5.0);
}

TEST(NdarrayAssignmentTest, AssignsFromViewAcrossLayoutAndElementType) {
  using other_layout = std::conditional_t<std::same_as<numcxx::default_layout, numcxx::layout_left>,
                                          numcxx::layout_right, numcxx::layout_left>;
  using source_type = numcxx::ndarray<int, numcxx::dextents<2>, other_layout>;

  source_type source(2, 3);
  for (numcxx::size_type i = 0; i < 2; ++i)
    for (numcxx::size_type j = 0; j < 3; ++j)
      source(i, j) = static_cast<int>(10 * i + j);

  auto view = source(numcxx::full_extent, numcxx::full_extent);
  numcxx::dmat target(2, 3);
  target = view;

  for (numcxx::size_type i = 0; i < 2; ++i)
    for (numcxx::size_type j = 0; j < 3; ++j)
      EXPECT_EQ(target(i, j), static_cast<double>(10 * i + j));

  target(0, 0) = 99.0;
  EXPECT_EQ(source(0, 0), 0);
}

TEST(NdarrayAssignmentTest, AssignsFromMaskViewWithoutAliasingSource) {
  numcxx::dvec source = {1, 2, 3, 4, 5};
  auto selected = source[source > 3];
  numcxx::dvec target(2);

  target = selected;

  ASSERT_EQ(target.size(), 2);
  EXPECT_EQ(target(0), 4);
  EXPECT_EQ(target(1), 5);
  target(0) = 0;
  EXPECT_EQ(source(3), 4);
}

TEST(NdarrayAssignmentTest, StaticArrayReversedViewRhsReadsOriginalSource) {
  numcxx::ivec3 a = {1, 2, 3};
  auto reversed = a(numcxx::slice{{}, {}, -1});

  a = reversed;

  EXPECT_EQ(a(0), 3);
  EXPECT_EQ(a(1), 2);
  EXPECT_EQ(a(2), 1);
}

TEST(NdarrayAssignmentTest, ViewRhsShapeMismatchLeavesDestinationUnchanged) {
  numcxx::dvec target = {1, 2, 3};
  numcxx::dvec source = {10, 20, 30, 40, 50};
  auto wrong_shape = source(numcxx::slice{0, 4});

  EXPECT_THROW(target = wrong_shape, std::invalid_argument);

  EXPECT_EQ(target(0), 1);
  EXPECT_EQ(target(1), 2);
  EXPECT_EQ(target(2), 3);
}

TEST(NdarrayOwnershipTest, SwapExchangesShapeAndContents) {
  numcxx::dvec a = {1, 2};
  numcxx::dvec b = {3, 4, 5};

  a.swap(b);

  ASSERT_EQ(a.size(), 3);
  ASSERT_EQ(b.size(), 2);
  EXPECT_EQ(a(0), 3);
  EXPECT_EQ(a(1), 4);
  EXPECT_EQ(a(2), 5);
  EXPECT_EQ(b(0), 1);
  EXPECT_EQ(b(1), 2);
}
