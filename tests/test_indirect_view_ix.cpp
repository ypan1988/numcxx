#include "numcxx.h"
#include <gtest/gtest.h>

using namespace numcxx;

template <class View>
concept HasToMdspan = requires(View& view) { view.to_mdspan(); };

TEST(IndirectViewIxTest, BasicAxis1Selection) {
  imat a = {{1, 2, 3}, {4, 5, 6}};
  auto cols = a[indirect(full_extent, uvec{0, 2})];
  EXPECT_EQ(cols.rank(), 2);
  EXPECT_EQ(cols.extent(0), 2);
  EXPECT_EQ(cols.extent(1), 2);
  EXPECT_EQ(cols(0, 0), 1);
  EXPECT_EQ(cols(0, 1), 3);
  EXPECT_EQ(cols(1, 0), 4);
  EXPECT_EQ(cols(1, 1), 6);
}

TEST(IndirectViewIxTest, MultipleAxesUseOuterIndexing) {
  imat a = {{0, 1, 2, 3, 4}, {10, 11, 12, 13, 14}, {20, 21, 22, 23, 24}, {30, 31, 32, 33, 34}};
  uvec rows = {3, 1};
  uvec cols = {4, 0, 2};

  auto selected = a(rows, cols);
  EXPECT_EQ(selected.rank(), 2);
  EXPECT_EQ(selected.extent(0), 2);
  EXPECT_EQ(selected.extent(1), 3);
  EXPECT_EQ(selected(0, 0), 34);
  EXPECT_EQ(selected(0, 1), 30);
  EXPECT_EQ(selected(0, 2), 32);
  EXPECT_EQ(selected(1, 0), 14);
  EXPECT_EQ(selected(1, 1), 10);
  EXPECT_EQ(selected(1, 2), 12);
  EXPECT_EQ(selected.flat_unchecked(0), 34);
  EXPECT_EQ((selected + 1).flat_unchecked(0), 35);
  auto packaged = a[indirect(rows, cols)];
  static_assert(std::is_same_v<decltype(packaged), decltype(selected)>);
  EXPECT_EQ(packaged(0, 0), 34);
  EXPECT_EQ(packaged(1, 2), 12);

  selected(1, 2) = 120;
  EXPECT_EQ(a(1, 2), 120);

  ndarray<int, dextents<2>, layout_left> column_major(2, 3);
  for (size_type i = 0; i < 2; ++i)
    for (size_type j = 0; j < 3; ++j)
      column_major(i, j) = static_cast<int>(10 * i + j);
  auto selected_column_major = column_major(uvec{1, 0}, uvec{2, 0});
  EXPECT_EQ(selected_column_major(0, 0), 12);
  EXPECT_EQ(selected_column_major(1, 1), 0);
  EXPECT_EQ(selected_column_major.flat_unchecked(0), 12);
  EXPECT_EQ(selected_column_major.flat_unchecked(3), 0);
}

TEST(IndirectViewIxTest, AllAxesAndEmptyAndRepeatedIndices) {
  ndarray<int, dextents<3>> cube(2, 3, 4);
  for (size_type i = 0; i < 2; ++i)
    for (size_type j = 0; j < 3; ++j)
      for (size_type k = 0; k < 4; ++k)
        cube(i, j, k) = static_cast<int>(100 * i + 10 * j + k);

  auto all_axes = cube(uvec{1, 0}, uvec{2, 0}, uvec{3, 1});
  EXPECT_EQ(all_axes.extent(0), 2);
  EXPECT_EQ(all_axes.extent(1), 2);
  EXPECT_EQ(all_axes.extent(2), 2);
  EXPECT_EQ(all_axes(0, 0, 0), 123);
  EXPECT_EQ(all_axes(1, 1, 1), 1);

  auto repeated = cube(uvec{1, 1}, full_extent, uvec{2, 2});
  EXPECT_EQ(repeated.extent(0), 2);
  EXPECT_EQ(repeated.extent(2), 2);
  EXPECT_EQ(repeated(0, 1, 0), repeated(1, 1, 1));

  auto empty = cube(uvec{}, full_extent, full_extent);
  EXPECT_EQ(empty.extent(0), 0);
  EXPECT_EQ(empty.size(), 0);
}

TEST(IndirectViewIxTest, NestedIndirectSelectionsComposeAndPreserveParents) {
  imat a(10, 10);
  for (size_type i = 0; i < 10; ++i)
    for (size_type j = 0; j < 10; ++j)
      a(i, j) = static_cast<int>(10 * i + j);

  auto rows = a(uvec{3, 5, 8});
  auto rows_and_cols = rows(full_extent, uvec{2, 5, 7});
  auto refined = rows_and_cols(uvec{1, 2}, full_extent);

  EXPECT_EQ(rows(0, 0), 30);
  EXPECT_EQ(rows_and_cols(0, 0), 32);
  EXPECT_EQ(rows_and_cols(2, 2), 87);
  EXPECT_EQ(refined.extent(0), 2);
  EXPECT_EQ(refined.extent(1), 3);
  EXPECT_EQ(refined(0, 0), 52);
  EXPECT_EQ(refined(0, 1), 55);
  EXPECT_EQ(refined(1, 2), 87);
  auto packaged_refined = rows_and_cols[indirect(uvec{1, 2})];
  EXPECT_EQ(packaged_refined(0, 0), 52);
  EXPECT_EQ(packaged_refined(1, 2), 87);

  auto selected_row = rows_and_cols(1, uvec{0, 2});
  EXPECT_EQ(selected_row.rank(), 1);
  EXPECT_EQ(selected_row(0), 52);
  EXPECT_EQ(selected_row(1), 57);
  selected_row(1) = 570;
  EXPECT_EQ(a(5, 7), 570);
}

TEST(IndirectViewIxTest, RegularSliceComposesAfterIndirectSelection) {
  imat a(3, 7);
  for (size_type i = 0; i < 3; ++i)
    for (size_type j = 0; j < 7; ++j)
      a(i, j) = static_cast<int>(10 * i + j);

  auto selected_rows = a(uvec{2, 0});
  auto sliced = selected_rows(full_extent, slice(1, 7, 2));
  EXPECT_EQ(sliced.extent(0), 2);
  EXPECT_EQ(sliced.extent(1), 3);
  EXPECT_EQ(sliced(0, 0), 21);
  EXPECT_EQ(sliced(0, 2), 25);
  EXPECT_EQ(sliced(1, 1), 3);

  auto reversed = a(full_extent, slice({}, {}, -1));
  auto indirect_rows = reversed(uvec{2, 0}, full_extent);
  auto nested_slice = indirect_rows(full_extent, slice(0, 2));
  EXPECT_EQ(nested_slice(0, 0), 26);
  EXPECT_EQ(nested_slice(0, 1), 25);
  EXPECT_EQ(nested_slice(1, 0), 6);
  EXPECT_EQ(nested_slice(1, 1), 5);
}

TEST(IndirectViewIxTest, MixedScalarAndDiscrete) {
  imat a = {{1, 2, 3}, {4, 5, 6}};
  auto col0 = a[indirect(0, uvec{0, 2})]; // Result shape should be (2,)
  EXPECT_EQ(col0.rank(), 1);
  EXPECT_EQ(col0.extent(0), 2);
  EXPECT_EQ(col0(0), 1);
  EXPECT_EQ(col0(1), 3);

  auto col1 = a[indirect(1, uvec{1, 2})];
  EXPECT_EQ(col1.rank(), 1);
  EXPECT_EQ(col1.extent(0), 2);
  EXPECT_EQ(col1(0), 5);
  EXPECT_EQ(col1(1), 6);
}

TEST(IndirectViewIxTest, NegativeStepSliceBeforeDiscrete) {
  imat a = {{1, 2, 3}, {4, 5, 6}};
  auto reversed = a(full_extent, slice({}, {}, -1));           // Reversed columns: [[3, 2, 1], [6, 5, 4]]
  auto selected = reversed[indirect(full_extent, uvec{0, 1})]; // Columns 0, 1 of reversed view -> original columns 2, 1
  EXPECT_EQ(selected.extent(0), 2);
  EXPECT_EQ(selected.extent(1), 2);
  EXPECT_FALSE(selected.has_reversed_dim());
  EXPECT_FALSE(selected.reverse_dims()[0]);
  EXPECT_FALSE(selected.reverse_dims()[1]);
  EXPECT_EQ(selected(0, 0), 3);
  EXPECT_EQ(selected(0, 1), 2);
  EXPECT_EQ(selected(1, 0), 6);
  EXPECT_EQ(selected(1, 1), 5);
  for (size_type i = 0; i < selected.size(); ++i) {
    const auto coordinates = unravel_index<default_layout>(i, selected.extents());
    EXPECT_EQ(selected.flat_unchecked(i), selected(coordinates[0], coordinates[1]));
  }
}

TEST(IndirectViewIxTest, PaddingTailWithFullExtent) {
  ndarray<int, dextents<3>> cube(2, 3, 4);
  int counter = 0;
  for (size_type i = 0; i < 2; ++i)
    for (size_type j = 0; j < 3; ++j)
      for (size_type k = 0; k < 4; ++k)
        cube(i, j, k) = counter++;

  auto v = cube[indirect(uvec{0, 1})]; // Equivalent to cube[indirect(uvec{0, 1}, full_extent, full_extent)]
  EXPECT_EQ(v.rank(), 3);
  EXPECT_EQ(v.extent(0), 2);
  EXPECT_EQ(v.extent(1), 3);
  EXPECT_EQ(v.extent(2), 4);
  EXPECT_EQ(v(0, 1, 2), cube(0, 1, 2));
  EXPECT_EQ(v(1, 2, 3), cube(1, 2, 3));
}

TEST(IndirectViewIxTest, WriteThrough) {
  imat a = {{1, 2, 3}, {4, 5, 6}};
  auto cols = a[indirect(full_extent, uvec{0, 2})];
  cols(0, 0) = 100;
  cols(1, 1) = 600;
  EXPECT_EQ(a(0, 0), 100);
  EXPECT_EQ(a(1, 2), 600);

  auto row1 = a[indirect(1, uvec{0, 1})];
  row1(0) = 400;
  EXPECT_EQ(a(1, 0), 400);
}

TEST(IndirectViewIxTest, 1DArraySelection) {
  ivec v = {10, 20, 30, 40, 50};
  auto sub = v[indirect(uvec{1, 3})];
  EXPECT_EQ(sub.rank(), 1);
  EXPECT_EQ(sub.size(), 2);
  EXPECT_EQ(sub(0), 20);
  EXPECT_EQ(sub(1), 40);
  sub(0) = 222;
  EXPECT_EQ(v(1), 222);
}

TEST(IndirectViewIxTest, 3DMixedScalarDiscreteAndSlice) {
  ndarray<int, dextents<3>> cube(2, 4, 5);
  for (size_type i = 0; i < 2; ++i)
    for (size_type j = 0; j < 4; ++j)
      for (size_type k = 0; k < 5; ++k)
        cube(i, j, k) = static_cast<int>(i * 100 + j * 10 + k);

  auto sub = cube[indirect(1, uvec{0, 2}, slice(1, 4))];
  EXPECT_EQ(sub.rank(), 2);
  EXPECT_EQ(sub.extent(0), 2);
  EXPECT_EQ(sub.extent(1), 3);

  EXPECT_EQ(sub(0, 0), 101);
  EXPECT_EQ(sub(0, 1), 102);
  EXPECT_EQ(sub(0, 2), 103);
  EXPECT_EQ(sub(1, 0), 121);
  EXPECT_EQ(sub(1, 1), 122);
  EXPECT_EQ(sub(1, 2), 123);

  // Write-through
  sub(1, 2) = 999;
  EXPECT_EQ(cube(1, 2, 3), 999);
}

TEST(IndirectViewIxTest, UvecContainers) {
  imat a = {{1, 2, 3}, {4, 5, 6}};
  uvec ind = {0, 2};
  auto cols = a[indirect(full_extent, ind)];
  EXPECT_EQ(cols(0, 0), 1);
  EXPECT_EQ(cols(0, 1), 3);

  uvec ind_arr(2);
  ind_arr[0] = 0;
  ind_arr[1] = 2;
  auto cols2 = a[indirect(full_extent, ind_arr)];
  EXPECT_EQ(cols2(0, 0), 1);
  EXPECT_EQ(cols2(0, 1), 3);
}

TEST(IndirectViewIxTest, ConstArrayAndViews) {
  const imat a = {{1, 2, 3}, {4, 5, 6}};
  auto cols = a[indirect(full_extent, uvec{1, 2})];
  EXPECT_EQ(cols(0, 0), 2);
  EXPECT_EQ(cols(1, 1), 6);
  static_assert(std::is_same_v<decltype(cols(0, 0)), const index_type&>);
}

TEST(IndirectViewIxTest, ExpressionAndScalarAssignment) {
  imat a = {{1, 2, 3}, {4, 5, 6}};
  auto cols = a[indirect(full_extent, uvec{0, 2})];
  cols = 0;
  EXPECT_EQ(a(0, 0), 0);
  EXPECT_EQ(a(0, 1), 2);
  EXPECT_EQ(a(0, 2), 0);
  EXPECT_EQ(a(1, 0), 0);
  EXPECT_EQ(a(1, 1), 5);
  EXPECT_EQ(a(1, 2), 0);

  imat b = {{10, 20}, {30, 40}};
  cols = b;
  EXPECT_EQ(a(0, 0), 10);
  EXPECT_EQ(a(0, 2), 20);
  EXPECT_EQ(a(1, 0), 30);
  EXPECT_EQ(a(1, 2), 40);
}

TEST(IndirectViewIxTest, RowReversalBeforeColumnDiscrete) {
  imat a = {{1, 2, 3}, {4, 5, 6}, {7, 8, 9}};
  auto reversed_rows = a(slice({}, {}, -1), full_extent); // row 0 is {7,8,9}, row 2 is {1,2,3}
  auto selected = reversed_rows[indirect(full_extent, uvec{0, 2})];
  EXPECT_TRUE(selected.has_reversed_dim());
  EXPECT_TRUE(selected.reverse_dims()[0]);
  EXPECT_FALSE(selected.reverse_dims()[1]);
  EXPECT_EQ(selected(0, 0), 7);
  EXPECT_EQ(selected(0, 1), 9);
  EXPECT_EQ(selected(1, 0), 4);
  EXPECT_EQ(selected(1, 1), 6);
  EXPECT_EQ(selected(2, 0), 1);
  EXPECT_EQ(selected(2, 1), 3);
  for (size_type i = 0; i < selected.size(); ++i) {
    const auto coordinates = unravel_index<default_layout>(i, selected.extents());
    EXPECT_EQ(selected.flat_unchecked(i), selected(coordinates[0], coordinates[1]));
  }
}

TEST(IndirectViewIxTest, ParenAndBracketEquivalence) {
  imat a = {{1, 2, 3}, {4, 5, 6}};

  // 1. Direct parentheses (Overload C)
  auto v1 = a(full_extent, uvec{0, 2});

  // 2. Bracket indirect wrapper
  auto v2 = a[indirect(full_extent, uvec{0, 2})];

  // 3. Types must be identical
  static_assert(std::is_same_v<decltype(v1), decltype(v2)>, "operator() and operator[] must return the same type");

  // 4. Values must be identical
  EXPECT_EQ(v1.extent(0), 2);
  EXPECT_EQ(v1.extent(1), 2);
  EXPECT_EQ(v1(0, 0), 1);
  EXPECT_EQ(v1(0, 1), 3);
  EXPECT_EQ(v1(1, 0), 4);
  EXPECT_EQ(v1(1, 1), 6);

  EXPECT_EQ(v2(0, 0), v1(0, 0));
  EXPECT_EQ(v2(0, 1), v1(0, 1));
  EXPECT_EQ(v2(1, 0), v1(1, 0));
  EXPECT_EQ(v2(1, 1), v1(1, 1));
}

TEST(IndirectViewIxTest, ParenAndBracketEquivalenceMixedScalar) {
  ndarray<int, dextents<3>> cube(2, 4, 5);
  for (size_type i = 0; i < 2; ++i)
    for (size_type j = 0; j < 4; ++j)
      for (size_type k = 0; k < 5; ++k)
        cube(i, j, k) = static_cast<int>(i * 100 + j * 10 + k);

  // Scalar + discrete + slice mix
  auto v1 = cube(1, uvec{0, 2}, slice(1, 4));
  auto v2 = cube[indirect(1, uvec{0, 2}, slice(1, 4))];

  static_assert(std::is_same_v<decltype(v1), decltype(v2)>);
  EXPECT_EQ(v1.extent(0), 2);
  EXPECT_EQ(v1.extent(1), 3);
  EXPECT_EQ(v1(0, 0), 101);
  EXPECT_EQ(v1(1, 2), 123);
  EXPECT_EQ(v2(0, 0), v1(0, 0));
  EXPECT_EQ(v2(1, 2), v1(1, 2));

  // Write-through equivalence
  v1(1, 2) = 999;
  EXPECT_EQ(cube(1, 2, 3), 999);
}

TEST(IndirectViewIxTest, ParenAndBracketEquivalencePairSlice) {
  ndarray<int, dextents<3>> cube(2, 4, 5);
  for (size_type i = 0; i < 2; ++i)
    for (size_type j = 0; j < 4; ++j)
      for (size_type k = 0; k < 5; ++k)
        cube(i, j, k) = static_cast<int>(i * 100 + j * 10 + k);

  // std::pair + discrete + full_extent mix
  auto v1 = cube(std::pair{0, 2}, uvec{1, 3}, full_extent);
  auto v2 = cube[indirect(std::pair{0, 2}, uvec{1, 3}, full_extent)];

  static_assert(std::is_same_v<decltype(v1), decltype(v2)>);
  EXPECT_EQ(v1.extent(0), 2);
  EXPECT_EQ(v1.extent(1), 2);
  EXPECT_EQ(v1.extent(2), 5);
  EXPECT_EQ(v1(0, 0, 0), v2(0, 0, 0));
  EXPECT_EQ(v1(1, 1, 4), v2(1, 1, 4));
}

TEST(IndirectViewIxTest, ParenAndBracketEquivalenceWriteThrough) {
  imat a = {{1, 2, 3}, {4, 5, 6}};

  auto v1 = a(full_extent, uvec{0, 2});
  v1(0, 0) = 100;
  EXPECT_EQ(a(0, 0), 100);

  auto v2 = a[indirect(full_extent, uvec{0, 2})];
  v2(1, 1) = 600;
  EXPECT_EQ(a(1, 2), 600);
}

TEST(IndirectViewIxTest, ParenAndBracketEquivalenceConst) {
  const imat a = {{1, 2, 3}, {4, 5, 6}};

  auto v1 = a(full_extent, uvec{0, 2});
  auto v2 = a[indirect(full_extent, uvec{0, 2})];

  static_assert(std::is_same_v<decltype(v1), decltype(v2)>);
  static_assert(std::is_const_v<std::remove_reference_t<decltype(v1(0, 0))>>);

  EXPECT_EQ(v1(0, 0), v2(0, 0));
  EXPECT_EQ(v1(1, 1), v2(1, 1));
}

TEST(IndirectViewIxTest, StructuralConsistencyAndReversalState) {
  imat a = {{1, 2, 3}, {4, 5, 6}};

  auto v = a(full_extent, uvec{0, 2});
  static_assert(std::is_same_v<decltype(v), indirect_view<index_type, dextents<2>, default_layout>>);
  static_assert(std::is_same_v<typename decltype(v)::element_type, index_type>);
  static_assert(std::is_same_v<typename decltype(v)::value_type, index_type>);
  static_assert(std::is_same_v<typename decltype(v)::extents_type, dextents<2>>);
  static_assert(std::is_same_v<typename decltype(v)::layout_type, default_layout>);
  static_assert(decltype(v)::rank() == 2);
  EXPECT_FALSE(v.has_reversed_dim());
  EXPECT_FALSE(v.reverse_dims()[0]);
  EXPECT_FALSE(v.reverse_dims()[1]);

  auto reversed_rows = a(slice({}, {}, -1), full_extent);
  auto v_rev = reversed_rows(full_extent, uvec{0, 2});
  static_assert(std::is_same_v<decltype(v_rev), indirect_view<index_type, dextents<2>, default_layout>>);
  EXPECT_TRUE(v_rev.has_reversed_dim());
  EXPECT_TRUE(v_rev.reverse_dims()[0]);
  EXPECT_FALSE(v_rev.reverse_dims()[1]);
  EXPECT_EQ(v_rev(0, 0), 4);
  EXPECT_EQ(v_rev(0, 1), 6);
  EXPECT_EQ(v_rev(1, 0), 1);
  EXPECT_EQ(v_rev(1, 1), 3);

  auto evaluated = v_rev.eval();
  EXPECT_EQ(evaluated(0, 0), 4);
  EXPECT_EQ(evaluated(0, 1), 6);
  EXPECT_EQ(evaluated(1, 0), 1);
  EXPECT_EQ(evaluated(1, 1), 3);

  const auto& const_v_rev = v_rev;
  EXPECT_EQ(const_v_rev(0, 0), 4);
  EXPECT_EQ(const_v_rev(1, 1), 3);
  EXPECT_EQ((v_rev + 1).flat_unchecked(0), 5);
  v_rev(0, 0) = 40;
  EXPECT_EQ(a(1, 0), 40);
  a(1, 0) = 4;

  static_assert(!HasToMdspan<decltype(v_rev)>);
  const auto mdspan = evaluated.to_mdspan();
  EXPECT_EQ(mdspan(0, 0), 4);
  EXPECT_EQ(mdspan(0, 1), 6);
  EXPECT_EQ(mdspan(1, 0), 1);
  EXPECT_EQ(mdspan(1, 1), 3);

  const auto reversed_cols = a(full_extent, slice({}, {}, -1))(uvec{0, 1}, full_extent);
  const auto reversed_owned = reversed_cols.eval();
  const auto reversed_mdspan = reversed_owned.to_mdspan();
  EXPECT_EQ(reversed_mdspan(0, 0), 3);
  EXPECT_EQ(reversed_mdspan(0, 2), 1);
  EXPECT_EQ(reversed_mdspan(1, 0), 6);
  EXPECT_EQ(reversed_mdspan(1, 2), 4);
}

TEST(IndirectViewIxTest, ChainedScalarIndexingIsBoundsChecked) {
  imat a = {{1, 2, 3}, {4, 5, 6}};
  auto selected = a(full_extent, uvec{0, 2});

  EXPECT_EQ(selected(-2, 1), 3);
  EXPECT_EQ(selected(-1, -1), 6);

  EXPECT_THROW((void)selected(-3, 0), std::out_of_range);
  EXPECT_THROW((void)selected(2, 0), std::out_of_range);
  EXPECT_THROW((void)selected(full_extent, 2), std::out_of_range);
  EXPECT_THROW((void)selected(full_extent, -3), std::out_of_range);

  auto column = selected(full_extent, 1);
  EXPECT_EQ(column(0), 3);
  EXPECT_EQ(column(-1), 6);
  EXPECT_THROW((void)column(2), std::out_of_range);
  EXPECT_THROW((void)column(-3), std::out_of_range);
}
