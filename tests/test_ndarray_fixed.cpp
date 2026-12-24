
#include "numcxx.h"
#include <gtest/gtest.h>

TEST(NdarrayFixedTest, VecFixedBasic) {
  numcxx::ivec3 v; // fixed size 3
  EXPECT_EQ(v.size(), 3);

  v(0) = 1;
  v(1) = 2;
  v(2) = 3;

  EXPECT_EQ(v(0), 1);
  EXPECT_EQ(v(1), 2);
  EXPECT_EQ(v(2), 3);
}

TEST(NdarrayFixedTest, MatFixedBasic) {
  numcxx::dmat22 m; // 2x2 static
  EXPECT_EQ(m.extent(0), 2);
  EXPECT_EQ(m.extent(1), 2);
  EXPECT_EQ(m.size(), 4);

  m(0, 0) = 1.0;
  m(0, 1) = 2.0;
  m(1, 0) = 3.0;
  m(1, 1) = 4.0;

  EXPECT_DOUBLE_EQ(m(0, 0), 1.0);
  EXPECT_DOUBLE_EQ(m(0, 1), 2.0);
  EXPECT_DOUBLE_EQ(m(1, 0), 3.0);
  EXPECT_DOUBLE_EQ(m(1, 1), 4.0);
}

TEST(NdarrayFixedTest, CubeFixedBasic) {
  numcxx::fcube222 c; // 2x2x2 static cube
  EXPECT_EQ(c.extent(0), 2);
  EXPECT_EQ(c.extent(1), 2);
  EXPECT_EQ(c.extent(2), 2);
  EXPECT_EQ(c.size(), 8);

  c(0, 0, 0) = 1.5f;
  c(1, 1, 1) = 3.0f;

  EXPECT_FLOAT_EQ(c(0, 0, 0), 1.5f);
  EXPECT_FLOAT_EQ(c(1, 1, 1), 3.0f);
}

TEST(NdarrayFixedTest, ViewEvalPreservesStaticExtents) {
  using fixed_vec = numcxx::ndarray<int, numcxx::extents<3>, numcxx::default_layout>;
  fixed_vec v;
  v(0) = 1;
  v(1) = 2;
  v(2) = 3;

  auto view = v(numcxx::full_extent);
  static_assert(std::remove_cvref_t<decltype(view)>::rank_dynamic() == 0);
  auto owned = view.eval();
  static_assert(std::is_same_v<decltype(owned), fixed_vec>);
  EXPECT_EQ(owned(0), 1);
  EXPECT_EQ(owned(1), 2);
  EXPECT_EQ(owned(2), 3);

  owned(1) = 20;
  EXPECT_EQ(v(1), 2);

  const auto& const_view = view;
  auto const_owned = const_view.eval();
  static_assert(std::is_same_v<decltype(const_owned), fixed_vec>);
  EXPECT_EQ(const_owned(1), 2);
}

TEST(NdarrayFixedTest, ViewEvalPreservesMixedStaticExtents) {
  numcxx::dmat22 m = {{1.0, 2.0}, {3.0, 4.0}};
  using selector = numcxx::range_slice<numcxx::size_type, numcxx::size_type, numcxx::size_type>;
  auto view = m(numcxx::full_extent, selector{0, 1, 1});

  using view_type = std::remove_cvref_t<decltype(view)>;
  static_assert(view_type::extents_type::static_extent(0) == 2);
  static_assert(view_type::extents_type::rank_dynamic() == 1);
  auto owned = view.eval();
  using expected_type = numcxx::ndarray<double, view_type::extents_type, numcxx::default_layout>;
  static_assert(std::is_same_v<decltype(owned), expected_type>);
  ASSERT_EQ(owned.rank(), 2);
  EXPECT_EQ(owned.extent(0), 2);
  EXPECT_EQ(owned.extent(1), 1);
  EXPECT_EQ(owned(0, 0), 1.0);
  EXPECT_EQ(owned(1, 0), 3.0);

  owned(0, 0) = 10.0;
  EXPECT_EQ(m(0, 0), 1.0);
}
