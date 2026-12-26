#include "numcxx.h"
#include <gtest/gtest.h>

#include <array>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

namespace {
template <class Exception, class Func> std::string error_message(Func&& func) {
  try {
    func();
  } catch (const Exception& e) {
    return e.what();
  }
  ADD_FAILURE() << "Expected exception was not thrown";
  return {};
}
} // namespace

#ifdef NUMCXX_NO_DEBUG
TEST(ErrorHandlingTest, AssertDoesNothingInRelease) {
  // In release mode, assertion should not abort
  NUMCXX_ASSERT(false, "this should not crash in release");
  SUCCEED(); // If we reach here, it's fine
}
#endif

#ifndef NUMCXX_NO_EXCEPTIONS
TEST(ErrorHandlingTest, ThrowThrowsException) {
  EXPECT_THROW(NUMCXX_THROW(std::runtime_error, "test error"), std::runtime_error);
}
#endif

TEST(ErrorHandlingTest, InvalidSliceStepThrows) {
  numcxx::dvec a = {1, 2, 3, 4, 5};
  EXPECT_THROW((void)a(numcxx::slice{{}, {}, 0}), std::invalid_argument);

  auto view = a(numcxx::slice{0, 4});
  EXPECT_THROW((void)view(numcxx::slice{{}, {}, 0}), std::invalid_argument);

  numcxx::dmat m(2, 3);
  auto indirect = m[numcxx::indirect(numcxx::full_extent, numcxx::uvec{0, 1})];
  EXPECT_THROW((void)indirect(numcxx::slice{{}, {}, 0}, numcxx::full_extent), std::invalid_argument);
}

TEST(ErrorHandlingTest, InvalidPairRangesThrow) {
  numcxx::dmat a(2, 3);
  EXPECT_THROW((void)a(std::pair{-1, 2}, numcxx::full_extent), std::invalid_argument);
  EXPECT_THROW((void)a(numcxx::full_extent, std::pair{2, 1}), std::invalid_argument);
  EXPECT_THROW((void)a(numcxx::full_extent, std::pair{0, 4}), std::invalid_argument);

  auto indirect = a[numcxx::indirect(numcxx::full_extent, numcxx::uvec{0, 1})];
  EXPECT_THROW((void)indirect(std::pair{1, 0}, numcxx::full_extent), std::invalid_argument);
  EXPECT_THROW((void)indirect(numcxx::full_extent, std::pair{-1, 2}), std::invalid_argument);
}

TEST(ErrorHandlingTest, MaskSizeMismatchThrows) {
  numcxx::dvec a = {1, 2, 3, 4, 5};
  // The lazy expression references its source view, so keep that view alive.
  auto wrong_source = a(numcxx::slice{0, 3});
  auto wrong = wrong_source > 2.0;
  EXPECT_THROW((void)a[wrong], std::invalid_argument);

  auto view = a(numcxx::slice{0, 4});
  EXPECT_THROW((void)view[wrong], std::invalid_argument);
}

TEST(ErrorHandlingTest, IndirectIndexOutOfRangeThrows) {
  numcxx::dvec a = {1, 2, 3};
  EXPECT_THROW((void)a[numcxx::uvec{3}], std::out_of_range);

  auto indirect = a[numcxx::uvec{0, 2}];
  EXPECT_THROW((void)indirect[numcxx::uvec{2}], std::out_of_range);
}

TEST(ErrorHandlingTest, InvalidNativeSelectorsThrow) {
  using extent_selector = numcxx::extent_slice<numcxx::size_type, numcxx::size_type, numcxx::size_type>;
  using range_selector = numcxx::range_slice<numcxx::size_type, numcxx::size_type, numcxx::size_type>;
  numcxx::dvec a = {0, 1, 2, 3, 4};

  EXPECT_THROW((void)a(extent_selector{0, 2, 0}), std::invalid_argument);
  EXPECT_THROW((void)a(extent_selector{0, 4, 2}), std::invalid_argument);
  EXPECT_THROW((void)a(range_selector{3, 2, 1}), std::invalid_argument);
  EXPECT_THROW((void)a(range_selector{0, 3, 0}), std::invalid_argument);
  EXPECT_THROW((void)a(range_selector{0, 6, 1}), std::invalid_argument);
  EXPECT_THROW((void)a(std::array<int, 2>{0, 6}), std::invalid_argument);

  auto reversed = a(numcxx::slice{{}, {}, -1});
  EXPECT_THROW((void)reversed(extent_selector{0, 4, 2}), std::invalid_argument);
}

TEST(ErrorHandlingTest, NumPyStyleIndexAndSliceMessages) {
  numcxx::dvec a = {1, 2, 3};

  EXPECT_EQ(error_message<std::out_of_range>([&] { (void)a.flat(a.size()); }), "index 3 is out of bounds for size 3");
  EXPECT_EQ(error_message<std::out_of_range>([&] { (void)a(3); }), "index 3 is out of bounds for axis 0 with size 3");
  EXPECT_EQ(error_message<std::out_of_range>([&] { (void)a[numcxx::uvec{3}]; }),
            "index 3 is out of bounds for axis 0 with size 3");
  EXPECT_EQ(error_message<std::invalid_argument>([&] { (void)a(numcxx::slice{{}, {}, 0}); }),
            "slice step cannot be zero");

  numcxx::dmat m(2, 3);
  EXPECT_EQ(error_message<std::out_of_range>([&] { (void)m(0, 3); }),
            "index 3 is out of bounds for axis 1 with size 3");
  EXPECT_EQ(error_message<std::out_of_range>([&] { (void)m(2, numcxx::full_extent); }),
            "index 2 is out of bounds for axis 0 with size 2");
  EXPECT_EQ(error_message<std::out_of_range>([&] { (void)m(numcxx::uvec{0}, numcxx::uvec{3}); }),
            "index 3 is out of bounds for axis 1 with size 3");
}

TEST(ErrorHandlingTest, NumPyStyleShapeAndMaskMessages) {
  numcxx::dmat lhs(2, 2);
  numcxx::dmat rhs(3, 3);

  EXPECT_EQ(error_message<std::invalid_argument>([&] { (void)(lhs + rhs); }),
            "operands could not be broadcast together with shapes (2,2) (3,3)");
  EXPECT_EQ(error_message<std::invalid_argument>([&] { lhs = rhs + rhs; }),
            "could not broadcast input array from shape (3,3) into shape (2,2)");

  numcxx::dvec short_vector(2);
  EXPECT_EQ(error_message<std::invalid_argument>([&] { (void)(short_vector + rhs); }),
            "operands could not be broadcast together with shapes (2,) (3,3)");
  EXPECT_EQ(error_message<std::invalid_argument>([&] { short_vector = rhs + rhs; }),
            "could not broadcast input array from shape (3,3) into shape (2,)");

  numcxx::dvec values = {1, 2, 3};
  auto short_view = values(numcxx::slice{0, 2});
  auto short_mask = short_view > 1;
  EXPECT_EQ(error_message<std::invalid_argument>([&] { (void)values[short_mask]; }),
            "boolean index did not match indexed array: size is 3 but corresponding boolean size is 2");
}

TEST(ErrorHandlingTest, NumPyStyleNegativeDimensionAndEmptyReductionMessages) {
  EXPECT_EQ(error_message<std::invalid_argument>([] {
              numcxx::dvec v(-1);
              (void)v;
            }),
            "negative dimensions are not allowed");

  using mixed = numcxx::ndarray<int, numcxx::extents<2, std::dynamic_extent>>;
  EXPECT_EQ(error_message<std::invalid_argument>([] {
              mixed m(2, -1);
              (void)m;
            }),
            "negative dimensions are not allowed");

  numcxx::dvec empty;
  EXPECT_EQ(error_message<std::runtime_error>([&] { (void)empty.mean(); }), "cannot compute mean of an empty array");
  EXPECT_EQ(error_message<std::runtime_error>([&] { (void)empty.argmin(); }),
            "attempt to get argmin of an empty array");
}
