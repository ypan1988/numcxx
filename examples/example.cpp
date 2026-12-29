#include <numcxx.h>
#include <iostream>

namespace nc = numcxx;

int main() {
  nc::dmat A = {{1, 2, 3}, {4, 5, 6}};

  auto row = A(1, nc::full_extent); // non-owning row view; shape (3)
  row += 10.0;                       // modifies the second row of A as well

  nc::dmat B = A + 1.0; // element-wise; result owns its storage
  nc::dmat reversed = A(nc::slice{{}, {}, -1}, nc::full_extent); // owning reversed copy
  nc::dvec selected = A[A > 10.0]; // owning copy of selected values

  std::cout << B(1, 2) << '\n'; // 17
}
