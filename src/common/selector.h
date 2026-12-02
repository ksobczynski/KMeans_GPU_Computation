#pragma once
#include <stdexcept>
#include <type_traits>
#include <utility>

template <typename F, int... Is>
bool select_impl(int d, F &&f, std::integer_sequence<int, Is...>) {
  return ((d == Is + 1 && (f(std::integral_constant<int, Is + 1>{}), true)) ||
          ...);
}

template <int MaxD, typename F> void select_d(int d, F &&f) {
  if (!select_impl(d, f, std::make_integer_sequence<int, MaxD>{}))
    throw std::runtime_error("Unsuported dimension");
}
