// Portable::area_ratio(), Portable::area_ratio_derivative() and
// Portable::WiechertSurfactant evaluated in a device kernel against
// references on the host:
// - ||n*|| = ||det(F) F^-T N|| (Nanson) by deal.II's determinant / invert
// - d||n*||/dF against ||n*|| (I - n (x) n) F^-T and fourth-order central
//   differences of ||det(F) F^-T N||
// - (d^2||n*||/dF^2) : H against fourth-order central differences of
//   ||n*|| (I - n (x) n) F^-T in the direction H
// - Gamma_{n+1}, gamma and d gamma / dS against the kinetics integrated here
//   with many small steps for an area linear in time, the derivative by
//   central differences, also on steps that cross Gamma = 1 and from Gamma_max

#include <deal.II/base/tensor.h>

#include <Kokkos_Core.hpp>

#include <cmath>
#include <random>
#include <string>
#include <vector>

#include "../tests.h"

#include "kernels/portable_surfactant.h"

using namespace dealii;

using DeviceSpace = MemorySpace::Default::kokkos_space;

template <int dim>
Tensor<2, dim>
deformation(const Tensor<2, dim> &grad_u)
{
  Tensor<2, dim> F = grad_u;
  for (unsigned int d = 0; d < dim; ++d)
    F[d][d] += 1.;
  return F;
}

template <int dim>
Tensor<1, dim>
nanson(const Tensor<2, dim> &F, const Tensor<1, dim> &N)
{
  return determinant(F) * transpose(invert(F)) * N;
}

template <int dim>
Tensor<2, dim>
formula_derivative(const Tensor<2, dim> &grad_u, const Tensor<1, dim> &N)
{
  const Tensor<2, dim> F      = deformation(grad_u);
  const Tensor<1, dim> n_star = nanson(F, N);
  const Tensor<1, dim> n      = n_star / n_star.norm();
  return n_star.norm() * (unit_symmetric_tensor<dim>() - outer_product(n, n)) *
         transpose(invert(F));
}

template <int dim>
Tensor<2, dim>
difference_derivative(const Tensor<2, dim> &grad_u, const Tensor<1, dim> &N)
{
  const double   h = 1e-3;
  Tensor<2, dim> result;
  for (unsigned int i = 0; i < dim; ++i)
    for (unsigned int j = 0; j < dim; ++j)
      {
        const auto f = [&](const double t)
        {
          Tensor<2, dim> F = deformation(grad_u);
          F[i][j] += t;
          return nanson(F, N).norm();
        };
        result[i][j] = (-f(2. * h) + 8. * f(h) - 8. * f(-h) + f(-2. * h)) / (12. * h);
      }
  return result;
}

// (d/dt) ||n*|| (I - n (x) n) F^-T at F + t H
template <int dim>
Tensor<2, dim>
difference_second_derivative(const Tensor<2, dim> &grad_u,
                             const Tensor<1, dim> &N,
                             const Tensor<2, dim> &H)
{
  const double h = 1e-3;
  const auto   f = [&](const double t) { return formula_derivative(grad_u + t * H, N); };
  return (-f(2. * h) + 8. * f(h) - 8. * f(-h) + f(-2. * h)) / (12. * h);
}

template <int dim>
void
test_geometry()
{
  deallog << "dim = " << dim << std::endl;

  std::mt19937                           rng(42);
  std::uniform_real_distribution<double> dist(-0.3, 0.3);

  std::vector<Tensor<2, dim>> grads, directions;
  std::vector<Tensor<1, dim>> normals;
  // u = 0 and each coordinate normal, then random
  for (unsigned int d = 0; d < dim; ++d)
    {
      grads.emplace_back();
      Tensor<2, dim> H;
      for (unsigned int i = 0; i < dim; ++i)
        for (unsigned int j = 0; j < dim; ++j)
          H[i][j] = dist(rng);
      directions.push_back(H);
      Tensor<1, dim> N;
      N[d] = (d % 2 == 0) ? 1. : -1.;
      normals.push_back(N);
    }
  for (unsigned int c = 0; c < 20; ++c)
    {
      Tensor<2, dim> G, H;
      Tensor<1, dim> N;
      for (unsigned int i = 0; i < dim; ++i)
        {
          N[i] = dist(rng);
          for (unsigned int j = 0; j < dim; ++j)
            {
              G[i][j] = dist(rng);
              H[i][j] = dist(rng);
            }
        }
      grads.push_back(G);
      directions.push_back(H);
      normals.push_back(N / N.norm());
    }

  const unsigned int                   n = grads.size();
  Kokkos::View<double **, DeviceSpace> d_in("in", n, 2 * dim * dim + dim),
    d_out("out", n, 2 * dim * dim + 1);
  auto in = Kokkos::create_mirror_view(d_in);
  for (unsigned int c = 0; c < n; ++c)
    for (unsigned int i = 0; i < dim; ++i)
      {
        in(c, dim * dim + i) = normals[c][i];
        for (unsigned int j = 0; j < dim; ++j)
          {
            in(c, i * dim + j)                   = grads[c][i][j];
            in(c, dim * dim + dim + i * dim + j) = directions[c][i][j];
          }
      }
  Kokkos::deep_copy(d_in, in);

  Kokkos::parallel_for(
    "surfactant_geometry",
    Kokkos::RangePolicy<DeviceSpace::execution_space>(0, n),
    KOKKOS_LAMBDA(const int c) {
      Tensor<2, dim, double> G, H;
      Tensor<1, dim, double> N;
      for (unsigned int i = 0; i < dim; ++i)
        {
          N[i] = d_in(c, dim * dim + i);
          for (unsigned int j = 0; j < dim; ++j)
            {
              G[i][j] = d_in(c, i * dim + j);
              H[i][j] = d_in(c, dim * dim + dim + i * dim + j);
            }
        }
      const Tensor<2, dim, double> P = Portable::area_ratio_derivative(G, N);
      const Tensor<2, dim, double> Q = Portable::area_ratio_second_derivative(G, N, H);
      for (unsigned int i = 0; i < dim; ++i)
        for (unsigned int j = 0; j < dim; ++j)
          {
            d_out(c, i * dim + j)                 = P[i][j];
            d_out(c, dim * dim + 1 + i * dim + j) = Q[i][j];
          }
      d_out(c, dim * dim) = Portable::area_ratio(G, N);
    });
  Kokkos::fence();
  auto out = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_out);

  double error_ratio = 0., error_formula = 0., error_difference = 0., error_second = 0.;
  for (unsigned int c = 0; c < n; ++c)
    {
      Tensor<2, dim> P, Q;
      for (unsigned int i = 0; i < dim; ++i)
        for (unsigned int j = 0; j < dim; ++j)
          {
            P[i][j] = out(c, i * dim + j);
            Q[i][j] = out(c, dim * dim + 1 + i * dim + j);
          }
      const Tensor<2, dim> Q_reference =
        difference_second_derivative(grads[c], normals[c], directions[c]);
      error_second       = std::max(error_second, (Q - Q_reference).norm() / Q_reference.norm());
      const double ratio = nanson(deformation(grads[c]), normals[c]).norm();
      error_ratio        = std::max(error_ratio, std::abs(out(c, dim * dim) - ratio) / ratio);
      const Tensor<2, dim> P_formula = formula_derivative(grads[c], normals[c]);
      error_formula = std::max(error_formula, (P - P_formula).norm() / P_formula.norm());
      error_difference =
        std::max(error_difference,
                 (P - difference_derivative(grads[c], normals[c])).norm() / P_formula.norm());
    }

  const auto report = [](const std::string &name, const double error, const double tolerance)
  {
    deallog << name << ": " << (error < tolerance ? "OK" : "FAILED " + std::to_string(error))
            << std::endl;
  };
  report("area ratio vs Nanson", error_ratio, 1e-13);
  report("derivative vs ||n*|| (I - n x n) F^-T", error_formula, 1e-13);
  report("derivative vs differences", error_difference, 1e-9);
  report("second derivative vs differences", error_second, 1e-8);
}



// the parameters of ExaDG's tests/materials/surfactant.cc: gamma_min =
// gamma_eq - m2 (Gamma_max - 1)
Portable::WiechertSurfactant<double>
parameters()
{
  Portable::WiechertSurfactant<double> s;
  s.gamma_ref         = 70.;
  s.gamma_eq          = 22.;
  s.gamma_min         = 2.;
  s.m1                = 48.;
  s.m2                = 20.;
  s.k1                = 2.;
  s.k2                = 1.;
  s.c                 = 0.5;
  s.concentration_max = 2.;
  return s;
}

// The kinetics integrated here with many Runge-Kutta steps for the area
// S(t) = S_n + (S - S_n) t / dt: dM/dt = k1 c S - (k1 c + k2) M for the amount
// M = Gamma S while Gamma < 1, M constant above; the time where Gamma crosses
// 1 is located within its step (bisection under compression, S(t) = M under
// expansion). Gamma is clamped to Gamma_max at the end.
double
reference_concentration(const Portable::WiechertSurfactant<double> &s,
                        const double                                Gamma_n,
                        const double                                S_n,
                        const double                                S,
                        const double                                dt)
{
  const double a = s.k1 * s.c, lambda = a + s.k2, sigma = (S - S_n) / dt;
  const auto   area = [&](const double t) { return S_n + sigma * t; };
  const auto   rk4  = [&](const double t, const double M, const double h)
  {
    const auto   f  = [&](const double t, const double M) { return a * area(t) - lambda * M; };
    const double k1 = f(t, M), k2 = f(t + h / 2., M + h / 2. * k1),
                 k3 = f(t + h / 2., M + h / 2. * k2), k4 = f(t + h, M + h * k3);
    return M + h / 6. * (k1 + 2. * k2 + 2. * k3 + k4);
  };

  const unsigned int n_steps  = 2000;
  const double       h        = dt / n_steps;
  double             M        = Gamma_n * S_n;
  bool               langmuir = Gamma_n < 1.;
  for (unsigned int i = 0; i < n_steps; ++i)
    {
      const double t = i * h;
      if (langmuir)
        {
          const double M_end = rk4(t, M, h);
          if (M_end < area(t + h))
            M = M_end;
          else
            {
              double low = 0., high = h;
              for (unsigned int k = 0; k < 100; ++k)
                {
                  const double mid                              = (low + high) / 2.;
                  (rk4(t, M, mid) < area(t + mid) ? low : high) = mid;
                }
              M        = area(t + high);
              langmuir = false;
            }
        }
      else if (area(t + h) > M)
        {
          const double t_crossing = (M - S_n) / sigma;
          M                       = rk4(t_crossing, M, t + h - t_crossing);
          langmuir                = true;
        }
    }
  return std::min(M / S, s.concentration_max);
}

double
reference_tension(const Portable::WiechertSurfactant<double> &s, const double Gamma)
{
  if (Gamma < 1.)
    return s.gamma_ref - s.m1 * Gamma;
  if (Gamma < s.concentration_max)
    return s.gamma_eq - s.m2 * (Gamma - 1.);
  return s.gamma_min;
}

struct Step
{
  std::string name;
  double      Gamma_n, S_n, S, dt;
};

void
test_kinetics()
{
  const Portable::WiechertSurfactant<double> s = parameters();

  deallog << "continuous isotherm: "
          << ((std::abs(reference_tension(s, 1. - 1e-14) - reference_tension(s, 1.)) < 1e-12 &&
               std::abs(reference_tension(s, 2. - 1e-14) - reference_tension(s, 2.)) < 1e-12) ?
                "OK" :
                "FAILED")
          << std::endl;

  const std::vector<Step> steps = {
    {"Langmuir, constant area", 0.25, 4., 4., 0.1},
    {"Langmuir, expansion", 0.6, 1., 1.3, 0.1},
    {"Langmuir, compression", 0.6, 1., 0.9, 0.1},
    {"Langmuir, compression across 1", 0.95, 1., 0.8, 0.1},
    {"Langmuir, compression to Gamma_max", 0.95, 1., 0.4, 0.1},
    {"insoluble", 1.5, 1., 1.1, 0.1},
    {"insoluble, expansion across 1", 1.05, 1., 1.2, 0.1},
    {"from Gamma_max, expansion", 2., 1., 1.1, 0.1},
    {"insoluble, clamped at Gamma_max", 1.5, 1., 0.6, 0.1},
    {"long step, Langmuir", 0.25, 4., 5., 1.},
    {"long step, compression across 1", 0.95, 1., 0.3, 1.},
    {"long step, expansion across 1", 1.2, 1., 2., 1.},
  };

  const unsigned int                   n = steps.size();
  Kokkos::View<double **, DeviceSpace> d_in("in", n, 4), d_out("out", n, 4);
  auto                                 in = Kokkos::create_mirror_view(d_in);
  for (unsigned int c = 0; c < n; ++c)
    {
      in(c, 0) = steps[c].Gamma_n;
      in(c, 1) = steps[c].S_n;
      in(c, 2) = steps[c].S;
      in(c, 3) = steps[c].dt;
    }
  Kokkos::deep_copy(d_in, in);

  Kokkos::parallel_for(
    "surfactant_kinetics",
    Kokkos::RangePolicy<DeviceSpace::execution_space>(0, n),
    KOKKOS_LAMBDA(const int c) {
      const Portable::SurfactantState<double> old{d_in(c, 0), d_in(c, 1)};
      const double                            S = d_in(c, 2), dt = d_in(c, 3);
      d_out(c, 0)                               = s.concentration(old, S, dt);
      d_out(c, 1)                               = s.surface_tension(old, S, dt);
      d_out(c, 2)                               = s.surface_tension_derivative(old, S, dt);
      d_out(c, 3)                               = s.next_state(old, S, dt).concentration;
    });
  Kokkos::fence();
  auto out = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_out);

  for (unsigned int c = 0; c < n; ++c)
    {
      const Step  &st    = steps[c];
      const double Gamma = reference_concentration(s, st.Gamma_n, st.S_n, st.S, st.dt);
      const double gamma = reference_tension(s, Gamma);

      const double h       = 1e-4 * st.S;
      const auto   tension = [&](const double S)
      { return reference_tension(s, reference_concentration(s, st.Gamma_n, st.S_n, S, st.dt)); };
      const double d_gamma = (tension(st.S + h) - tension(st.S - h)) / (2. * h);
      const double scale   = std::max(1., std::abs(d_gamma));

      const bool ok = std::abs(out(c, 0) - Gamma) < 1e-12 && out(c, 3) == out(c, 0) &&
                      std::abs(out(c, 1) - gamma) < 1e-12 &&
                      std::abs(out(c, 2) - d_gamma) < 1e-6 * scale;
      deallog << st.name << ": Gamma = " << Gamma << ", gamma = " << gamma
              << ", d gamma/dS = " << d_gamma << (ok ? " OK" : " FAILED") << std::endl;
      if (!ok)
        deallog << "  device: " << out(c, 0) << " " << out(c, 1) << " " << out(c, 2) << std::endl;
    }
}

int
main(int argc, char *argv[])
{
  Kokkos::ScopeGuard kokkos(argc, argv);
  initlog();

  test_geometry<2>();
  test_geometry<3>();
  test_kinetics();
}
