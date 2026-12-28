#ifndef portable_surfactant_h
#define portable_surfactant_h

#include <deal.II/base/config.h>

#include <deal.II/base/tensor.h>

#include <Kokkos_Core.hpp>

#include <limits>

DEAL_II_NAMESPACE_OPEN

namespace Portable
{
  // Surface tension on a boundary of the reference configuration: the work
  // gamma(S) dS of the deformed area S = int ||n*|| dS0, n* = cof(F) N, gives
  // the face stress P = gamma d||n*||/dF (P : Grad v integrated over dS0).

  // ||n*|| = ||cof(F) N||, the ratio da / dA of deformed to reference area
  template <int dim, typename Number>
  DEAL_II_HOST_DEVICE Number
  area_ratio(const Tensor<2, dim, Number> &grad_u, const Tensor<1, dim, Number> &N);

  // d||n*||/dF = ||n*|| (I - n (x) n) F^-T, here without F^-1: with a_i = F T_i
  // for orthonormal tangents T_1 x T_2 = N, n* = a_1 x a_2 and
  // d||n*||/dF = (a_2 x n) (x) T_1 + (n x a_1) (x) T_2 (3D), t (x) T (2D)
  template <int dim, typename Number>
  DEAL_II_HOST_DEVICE Tensor<2, dim, Number>
  area_ratio_derivative(const Tensor<2, dim, Number> &grad_u, const Tensor<1, dim, Number> &N);

  // the derivative of d||n*||/dF in the direction H, (d^2||n*||/dF^2) : H, with
  // m = (I - n (x) n) dn* / ||n*||, dn* = H T_1 x a_2 + a_1 x H T_2 (3D):
  // (a_2 x m) (x) T_1 + (m x a_1) (x) T_2 + (H T_2 x n) (x) T_1 + (n x H T_1) (x) T_2;
  // (I - t (x) t) H T / ||F T|| (x) T (2D)
  template <int dim, typename Number>
  DEAL_II_HOST_DEVICE Tensor<2, dim, Number>
                      area_ratio_second_derivative(const Tensor<2, dim, Number> &grad_u,
                                                   const Tensor<1, dim, Number> &N,
                                                   const Tensor<2, dim, Number> &H);

  // the positive semi-definite part of (d^2||n*||/dF^2) : H:
  // ||n*|| n (x) F^-1 m, m = (I - n (x) n) F^-T H^T n, so that
  // G : result = ||n*|| m(G) . m(H)
  template <int dim, typename Number>
  DEAL_II_HOST_DEVICE Tensor<2, dim, Number>
                      area_ratio_second_derivative_positive_part(const Tensor<2, dim, Number> &grad_u,
                                                                 const Tensor<1, dim, Number> &N,
                                                                 const Tensor<2, dim, Number> &H);



  // the history of a surfactant face: relative concentration Gamma and
  // area S at the last converged step
  template <typename Number>
  struct SurfactantState
  {
    Number concentration;
    Number area;
  };



  // Gamma_{n+1} and dGamma_{n+1}/dS_{n+1} of a time step
  template <typename Number>
  struct SurfactantUpdate
  {
    Number concentration;
    Number derivative;
  };



  // Adsorption-limited surfactant (Wiechert et al. 2009, Otis 1994, Denny &
  // Schroter 2000): Langmuir kinetics below Gamma = 1, an insoluble film
  // above, clamped to concentration_max. A time step is integrated exactly
  // for an area linear in time, with the switch between the two within the
  // step (advance(), as ExaDG); the isotherm gamma(Gamma) is continuous and
  // piecewise linear. Defaults: Bugra's alveolar_hex in g, s,
  // mm (gamma in dyn/cm = g/s^2).
  template <typename Number>
  struct WiechertSurfactant
  {
    Number gamma_ref         = 70.;   // water, Gamma = 0
    Number gamma_eq          = 22.2;  // Gamma = 1 (gamma* of Otis)
    Number gamma_min         = 2.;    // Gamma = concentration_max
    Number m1                = 47.8;  // gamma_ref - gamma_eq
    Number m2                = 81.3;  // slope of the second isotherm
    Number k1                = 1.6e5; // adsorption, mm^3 / mg / s
    Number k2                = 0.016; // desorption, 1 / s
    Number c                 = 7.3e-6;
    Number concentration_max = 1. + (22.2 - 2.) / 81.3;

    // the fixed point of the Langmuir kinetics at constant area, below 1
    // with desorption; the history starts there
    DEAL_II_HOST_DEVICE Number
    equilibrium_concentration() const
    {
      const Number rate = k1 * c + k2;
      return rate > Number(0.) ? k1 * c / rate : Number(1.);
    }

    // gamma at equilibrium_concentration(), the end of the ramp
    DEAL_II_HOST_DEVICE Number
    equilibrium_surface_tension() const
    {
      return surface_tension(equilibrium_concentration());
    }

    // Gamma_{n+1} for the area S_{n+1}
    DEAL_II_HOST_DEVICE Number
    concentration(const SurfactantState<Number> &old, const Number area, const Number dt) const
    {
      return advance(old, area, dt).concentration;
    }

    // the isotherm
    DEAL_II_HOST_DEVICE Number
    surface_tension(const Number concentration) const
    {
      if (concentration < Number(1.))
        return gamma_ref - m1 * concentration;
      if (concentration < concentration_max)
        return gamma_eq - m2 * (concentration - Number(1.));
      return gamma_min;
    }

    // gamma(Gamma_{n+1}(S_{n+1}))
    DEAL_II_HOST_DEVICE Number
    surface_tension(const SurfactantState<Number> &old, const Number area, const Number dt) const
    {
      return surface_tension(concentration(old, area, dt));
    }

    // d gamma / dS_{n+1}: the isotherm slope at Gamma_{n+1} times
    // dGamma_{n+1}/dS_{n+1}, zero where the clamp is active
    DEAL_II_HOST_DEVICE Number
    surface_tension_derivative(const SurfactantState<Number> &old,
                               const Number                   area,
                               const Number                   dt) const
    {
      const SurfactantUpdate<Number> update = advance(old, area, dt);
      if (update.concentration >= concentration_max)
        return Number(0.);
      return ((update.concentration < Number(1.)) ? -m1 : -m2) * update.derivative;
    }

    // the history after a converged step with area S_{n+1}
    DEAL_II_HOST_DEVICE SurfactantState<Number>
    next_state(const SurfactantState<Number> &old, const Number area, const Number dt) const
    {
      return {concentration(old, area, dt), area};
    }

    // One time step, exact for an area linear in time, S(t) = S_n + sigma t.
    // With the amount M = Gamma S, a = k1 c, lambda = k1 c + k2: Langmuir
    // kinetics dM/dt = a S - lambda M for Gamma < 1, M constant above (and
    // Gamma <= concentration_max). Gamma crosses 1 within the step at t*:
    //  A: Gamma_n < 1, Langmuir for the whole step
    //  B: Gamma_n < 1, Gamma reaches 1 at t* (compression), then insoluble
    //  C: Gamma_n >= 1, insoluble for the whole step
    //  D: Gamma_n >= 1, Gamma drops to 1 at t* (expansion), then Langmuir
    DEAL_II_HOST_DEVICE SurfactantUpdate<Number>
    advance(const SurfactantState<Number> &old, const Number area, const Number dt) const
    {
      const Number a      = k1 * c;
      const Number lambda = a + k2;
      const Number sigma  = (area - old.area) / dt;
      const Number M_old  = old.concentration * old.area;

      Number M, psi;
      if (old.concentration < Number(1.))
        {
          langmuir(M_old, old.area, sigma, dt, M, psi);
          if (M < area) // A
            {
              const Number value = M / area;
              return {value, (a * psi / dt - value) / area};
            }

          // B: the root t* of g(t) = M(t) - S(t), g(0) < 0 <= g(dt), by
          // Newton's method from the end where it converges monotonically
          const Number curvature = lambda > Number(0.) ?
                                     M_old - a * old.area / lambda + a * sigma / (lambda * lambda) :
                                     Number(0.);
          Number       t         = curvature >= Number(0.) ? dt : Number(0.);
          for (unsigned int iteration = 0; iteration < 20; ++iteration)
            {
              const Number S = old.area + sigma * t;
              langmuir(M_old, old.area, sigma, t, M, psi);
              const Number g = M - S;
              if (Kokkos::abs(g) <= Number(32.) * std::numeric_limits<Number>::epsilon() * S)
                break;
              t = Kokkos::min(Kokkos::max(t - g / (a * S - lambda * M - sigma), Number(0.)), dt);
            }
          const Number area_crossing = old.area + sigma * t;
          langmuir(M_old, old.area, sigma, t, M, psi);
          // dt*/dsigma from g(t*, sigma) = 0
          const Number dt_dsigma = (a * psi - t) / (k2 * area_crossing + sigma);
          return insoluble(area_crossing, (t + sigma * dt_dsigma) / dt, area);
        }

      if (sigma <= Number(0.) || M_old >= area) // C
        return insoluble(M_old, Number(0.), area);

      // D: S(t*) = M_old, then Langmuir from the amount and the area M_old
      const Number t_crossing = (M_old - old.area) / sigma;
      langmuir(M_old, M_old, sigma, dt - t_crossing, M, psi);
      const Number value = M / area;
      const Number dM    = ((a * area - lambda * M) * t_crossing / sigma + a * psi) / dt;
      return {value, (dM - value) / area};
    }

  private:
    // the amount after the time r of Langmuir kinetics from M_0 at the area
    // S_0, M = exp(-lambda r) M_0 + a (S_0 phi + sigma psi) with
    // phi = int_0^r exp(-lambda (r - u)) du, psi = int_0^r exp(-lambda (r - u)) u du
    DEAL_II_HOST_DEVICE void
    langmuir(const Number M_0,
             const Number S_0,
             const Number sigma,
             const Number r,
             Number      &M,
             Number      &psi) const
    {
      const Number a      = k1 * c;
      const Number lambda = a + k2;
      const Number x      = lambda * r;
      Number       phi;
      if (x < Number(1e-4))
        {
          phi = r * (Number(1.) - x / Number(2.) + x * x / Number(6.));
          psi = r * r * (Number(0.5) - x / Number(6.) + x * x / Number(24.));
        }
      else
        {
          phi = -Kokkos::expm1(-x) / lambda;
          psi = (r - phi) / lambda;
        }
      M = Kokkos::exp(-x) * M_0 + a * (S_0 * phi + sigma * psi);
    }

    // the insoluble film with the amount M and dM/dS_{n+1} at the end of the
    // step
    DEAL_II_HOST_DEVICE SurfactantUpdate<Number>
                        insoluble(const Number M, const Number dM, const Number area) const
    {
      const Number value = M / area;
      if (value >= concentration_max)
        return {concentration_max, Number(0.)};
      return {value, (dM - value) / area};
    }
  };



  namespace internal
  {
    namespace surfactant
    {
      template <typename Number>
      DEAL_II_HOST_DEVICE void
      cross(const Number (&a)[3], const Number (&b)[3], Number (&result)[3])
      {
        result[0] = a[1] * b[2] - a[2] * b[1];
        result[1] = a[2] * b[0] - a[0] * b[2];
        result[2] = a[0] * b[1] - a[1] * b[0];
      }

      template <int dim, typename Number>
      DEAL_II_HOST_DEVICE void
      apply(const Tensor<2, dim, Number> &F, const Number (&x)[dim], Number (&result)[dim])
      {
        for (unsigned int i = 0; i < dim; ++i)
          {
            result[i] = Number(0.);
            for (unsigned int j = 0; j < dim; ++j)
              result[i] += F[i][j] * x[j];
          }
      }

      // orthonormal tangents with T_1 x T_2 = N: T_1 from the two largest
      // components of N, T_2 = N x T_1
      template <typename Number>
      DEAL_II_HOST_DEVICE void
      tangents(const Tensor<1, 3, Number> &N, Number (&T1)[3], Number (&T2)[3])
      {
        T1[0] = T1[1] = T1[2] = Number(0.);
        if (Kokkos::abs(N[0]) > Kokkos::abs(N[2]))
          {
            T1[0] = -N[1];
            T1[1] = N[0];
          }
        else
          {
            T1[1] = -N[2];
            T1[2] = N[1];
          }
        const Number inv_T1 =
          Number(1.) / Kokkos::sqrt(T1[0] * T1[0] + T1[1] * T1[1] + T1[2] * T1[2]);
        for (unsigned int d = 0; d < 3; ++d)
          T1[d] *= inv_T1;
        const Number N_[3] = {N[0], N[1], N[2]};
        cross(N_, T1, T2);
      }
    } // namespace surfactant
  }   // namespace internal



  template <int dim, typename Number>
  DEAL_II_HOST_DEVICE Number
  area_ratio(const Tensor<2, dim, Number> &grad_u, const Tensor<1, dim, Number> &N)
  {
    static_assert(dim == 2 || dim == 3, "area_ratio: dim 2 or 3");
    // cof(F) N; F = I + grad u
    Tensor<2, dim, Number> F = grad_u;
    for (unsigned int d = 0; d < dim; ++d)
      F[d][d] += Number(1.);

    Number n_star[dim] = {};
    if constexpr (dim == 2)
      {
        n_star[0] = F[1][1] * N[0] - F[1][0] * N[1];
        n_star[1] = -F[0][1] * N[0] + F[0][0] * N[1];
      }
    else
      {
        for (unsigned int i = 0; i < 3; ++i)
          {
            const unsigned int i1 = (i + 1) % 3, i2 = (i + 2) % 3;
            for (unsigned int j = 0; j < 3; ++j)
              {
                const unsigned int j1 = (j + 1) % 3, j2 = (j + 2) % 3;
                n_star[i] += (F[i1][j1] * F[i2][j2] - F[i1][j2] * F[i2][j1]) * N[j];
              }
          }
      }
    Number norm_sq = 0.;
    for (unsigned int d = 0; d < dim; ++d)
      norm_sq += n_star[d] * n_star[d];
    return Kokkos::sqrt(norm_sq);
  }



  template <int dim, typename Number>
  DEAL_II_HOST_DEVICE Tensor<2, dim, Number>
                      area_ratio_second_derivative_positive_part(const Tensor<2, dim, Number> &grad_u,
                                                                 const Tensor<1, dim, Number> &N,
                                                                 const Tensor<2, dim, Number> &H)
  {
    static_assert(dim == 2 || dim == 3, "area_ratio_second_derivative_positive_part: dim 2 or 3");
    Tensor<2, dim, Number> F = grad_u;
    for (unsigned int d = 0; d < dim; ++d)
      F[d][d] += Number(1.);

    // cof(F) = det(F) F^-T
    Number cof[dim][dim];
    if constexpr (dim == 2)
      {
        cof[0][0] = F[1][1];
        cof[0][1] = -F[1][0];
        cof[1][0] = -F[0][1];
        cof[1][1] = F[0][0];
      }
    else
      {
        for (unsigned int r = 0; r < 3; ++r)
          for (unsigned int c = 0; c < 3; ++c)
            cof[r][c] = F[(r + 1) % 3][(c + 1) % 3] * F[(r + 2) % 3][(c + 2) % 3] -
                        F[(r + 1) % 3][(c + 2) % 3] * F[(r + 2) % 3][(c + 1) % 3];
      }
    Number det = 0., a = 0., n[dim], H_n[dim], m[dim];
    for (unsigned int d = 0; d < dim; ++d)
      det += F[0][d] * cof[0][d];
    for (unsigned int d = 0; d < dim; ++d)
      {
        n[d] = 0.;
        for (unsigned int e = 0; e < dim; ++e)
          n[d] += cof[d][e] * N[e];
        a += n[d] * n[d];
      }
    a = Kokkos::sqrt(a);
    for (unsigned int d = 0; d < dim; ++d)
      n[d] /= a;

    for (unsigned int e = 0; e < dim; ++e)
      {
        H_n[e] = 0.;
        for (unsigned int c = 0; c < dim; ++c)
          H_n[e] += H[c][e] * n[c];
      }
    Number along = 0.;
    for (unsigned int d = 0; d < dim; ++d)
      {
        m[d] = 0.;
        for (unsigned int e = 0; e < dim; ++e)
          m[d] += cof[d][e] * H_n[e];
        m[d] /= det;
        along += m[d] * n[d];
      }
    for (unsigned int d = 0; d < dim; ++d)
      m[d] -= along * n[d];

    Tensor<2, dim, Number> result;
    for (unsigned int e = 0; e < dim; ++e)
      {
        Number s = 0.;
        for (unsigned int d = 0; d < dim; ++d)
          s += cof[d][e] * m[d];
        s *= a / det;
        for (unsigned int c = 0; c < dim; ++c)
          result[c][e] = n[c] * s;
      }
    return result;
  }



  template <int dim, typename Number>
  DEAL_II_HOST_DEVICE Tensor<2, dim, Number>
  area_ratio_derivative(const Tensor<2, dim, Number> &grad_u, const Tensor<1, dim, Number> &N)
  {
    static_assert(dim == 2 || dim == 3, "area_ratio_derivative: dim 2 or 3");
    Tensor<2, dim, Number> F = grad_u;
    for (unsigned int d = 0; d < dim; ++d)
      F[d][d] += Number(1.);

    Tensor<2, dim, Number> result;
    if constexpr (dim == 2)
      {
        // T = N rotated by 90 degrees, t = F T / ||F T||
        const Number T[2] = {-N[1], N[0]};
        Number       a[2];
        internal::surfactant::apply<2>(F, T, a);
        const Number inv_norm = Number(1.) / Kokkos::sqrt(a[0] * a[0] + a[1] * a[1]);
        for (unsigned int i = 0; i < 2; ++i)
          for (unsigned int j = 0; j < 2; ++j)
            result[i][j] = a[i] * inv_norm * T[j];
      }
    else
      {
        Number T1[3], T2[3], a1[3], a2[3], n[3], b1[3], b2[3];
        internal::surfactant::tangents(N, T1, T2);

        internal::surfactant::apply<3>(F, T1, a1);
        internal::surfactant::apply<3>(F, T2, a2);
        internal::surfactant::cross(a1, a2, n);
        const Number inv_norm = Number(1.) / Kokkos::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        for (unsigned int d = 0; d < 3; ++d)
          n[d] *= inv_norm;
        internal::surfactant::cross(a2, n, b1);
        internal::surfactant::cross(n, a1, b2);
        for (unsigned int i = 0; i < 3; ++i)
          for (unsigned int j = 0; j < 3; ++j)
            result[i][j] = b1[i] * T1[j] + b2[i] * T2[j];
      }
    return result;
  }



  template <int dim, typename Number>
  DEAL_II_HOST_DEVICE Tensor<2, dim, Number>
                      area_ratio_second_derivative(const Tensor<2, dim, Number> &grad_u,
                                                   const Tensor<1, dim, Number> &N,
                                                   const Tensor<2, dim, Number> &H)
  {
    static_assert(dim == 2 || dim == 3, "area_ratio_second_derivative: dim 2 or 3");
    Tensor<2, dim, Number> F = grad_u;
    for (unsigned int d = 0; d < dim; ++d)
      F[d][d] += Number(1.);

    Tensor<2, dim, Number> result;
    if constexpr (dim == 2)
      {
        const Number T[2] = {-N[1], N[0]};
        Number       a[2], h[2];
        internal::surfactant::apply<2>(F, T, a);
        internal::surfactant::apply<2>(H, T, h);
        const Number inv_norm = Number(1.) / Kokkos::sqrt(a[0] * a[0] + a[1] * a[1]);
        const Number t[2]     = {a[0] * inv_norm, a[1] * inv_norm};
        const Number t_h      = t[0] * h[0] + t[1] * h[1];
        for (unsigned int i = 0; i < 2; ++i)
          for (unsigned int j = 0; j < 2; ++j)
            result[i][j] = (h[i] - t_h * t[i]) * inv_norm * T[j];
      }
    else
      {
        Number T1[3], T2[3], a1[3], a2[3], h1[3], h2[3], n[3], x[3], y[3], m[3];
        internal::surfactant::tangents(N, T1, T2);
        internal::surfactant::apply<3>(F, T1, a1);
        internal::surfactant::apply<3>(F, T2, a2);
        internal::surfactant::apply<3>(H, T1, h1);
        internal::surfactant::apply<3>(H, T2, h2);
        internal::surfactant::cross(a1, a2, n);
        const Number inv_norm = Number(1.) / Kokkos::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        for (unsigned int d = 0; d < 3; ++d)
          n[d] *= inv_norm;

        // m = (I - n (x) n) dn* / ||n*||
        internal::surfactant::cross(h1, a2, x);
        internal::surfactant::cross(a1, h2, y);
        Number n_dn = 0.;
        for (unsigned int d = 0; d < 3; ++d)
          {
            m[d] = x[d] + y[d];
            n_dn += n[d] * m[d];
          }
        for (unsigned int d = 0; d < 3; ++d)
          m[d] = (m[d] - n_dn * n[d]) * inv_norm;

        Number c1[3], c2[3];
        internal::surfactant::cross(a2, m, c1);
        internal::surfactant::cross(h2, n, x);
        internal::surfactant::cross(m, a1, c2);
        internal::surfactant::cross(n, h1, y);
        for (unsigned int i = 0; i < 3; ++i)
          for (unsigned int j = 0; j < 3; ++j)
            result[i][j] = (c1[i] + x[i]) * T1[j] + (c2[i] + y[i]) * T2[j];
      }
    return result;
  }
} // namespace Portable

DEAL_II_NAMESPACE_CLOSE

#endif
