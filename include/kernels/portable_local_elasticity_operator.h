#ifndef portable_local_elasticity_operator_h
#define portable_local_elasticity_operator_h

#include <deal.II/base/tensor.h>
#include <deal.II/base/utilities.h>

#include <deal.II/matrix_free/evaluation_flags.h>
#include <deal.II/matrix_free/portable_fe_evaluation.h>
#include <deal.II/matrix_free/portable_matrix_free.h>

#include <limits>
#include <type_traits>
#include <utility>

#include "kernels/portable_symmetric_eigenbasis.h"

DEAL_II_NAMESPACE_OPEN

namespace Portable
{
  // What a material stores per quadrature point at the residual for its
  // linearized operator: n_components numbers, component c by get(c) / set(c).

  // nothing: the linearized operator does not depend on u
  template <typename Number>
  struct NoLinearizationData
  {
    static constexpr unsigned int n_components = 0;

    DEAL_II_HOST_DEVICE Number
    get(const unsigned int) const
    {
      return Number(0.);
    }

    DEAL_II_HOST_DEVICE void
    set(const unsigned int, const Number)
    {}
  };

  // nothing: the linearized operator recomputes grad u from the u passed to
  // it (storage level 0, RecomputedLinearization)
  template <typename Number>
  struct LinearizationFromSolution : NoLinearizationData<Number>
  {
    static constexpr bool from_solution = true;
  };

  template <typename Data, typename = void>
  struct IsLinearizationFromSolution : std::false_type
  {};

  template <typename Data>
  struct IsLinearizationFromSolution<Data, std::void_t<decltype(Data::from_solution)>>
    : std::bool_constant<Data::from_solution>
  {};

  // grad u, component c = i + dim j; the default of materials without a
  // LinearizationData type
  template <int dim, typename Number>
  struct LinearizationGradient
  {
    static constexpr unsigned int n_components = dim * dim;

    Tensor<2, dim, Number> grad_u;

    DEAL_II_HOST_DEVICE Number
    get(const unsigned int c) const
    {
      return grad_u[c % dim][c / dim];
    }

    DEAL_II_HOST_DEVICE void
    set(const unsigned int c, const Number value)
    {
      grad_u[c % dim][c / dim] = value;
    }
  };



  // Isotropic linear elasticity: stress = lambda tr(eps) I + 2 mu eps with
  // eps = sym(grad u). Stores nothing for the linearized operator, which is
  // the operator itself.
  template <int dim, typename Number>
  struct LinearElasticMaterial
  {
    using LinearizationData = NoLinearizationData<Number>;

    Number lambda = 1.;
    Number mu     = 1.;

    DEAL_II_HOST_DEVICE Tensor<2, dim, Number>
    stress_and_linearization_data(const Tensor<2, dim, Number> &grad_u, LinearizationData &) const
    {
      return stress(grad_u);
    }

    DEAL_II_HOST_DEVICE Tensor<2, dim, Number>
    linearized_stress(const LinearizationData &, const Tensor<2, dim, Number> &grad_du) const
    {
      return stress(grad_du);
    }

    DEAL_II_HOST_DEVICE Tensor<2, dim, Number>
    stress(const Tensor<2, dim, Number> &grad_u) const
    {
      Number divergence = 0.;
      for (unsigned int d = 0; d < dim; ++d)
        divergence += grad_u[d][d];

      Tensor<2, dim, Number> result;
      for (unsigned int i = 0; i < dim; ++i)
        {
          for (unsigned int j = 0; j < dim; ++j)
            result[i][j] = mu * (grad_u[i][j] + grad_u[j][i]);
          result[i][i] += lambda * divergence;
        }
      return result;
    }

    // the derivative of stress() at grad_u in the direction grad_du
    DEAL_II_HOST_DEVICE Tensor<2, dim, Number>
    linearized_stress(const Tensor<2, dim, Number> &, const Tensor<2, dim, Number> &grad_du) const
    {
      return stress(grad_du);
    }
  };



  // Saint Venant-Kirchhoff hyperelasticity: the first Piola-Kirchhoff stress
  // P = F S with F = I + grad u, E = (F^T F - I) / 2 and
  // S = lambda tr(E) I + 2 mu E. The operator is then the nonlinear residual
  // R(u), not a linear map.
  template <int dim, typename Number>
  struct SaintVenantKirchhoffMaterial
  {
    Number lambda = 1.;
    Number mu     = 1.;

    DEAL_II_HOST_DEVICE Tensor<2, dim, Number>
    stress(const Tensor<2, dim, Number> &grad_u) const
    {
      const Tensor<2, dim, Number> F = deformation_gradient(grad_u);
      const Tensor<2, dim, Number> S = second_piola_kirchhoff(F);
      return multiply(F, S);
    }

    // the derivative of stress() at grad_u in the direction G = grad_du:
    // dP = G S + F dS with dS = lambda tr(dE) I + 2 mu dE, dE = sym(F^T G)
    DEAL_II_HOST_DEVICE Tensor<2, dim, Number>
    linearized_stress(const Tensor<2, dim, Number> &grad_u,
                      const Tensor<2, dim, Number> &grad_du) const
    {
      const Tensor<2, dim, Number> F = deformation_gradient(grad_u);
      const Tensor<2, dim, Number> S = second_piola_kirchhoff(F);

      // dS = mu (F^T G + G^T F) + lambda tr(F^T G) I
      Tensor<2, dim, Number> FtG;
      for (unsigned int i = 0; i < dim; ++i)
        for (unsigned int j = 0; j < dim; ++j)
          {
            Number sum = 0.;
            for (unsigned int k = 0; k < dim; ++k)
              sum += F[k][i] * grad_du[k][j];
            FtG[i][j] = sum;
          }
      Number trace_dE = 0.;
      for (unsigned int d = 0; d < dim; ++d)
        trace_dE += FtG[d][d];
      Tensor<2, dim, Number> dS;
      for (unsigned int i = 0; i < dim; ++i)
        {
          for (unsigned int j = 0; j < dim; ++j)
            dS[i][j] = mu * (FtG[i][j] + FtG[j][i]);
          dS[i][i] += lambda * trace_dE;
        }

      const Tensor<2, dim, Number> GS = multiply(grad_du, S);
      Tensor<2, dim, Number>       dP = multiply(F, dS);
      for (unsigned int i = 0; i < dim; ++i)
        for (unsigned int j = 0; j < dim; ++j)
          dP[i][j] += GS[i][j];
      return dP;
    }

  private:
    DEAL_II_HOST_DEVICE static Tensor<2, dim, Number>
    multiply(const Tensor<2, dim, Number> &A, const Tensor<2, dim, Number> &B)
    {
      Tensor<2, dim, Number> AB;
      for (unsigned int i = 0; i < dim; ++i)
        for (unsigned int j = 0; j < dim; ++j)
          {
            Number sum = 0.;
            for (unsigned int k = 0; k < dim; ++k)
              sum += A[i][k] * B[k][j];
            AB[i][j] = sum;
          }
      return AB;
    }

    DEAL_II_HOST_DEVICE static Tensor<2, dim, Number>
    deformation_gradient(const Tensor<2, dim, Number> &grad_u)
    {
      Tensor<2, dim, Number> F = grad_u;
      for (unsigned int d = 0; d < dim; ++d)
        F[d][d] += Number(1.);
      return F;
    }

    // S = lambda tr(E) I + 2 mu E with E = (F^T F - I) / 2
    DEAL_II_HOST_DEVICE Tensor<2, dim, Number>
    second_piola_kirchhoff(const Tensor<2, dim, Number> &F) const
    {
      // S = 2 E = F^T F - I first
      Tensor<2, dim, Number> S;
      for (unsigned int i = 0; i < dim; ++i)
        for (unsigned int j = 0; j < dim; ++j)
          {
            Number sum = 0.;
            for (unsigned int k = 0; k < dim; ++k)
              sum += F[k][i] * F[k][j];
            S[i][j] = sum;
          }
      Number trace_E = 0.;
      for (unsigned int d = 0; d < dim; ++d)
        {
          S[d][d] -= Number(1.);
          trace_E += Number(0.5) * S[d][d];
        }
      for (unsigned int i = 0; i < dim; ++i)
        {
          for (unsigned int j = 0; j < dim; ++j)
            S[i][j] *= mu;
          S[i][i] += lambda * trace_E;
        }
      return S;
    }
  };



  // What OgdenMaterial stores per quadrature point for its linearized
  // operator, numbers per point in 3D / 2D. N_dim is not stored:
  // N_3 = N_1 x N_2 (3D), N_2 = N_1 rotated (2D); the tangent does not depend
  // on the signs of the N_a.
  //   gradient             grad u (all of the tangent recomputed)         9 / 4
  //   eigenvectors         grad u, N_a; lambda_a^2 = |F N_a|^2             15 / 6
  //   stretches            grad u, N_a, lambda_a^2                         18 / 8
  //   stress_coefficients  + S_iso_a, gamma_a, sum gamma: no pow           25 / 13
  //   folded               F N_a, N_a, s_a, A_ac (symmetric), B_ab (a < b) 27 / 12
  //                        with D_aa = sum_c A_ac M_cc, D_ab = B_ab M_ab
  enum class OgdenLinearization
  {
    gradient,
    eigenvectors,
    stretches,
    stress_coefficients,
    folded
  };

  // numbers per point of OgdenLinearization l
  template <int dim>
  constexpr unsigned int
  ogden_n_stored(const OgdenLinearization l)
  {
    constexpr unsigned int n_tensor  = dim * dim;
    constexpr unsigned int n_vectors = dim * (dim - 1);
    switch (l)
      {
        case OgdenLinearization::gradient:
          return n_tensor;
        case OgdenLinearization::eigenvectors:
          return n_tensor + n_vectors;
        case OgdenLinearization::stretches:
          return n_tensor + n_vectors + dim;
        case OgdenLinearization::stress_coefficients:
          return n_tensor + n_vectors + 3 * dim + 1;
        case OgdenLinearization::folded:
          return n_tensor + n_vectors + dim + dim * (dim + 1) / 2 + dim * (dim - 1) / 2;
      }
    return 0;
  }

  // n numbers, for the stored data of OgdenMaterial
  template <typename Number, unsigned int n>
  struct LinearizationArray
  {
    static constexpr unsigned int n_components = n;

    Number v[n];

    DEAL_II_HOST_DEVICE Number
    get(const unsigned int c) const
    {
      return v[c];
    }

    DEAL_II_HOST_DEVICE void
    set(const unsigned int c, const Number value)
    {
      v[c] = value;
    }
  };



  // Decoupled Ogden hyperelasticity (docs: lung_application ogden_material):
  // Psi = sum_a sum_p mu_p / alpha_p (lambda_bar_a^alpha_p - 1)
  //       + kappa / 4 (J^2 - 1 - 2 ln J), lambda_bar_a = J^(-1/3) lambda_a,
  // P = F S. In 2D plane strain: lambda_3 = 1. NaN for J <= 0.
  // eigen_solver: the eigenbasis of C by symmetric_eigenbasis_closed_form()
  // or symmetric_eigenbasis() (Jacobi); linearization: the stored data
  template <int dim,
            typename Number,
            EigenSolver        eigen_solver  = EigenSolver::closed_form,
            OgdenLinearization linearization = OgdenLinearization::gradient>
  struct OgdenMaterial
  {
  private:
    // offsets into the stored data: grad u or F N, the N_a, then the rest
    static constexpr unsigned int n_tensor  = dim * dim;
    static constexpr unsigned int n_vectors = dim * (dim - 1);

  public:
    using LinearizationData =
      std::conditional_t<linearization == OgdenLinearization::gradient,
                         LinearizationGradient<dim, Number>,
                         LinearizationArray<Number, ogden_n_stored<dim>(linearization)>>;

    Number mu1    = 1.;
    Number alpha1 = 2.;
    Number mu2    = 0.;
    Number alpha2 = -2.;
    Number kappa  = 1.;

    // S = sum_a s_a N_a (x) N_a, s_a = S_iso_a + p_vol / lambda_a^2
    DEAL_II_HOST_DEVICE Tensor<2, dim, Number>
    stress(const Tensor<2, dim, Number> &grad_u) const
    {
      const Principal pr = principal(grad_u);
      if (!pr.valid)
        return nan_tensor();
      return principal_stress(pr);
    }

    DEAL_II_HOST_DEVICE Tensor<2, dim, Number>
    stress_and_linearization_data(const Tensor<2, dim, Number> &grad_u,
                                  LinearizationData            &data) const
    {
      const Principal pr = principal(grad_u);
      if (!pr.valid)
        {
          for (unsigned int c = 0; c < LinearizationData::n_components; ++c)
            data.set(c, std::numeric_limits<Number>::quiet_NaN());
          return nan_tensor();
        }

      if constexpr (linearization == OgdenLinearization::gradient)
        {
          data.grad_u = grad_u;
        }
      else if constexpr (linearization == OgdenLinearization::folded)
        {
          fold(pr, data);
        }
      else
        {
          for (unsigned int j = 0; j < dim; ++j)
            for (unsigned int i = 0; i < dim; ++i)
              data.v[i + dim * j] = grad_u[i][j];
          for (unsigned int a = 0; a + 1 < dim; ++a)
            for (unsigned int k = 0; k < dim; ++k)
              data.v[n_tensor + dim * a + k] = pr.eigen.vectors[a][k];

          constexpr unsigned int offset = n_tensor + n_vectors;
          if constexpr (linearization != OgdenLinearization::eigenvectors)
            {
              for (unsigned int a = 0; a < dim; ++a)
                data.v[offset + a] = pr.eigen.values[a];
            }
          if constexpr (linearization == OgdenLinearization::stress_coefficients)
            {
              for (unsigned int a = 0; a < dim; ++a)
                {
                  data.v[offset + dim + a]     = pr.S_iso[a];
                  data.v[offset + 2 * dim + a] = pr.gamma[a];
                }
              data.v[offset + 3 * dim] = pr.gamma_sum;
            }
        }
      return principal_stress(pr);
    }

    // the data of the folded level from the data of this level or from
    // grad u: the tangent in many directions at one point (the diagonal)
    using FoldedLinearizationData =
      LinearizationArray<Number, ogden_n_stored<dim>(OgdenLinearization::folded)>;

    DEAL_II_HOST_DEVICE FoldedLinearizationData
    folded_linearization_data(const Tensor<2, dim, Number> &grad_u) const
    {
      FoldedLinearizationData folded;
      const Principal         pr = principal(grad_u);
      if (pr.valid)
        {
          fold(pr, folded);
        }
      else
        {
          for (unsigned int c = 0; c < FoldedLinearizationData::n_components; ++c)
            folded.set(c, std::numeric_limits<Number>::quiet_NaN());
        }
      return folded;
    }

    DEAL_II_HOST_DEVICE FoldedLinearizationData
    folded_linearization_data(const LinearizationData &data) const
    {
      if constexpr (linearization == OgdenLinearization::gradient)
        {
          return folded_linearization_data(data.grad_u);
        }
      else if constexpr (linearization == OgdenLinearization::folded)
        {
          return data;
        }
      else
        {
          FoldedLinearizationData folded;
          fold(principal_from_data(data), folded);
          return folded;
        }
    }

    // the tangent from the folded data: no material work left
    DEAL_II_HOST_DEVICE static Tensor<2, dim, Number>
    folded_linearized_stress(const FoldedLinearizationData &data,
                             const Tensor<2, dim, Number>  &grad_du)
    {
      Number FN[dim][dim];
      for (unsigned int a = 0; a < dim; ++a)
        for (unsigned int i = 0; i < dim; ++i)
          FN[i][a] = data.v[i + dim * a];
      Tensor<2, dim, Number> N;
      read_eigenvectors(data, N);

      constexpr unsigned int offset = n_tensor + n_vectors;
      Number                 s[dim];
      for (unsigned int a = 0; a < dim; ++a)
        s[a] = data.v[offset + a];

      Number GN[dim][dim];
      Number M[dim][dim];
      compute_GN_and_M(FN, N, grad_du, GN, M);

      Number       D[dim][dim];
      unsigned int k = offset + dim;
      for (unsigned int a = 0; a < dim; ++a)
        D[a][a] = 0.;
      for (unsigned int a = 0; a < dim; ++a)
        for (unsigned int c = a; c < dim; ++c)
          {
            const Number A_ac = data.v[k++];
            D[a][a] += A_ac * M[c][c];
            if (c != a)
              D[c][c] += A_ac * M[a][a];
          }
      for (unsigned int a = 0; a < dim; ++a)
        for (unsigned int b = a + 1; b < dim; ++b)
          {
            const Number B_ab = data.v[k++];
            D[a][b]           = B_ab * M[a][b];
            D[b][a]           = B_ab * M[b][a];
          }
      return assemble_linearized_stress(FN, N, s, GN, D);
    }

    DEAL_II_HOST_DEVICE Tensor<2, dim, Number>
    linearized_stress(const LinearizationData &data, const Tensor<2, dim, Number> &grad_du) const
    {
      if constexpr (linearization == OgdenLinearization::gradient)
        {
          return linearized_stress(data.grad_u, grad_du);
        }
      else if constexpr (linearization == OgdenLinearization::folded)
        {
          return folded_linearized_stress(data, grad_du);
        }
      else
        {
          return principal_linearized_stress(principal_from_data(data), grad_du);
        }
    }

    // dP = G S + F DS, G = grad_du, DS of eqs. (11), (12) in the eigenbasis:
    // DS = sum_ab D_ab N_a (x) N_b with M_ab = N_a . DC N_b, DC = F^T G + G^T F
    DEAL_II_HOST_DEVICE Tensor<2, dim, Number>
    linearized_stress(const Tensor<2, dim, Number> &grad_u,
                      const Tensor<2, dim, Number> &grad_du) const
    {
      const Principal pr = principal(grad_u);
      if (!pr.valid)
        return nan_tensor();
      return principal_linearized_stress(pr, grad_du);
    }

  private:
    struct Principal
    {
      bool                             valid;
      Number                           J;
      SymmetricEigenbasis<dim, Number> eigen;
      // FN[i][a] = (F N_a)_i
      Number FN[dim][dim];
      // S_iso_a of eq. (4), gamma_a of eq. (3) over all three stretches
      Number S_iso[dim];
      Number gamma[3];
      Number gamma_sum;
      // kappa / 2 (J^2 - 1), eq. (5)
      Number p_vol;
    };

    DEAL_II_HOST_DEVICE static Tensor<2, dim, Number>
    principal_stress(const Principal &pr)
    {
      Tensor<2, dim, Number> P;
      for (unsigned int i = 0; i < dim; ++i)
        for (unsigned int j = 0; j < dim; ++j)
          {
            Number sum = 0.;
            for (unsigned int a = 0; a < dim; ++a)
              sum += (pr.S_iso[a] + pr.p_vol / pr.eigen.values[a]) * pr.FN[i][a] *
                     pr.eigen.vectors[a][j];
            P[i][j] = sum;
          }
      return P;
    }

    // c1_ab of eq. (7)
    DEAL_II_HOST_DEVICE static void
    coefficients_c1(const Principal &pr, Number (&c1)[dim][dim])
    {
      const Tensor<1, dim, Number> &lambda_sq = pr.eigen.values;
      for (unsigned int a = 0; a < dim; ++a)
        for (unsigned int b = 0; b < dim; ++b)
          {
            c1[a][b] = ((a == b ? pr.gamma[a] : Number(0.)) -
                        (pr.gamma[a] + pr.gamma[b]) / Number(3.) + pr.gamma_sum / Number(9.)) /
                       (lambda_sq[a] * lambda_sq[b]);
            if (a == b)
              c1[a][b] -= Number(2.) * pr.S_iso[a] / lambda_sq[a];
          }
    }

    // c2_ab of eq. (9), a != b. S_iso carries an error ~ eps mu, so the
    // quotient has an error ~ eps mu / |lambda_b^2 - lambda_a^2|; the
    // symmetric limit (c1_aa + c1_bb - 2 c1_ab) / 4 one of
    // O(|lambda_b^2 - lambda_a^2|^2): switch at eps^(1/3)
    DEAL_II_HOST_DEVICE static Number
    coefficient_c2(const Principal &pr,
                   const Number (&c1)[dim][dim],
                   const unsigned int a,
                   const unsigned int b)
    {
      const Tensor<1, dim, Number> &lambda_sq  = pr.eigen.values;
      const Number                  epsilon    = std::numeric_limits<Number>::epsilon();
      const Number                  cbrt_eps   = Kokkos::cbrt(epsilon);
      const Number                  difference = lambda_sq[b] - lambda_sq[a];
      return (Kokkos::abs(difference) < cbrt_eps * Number(0.5) * (lambda_sq[a] + lambda_sq[b])) ?
               Number(0.25) * (c1[a][a] + c1[b][b]) - Number(0.5) * c1[a][b] :
               (pr.S_iso[b] - pr.S_iso[a]) / difference;
    }

    DEAL_II_HOST_DEVICE Tensor<2, dim, Number>
    principal_linearized_stress(const Principal &pr, const Tensor<2, dim, Number> &grad_du) const
    {
      const Tensor<1, dim, Number> &lambda_sq = pr.eigen.values;
      const Tensor<2, dim, Number> &N         = pr.eigen.vectors;

      Number GN[dim][dim];
      Number M[dim][dim];
      compute_GN_and_M(pr.FN, N, grad_du, GN, M);

      Number c1[dim][dim];
      coefficients_c1(pr, c1);

      // DJ / J = C^-1 : DC / 2
      Number DJ_over_J = 0.;
      for (unsigned int a = 0; a < dim; ++a)
        DJ_over_J += Number(0.5) * M[a][a] / lambda_sq[a];

      // volumetric part: kappa J^2 DJ/J C^-1 + p_vol DC^-1, DC^-1 = -C^-1 DC C^-1
      Number D[dim][dim];
      for (unsigned int a = 0; a < dim; ++a)
        for (unsigned int b = 0; b < dim; ++b)
          {
            Number value = -pr.p_vol * M[a][b] / (lambda_sq[a] * lambda_sq[b]);
            if (a == b)
              {
                for (unsigned int c = 0; c < dim; ++c)
                  value += Number(0.5) * c1[a][c] * M[c][c];
                value += kappa * pr.J * pr.J * DJ_over_J / lambda_sq[a];
              }
            else
              value += coefficient_c2(pr, c1, a, b) * M[a][b];
            D[a][b] = value;
          }

      Number s[dim];
      for (unsigned int b = 0; b < dim; ++b)
        s[b] = pr.S_iso[b] + pr.p_vol / lambda_sq[b];
      return assemble_linearized_stress(pr.FN, N, s, GN, D);
    }

    // F N (F N_dim for the N_dim of complete_basis()), N_1 .. N_{dim-1}, s_a,
    // A_ac, B_ab
    DEAL_II_HOST_DEVICE void
    fold(const Principal &pr, FoldedLinearizationData &data) const
    {
      Tensor<2, dim, Number> N = pr.eigen.vectors;
      complete_basis(N);
      Number sign = 0.;
      for (unsigned int k = 0; k < dim; ++k)
        sign += N[dim - 1][k] * pr.eigen.vectors[dim - 1][k];

      for (unsigned int j = 0; j < dim; ++j)
        for (unsigned int i = 0; i < dim; ++i)
          data.v[i + dim * j] = (j + 1 < dim) ? pr.FN[i][j] : sign * pr.FN[i][j];
      for (unsigned int a = 0; a + 1 < dim; ++a)
        for (unsigned int k = 0; k < dim; ++k)
          data.v[n_tensor + dim * a + k] = pr.eigen.vectors[a][k];

      constexpr unsigned int        offset    = n_tensor + n_vectors;
      const Tensor<1, dim, Number> &lambda_sq = pr.eigen.values;
      Number                        c1[dim][dim];
      coefficients_c1(pr, c1);
      for (unsigned int a = 0; a < dim; ++a)
        data.v[offset + a] = pr.S_iso[a] + pr.p_vol / lambda_sq[a];
      // A_ac = c1_ac / 2 + kappa J^2 / (2 lambda_a^2 lambda_c^2)
      //        - delta_ac p_vol / lambda_a^4
      unsigned int k = offset + dim;
      for (unsigned int a = 0; a < dim; ++a)
        for (unsigned int c = a; c < dim; ++c)
          {
            Number value = Number(0.5) * c1[a][c] +
                           Number(0.5) * kappa * pr.J * pr.J / (lambda_sq[a] * lambda_sq[c]);
            if (a == c)
              value -= pr.p_vol / (lambda_sq[a] * lambda_sq[a]);
            data.v[k++] = value;
          }
      // B_ab = c2_ab - p_vol / (lambda_a^2 lambda_b^2)
      for (unsigned int a = 0; a < dim; ++a)
        for (unsigned int b = a + 1; b < dim; ++b)
          data.v[k++] = coefficient_c2(pr, c1, a, b) - pr.p_vol / (lambda_sq[a] * lambda_sq[b]);
    }

    // levels eigenvectors .. stress_coefficients: F, N and F N from the
    // data; NaN data (J <= 0) stays NaN
    DEAL_II_HOST_DEVICE Principal
    principal_from_data(const LinearizationData &data) const
    {
      Principal              pr;
      Tensor<2, dim, Number> F;
      for (unsigned int j = 0; j < dim; ++j)
        for (unsigned int i = 0; i < dim; ++i)
          F[i][j] = data.v[i + dim * j];
      for (unsigned int d = 0; d < dim; ++d)
        F[d][d] += Number(1.);
      pr.valid = true;
      pr.J     = determinant(F);
      read_eigenvectors(data, pr.eigen.vectors);
      compute_FN(F, pr);

      constexpr unsigned int offset = n_tensor + n_vectors;
      if constexpr (linearization == OgdenLinearization::eigenvectors)
        {
          // lambda_a^2 = N_a . C N_a = |F N_a|^2
          for (unsigned int a = 0; a < dim; ++a)
            {
              Number sum = 0.;
              for (unsigned int i = 0; i < dim; ++i)
                sum += pr.FN[i][a] * pr.FN[i][a];
              pr.eigen.values[a] = sum;
            }
        }
      else
        {
          for (unsigned int a = 0; a < dim; ++a)
            pr.eigen.values[a] = data.v[offset + a];
        }

      if constexpr (linearization == OgdenLinearization::stress_coefficients)
        {
          for (unsigned int a = 0; a < dim; ++a)
            {
              pr.S_iso[a] = data.v[offset + dim + a];
              pr.gamma[a] = data.v[offset + 2 * dim + a];
            }
          pr.gamma_sum = data.v[offset + 3 * dim];
          pr.p_vol     = Number(0.5) * kappa * (pr.J * pr.J - Number(1.));
        }
      else
        {
          compute_stress_coefficients(pr);
        }
      return pr;
    }

    // GN[i][a] = (G N_a)_i, M_ab = F N_a . G N_b + G N_a . F N_b
    DEAL_II_HOST_DEVICE static void
    compute_GN_and_M(const Number (&FN)[dim][dim],
                     const Tensor<2, dim, Number> &N,
                     const Tensor<2, dim, Number> &grad_du,
                     Number (&GN)[dim][dim],
                     Number (&M)[dim][dim])
    {
      for (unsigned int i = 0; i < dim; ++i)
        for (unsigned int a = 0; a < dim; ++a)
          {
            Number sum = 0.;
            for (unsigned int k = 0; k < dim; ++k)
              sum += grad_du[i][k] * N[a][k];
            GN[i][a] = sum;
          }
      for (unsigned int a = 0; a < dim; ++a)
        for (unsigned int b = 0; b < dim; ++b)
          {
            Number sum = 0.;
            for (unsigned int i = 0; i < dim; ++i)
              sum += FN[i][a] * GN[i][b] + GN[i][a] * FN[i][b];
            M[a][b] = sum;
          }
    }

    // dP = sum_b (s_b G N_b + sum_a D_ab F N_a) (x) N_b
    DEAL_II_HOST_DEVICE static Tensor<2, dim, Number>
    assemble_linearized_stress(const Number (&FN)[dim][dim],
                               const Tensor<2, dim, Number> &N,
                               const Number (&s)[dim],
                               const Number (&GN)[dim][dim],
                               const Number (&D)[dim][dim])
    {
      Tensor<2, dim, Number> dP;
      for (unsigned int i = 0; i < dim; ++i)
        {
          Number row[dim];
          for (unsigned int b = 0; b < dim; ++b)
            {
              Number sum = s[b] * GN[i][b];
              for (unsigned int a = 0; a < dim; ++a)
                sum += D[a][b] * FN[i][a];
              row[b] = sum;
            }
          for (unsigned int j = 0; j < dim; ++j)
            {
              Number sum = 0.;
              for (unsigned int b = 0; b < dim; ++b)
                sum += row[b] * N[b][j];
              dP[i][j] = sum;
            }
        }
      return dP;
    }

    // N_1 .. N_{dim-1} from the data, N_dim completing the basis
    template <typename Data>
    DEAL_II_HOST_DEVICE static void
    read_eigenvectors(const Data &data, Tensor<2, dim, Number> &N)
    {
      for (unsigned int a = 0; a + 1 < dim; ++a)
        for (unsigned int k = 0; k < dim; ++k)
          N[a][k] = data.v[n_tensor + dim * a + k];
      complete_basis(N);
    }

    // N_dim from N_1 .. N_{dim-1}: N_1 rotated (2D), N_1 x N_2 (3D)
    DEAL_II_HOST_DEVICE static void
    complete_basis(Tensor<2, dim, Number> &N)
    {
      if constexpr (dim == 2)
        {
          N[1][0] = -N[0][1];
          N[1][1] = N[0][0];
        }
      else
        {
          N[2][0] = N[0][1] * N[1][2] - N[0][2] * N[1][1];
          N[2][1] = N[0][2] * N[1][0] - N[0][0] * N[1][2];
          N[2][2] = N[0][0] * N[1][1] - N[0][1] * N[1][0];
        }
    }

    DEAL_II_HOST_DEVICE static void
    compute_FN(const Tensor<2, dim, Number> &F, Principal &pr)
    {
      for (unsigned int i = 0; i < dim; ++i)
        for (unsigned int a = 0; a < dim; ++a)
          {
            Number sum = 0.;
            for (unsigned int k = 0; k < dim; ++k)
              sum += F[i][k] * pr.eigen.vectors[a][k];
            pr.FN[i][a] = sum;
          }
    }

    // S_iso, gamma and p_vol from J and lambda_a^2:
    // beta_a = sum_p mu_p lambda_bar_a^alpha_p,
    // gamma_a = sum_p mu_p alpha_p lambda_bar_a^alpha_p,
    // lambda_bar_a^alpha_p = exp(alpha_p / 2 (log lambda_a^2 - 2/3 log J))
    DEAL_II_HOST_DEVICE void
    compute_stress_coefficients(Principal &pr) const
    {
      const Number log_J_pow = Number(-2. / 3.) * Kokkos::log(pr.J);
      Number       beta[3];
      Number       beta_sum = 0.;
      pr.gamma_sum          = 0.;
      for (unsigned int a = 0; a < 3; ++a)
        {
          const Number log_lambda_bar_sq =
            log_J_pow + (a < dim ? Kokkos::log(pr.eigen.values[a]) : Number(0.));
          const Number pow1          = Kokkos::exp(Number(0.5) * alpha1 * log_lambda_bar_sq);
          const Number pow2          = Kokkos::exp(Number(0.5) * alpha2 * log_lambda_bar_sq);
          beta[a]                    = mu1 * pow1 + mu2 * pow2;
          pr.gamma[a]                = mu1 * alpha1 * pow1 + mu2 * alpha2 * pow2;
          beta_sum += beta[a];
          pr.gamma_sum += pr.gamma[a];
        }
      for (unsigned int a = 0; a < dim; ++a)
        pr.S_iso[a] = (beta[a] - beta_sum / Number(3.)) / pr.eigen.values[a];
      pr.p_vol = Number(0.5) * kappa * (pr.J * pr.J - Number(1.));
    }

    DEAL_II_HOST_DEVICE Principal
    principal(const Tensor<2, dim, Number> &grad_u) const
    {
      Principal pr;

      Tensor<2, dim, Number> F = grad_u;
      for (unsigned int d = 0; d < dim; ++d)
        F[d][d] += Number(1.);
      Tensor<2, dim, Number> C;
      for (unsigned int i = 0; i < dim; ++i)
        for (unsigned int j = 0; j < dim; ++j)
          {
            Number sum = 0.;
            for (unsigned int k = 0; k < dim; ++k)
              sum += F[k][i] * F[k][j];
            C[i][j] = sum;
          }

      pr.J = determinant(F);
      // also excludes the FE_INVALID of pow(J < 0, -2/3)
      pr.valid = (pr.J > Number(0.));
      if (!pr.valid)
        return pr;

      if constexpr (eigen_solver == EigenSolver::closed_form)
        {
          pr.eigen = symmetric_eigenbasis_closed_form(C);
        }
      else
        {
          pr.eigen = symmetric_eigenbasis(C);
        }
      compute_FN(F, pr);
      compute_stress_coefficients(pr);
      return pr;
    }

    DEAL_II_HOST_DEVICE static Tensor<2, dim, Number>
    nan_tensor()
    {
      Tensor<2, dim, Number> T;
      for (unsigned int i = 0; i < dim; ++i)
        for (unsigned int j = 0; j < dim; ++j)
          T[i][j] = std::numeric_limits<Number>::quiet_NaN();
      return T;
    }

    DEAL_II_HOST_DEVICE static Number
    determinant(const Tensor<2, dim, Number> &F)
    {
      if constexpr (dim == 2)
        {
          return F[0][0] * F[1][1] - F[0][1] * F[1][0];
        }
      else
        {
          return F[0][0] * (F[1][1] * F[2][2] - F[1][2] * F[2][1]) -
                 F[0][1] * (F[1][0] * F[2][2] - F[1][2] * F[2][0]) +
                 F[0][2] * (F[1][0] * F[2][1] - F[1][1] * F[2][0]);
        }
    }
  };



  // stress = grad u, the vector Laplacian; for tests. Stores nothing.
  template <int dim, typename Number>
  struct IdentityMaterial
  {
    using LinearizationData = NoLinearizationData<Number>;

    DEAL_II_HOST_DEVICE Tensor<2, dim, Number>
    stress_and_linearization_data(const Tensor<2, dim, Number> &grad_u, LinearizationData &) const
    {
      return grad_u;
    }

    DEAL_II_HOST_DEVICE Tensor<2, dim, Number>
    linearized_stress(const LinearizationData &, const Tensor<2, dim, Number> &grad_du) const
    {
      return grad_du;
    }

    DEAL_II_HOST_DEVICE Tensor<2, dim, Number>
    stress(const Tensor<2, dim, Number> &grad_u) const
    {
      return grad_u;
    }

    DEAL_II_HOST_DEVICE Tensor<2, dim, Number>
    linearized_stress(const Tensor<2, dim, Number> &, const Tensor<2, dim, Number> &grad_du) const
    {
      return grad_du;
    }
  };



  // Material at grad u + H with a constant H: u = H X + w with a prescribed
  // macroscopic gradient H and the operator acting on w (periodic w). Each
  // function of grad u adds H; the functions of the linearization data pass
  // through (the data hold grad u + H).
  template <int dim, typename Number, typename Material>
  struct AffineGradientMaterial : Material
  {
    Tensor<2, dim, Number> H;

    AffineGradientMaterial() = default;

    AffineGradientMaterial(const Material &material, const Tensor<2, dim, Number> &H)
      : Material(material)
      , H(H)
    {}

    DEAL_II_HOST_DEVICE Tensor<2, dim, Number>
    stress(const Tensor<2, dim, Number> &grad_u) const
    {
      return Material::stress(grad_u + H);
    }

    template <typename Data>
    DEAL_II_HOST_DEVICE Tensor<2, dim, Number>
    stress_and_linearization_data(const Tensor<2, dim, Number> &grad_u, Data &data) const
    {
      return Material::stress_and_linearization_data(grad_u + H, data);
    }

    DEAL_II_HOST_DEVICE Tensor<2, dim, Number>
    linearized_stress(const Tensor<2, dim, Number> &grad_u,
                      const Tensor<2, dim, Number> &grad_du) const
    {
      return Material::linearized_stress(grad_u + H, grad_du);
    }

    template <typename Data,
              typename = std::enable_if_t<!std::is_same_v<Data, Tensor<2, dim, Number>>>>
    DEAL_II_HOST_DEVICE Tensor<2, dim, Number>
    linearized_stress(const Data &data, const Tensor<2, dim, Number> &grad_du) const
    {
      return Material::linearized_stress(data, grad_du);
    }

    template <typename M = Material>
    DEAL_II_HOST_DEVICE typename M::FoldedLinearizationData
    folded_linearization_data(const Tensor<2, dim, Number> &grad_u) const
    {
      return M::folded_linearization_data(grad_u + H);
    }

    template <typename Data,
              typename M = Material,
              typename   = std::enable_if_t<!std::is_same_v<Data, Tensor<2, dim, Number>>>>
    DEAL_II_HOST_DEVICE typename M::FoldedLinearizationData
    folded_linearization_data(const Data &data) const
    {
      return M::folded_linearization_data(data);
    }
  };



  // Material has the macroscopic gradient H of AffineGradientMaterial
  template <typename Material, typename = void>
  struct HasMacroscopicGradient : std::false_type
  {};

  template <typename Material>
  struct HasMacroscopicGradient<Material, std::void_t<decltype(std::declval<Material &>().H)>>
    : std::true_type
  {};

  // the gradient of the whole displacement: grad_u, + H if the material has it
  template <int dim, typename Number, typename Material>
  DEAL_II_HOST_DEVICE Tensor<2, dim, Number>
  total_gradient(const Material &material, const Tensor<2, dim, Number> &grad_u)
  {
    if constexpr (HasMacroscopicGradient<Material>::value)
      {
        return grad_u + material.H;
      }
    else
      {
        return grad_u;
      }
  }



  // Material with nothing stored for its linearized operator: grad u is
  // recomputed from u at every application (storage level 0)
  template <int dim, typename Number, typename Material>
  struct RecomputedLinearization : Material
  {
    using BaseMaterial      = Material;
    using LinearizationData = LinearizationFromSolution<Number>;

    RecomputedLinearization() = default;

    RecomputedLinearization(const Material &material)
      : Material(material)
    {}

    using Material::linearized_stress;
    using Material::stress;

    DEAL_II_HOST_DEVICE Tensor<2, dim, Number>
    stress_and_linearization_data(const Tensor<2, dim, Number> &grad_u, LinearizationData &) const
    {
      return Material::stress(grad_u);
    }

    // not called (ElasticityOperator recomputes grad u), compiled in the
    // kernels of the stored levels
    DEAL_II_HOST_DEVICE Tensor<2, dim, Number>
    linearized_stress(const LinearizationData &, const Tensor<2, dim, Number> &) const
    {
      Tensor<2, dim, Number> T;
      for (unsigned int i = 0; i < dim; ++i)
        for (unsigned int j = 0; j < dim; ++j)
          T[i][j] = std::numeric_limits<Number>::quiet_NaN();
      return T;
    }
  };



  // Cell operator (grad v, material.stress(grad u)). FEEvaluationType is
  // Portable::FEEvaluation (one cell per team) or its batched counterpart
  // (a batch of cells per team); the stress need not be symmetric. fused:
  // the stress is computed inside the batched evaluate_and_apply().
  template <int dim,
            int fe_degree,
            int n_q_points_1d,
            typename Number,
            typename Material,
            typename FEEvaluationType,
            bool fused = false>
  class LocalElasticityOperator
  {
  public:
    static constexpr unsigned int n_local_dofs = dim * Utilities::pow(fe_degree + 1, dim);
    static constexpr unsigned int n_q_points   = Utilities::pow(n_q_points_1d, dim);

    DEAL_II_HOST_DEVICE
    LocalElasticityOperator(const Material &material)
      : material(material)
    {}

    DEAL_II_HOST_DEVICE void
    operator()(const typename FEEvaluationType::data_type *data,
               const DeviceVector<Number>                 &src,
               DeviceVector<Number>                       &dst) const
    {
      FEEvaluationType fe_eval(data);

      fe_eval.read_dof_values(src);

      if constexpr (fused)
        fe_eval.evaluate_and_apply(EvaluationFlags::gradients,
                                   [&](const Tensor<2, dim, Number> &grad_u, const int)
                                   { return material.stress(grad_u); });
      else
        {
          fe_eval.evaluate(EvaluationFlags::gradients);
          data->for_each_quad_point(
            [&](const int &q_point)
            { fe_eval.submit_gradient(material.stress(fe_eval.get_gradient(q_point)), q_point); });
        }

      fe_eval.integrate(EvaluationFlags::gradients);
      fe_eval.distribute_local_to_global(dst);
    }

  private:
    Material material;
  };



  // The stored data of a material: its LinearizationData type with
  // stress_and_linearization_data(grad_u, data) and linearized_stress(data,
  // grad_du), or else grad u with stress() and linearized_stress(grad_u, grad_du).
  template <int dim, typename Number, typename Material, typename = void>
  struct MaterialLinearization
  {
    using Data = LinearizationGradient<dim, Number>;

    static constexpr bool from_solution = false;

    DEAL_II_HOST_DEVICE static Tensor<2, dim, Number>
    stress(const Material &material, const Tensor<2, dim, Number> &grad_u, Data &data)
    {
      data.grad_u = grad_u;
      return material.stress(grad_u);
    }

    DEAL_II_HOST_DEVICE static Tensor<2, dim, Number>
    linearized_stress(const Material               &material,
                      const Data                   &data,
                      const Tensor<2, dim, Number> &grad_du)
    {
      return material.linearized_stress(data.grad_u, grad_du);
    }
  };

  template <int dim, typename Number, typename Material>
  struct MaterialLinearization<dim,
                               Number,
                               Material,
                               std::void_t<typename Material::LinearizationData>>
  {
    using Data = typename Material::LinearizationData;

    // nothing stored: vmult_linearized() recomputes grad u from u
    static constexpr bool from_solution = IsLinearizationFromSolution<Data>::value;

    DEAL_II_HOST_DEVICE static Tensor<2, dim, Number>
    stress(const Material &material, const Tensor<2, dim, Number> &grad_u, Data &data)
    {
      return material.stress_and_linearization_data(grad_u, data);
    }

    DEAL_II_HOST_DEVICE static Tensor<2, dim, Number>
    linearized_stress(const Material               &material,
                      const Data                   &data,
                      const Tensor<2, dim, Number> &grad_du)
    {
      return material.linearized_stress(data, grad_du);
    }
  };



  // Data (a LinearizationData type) at all quadrature points of all colors,
  // component c of point q of cell c' at values(n_q_points c' + q, c);
  // LayoutLeft: the point index runs fastest. Never allocated for
  // n_components = 0. PORTABLE_ELASTICITY_LINEARIZATION_SINGLE_PRECISION: stored
  // as float (half the memory read by the linearized operator, which is then
  // the one at data rounded to float), for measurements.
  template <typename Number, typename Data>
  struct QuadraturePointData
  {
    static constexpr unsigned int n_components = Data::n_components;

#ifdef PORTABLE_ELASTICITY_LINEARIZATION_SINGLE_PRECISION
    using StorageNumber = float;
#else
    using StorageNumber = Number;
#endif

    using ViewType = Kokkos::View<StorageNumber *[(n_components > 0 ? n_components : 1)],
                                  Kokkos::LayoutLeft,
                                  MemorySpace::Default::kokkos_space>;

    ViewType values;

    DEAL_II_HOST_DEVICE Data
    get(const std::size_t point) const
    {
      Data data;
      for (unsigned int c = 0; c < n_components; ++c)
        data.set(c, static_cast<Number>(values(point, c)));
      return data;
    }

    DEAL_II_HOST_DEVICE void
    set(const std::size_t point, const Data &data) const
    {
      for (unsigned int c = 0; c < n_components; ++c)
        values(point, c) = static_cast<StorageNumber>(data.get(c));
    }
  };



  // The integrals over each cell of P = material.stress(grad u) (row-major),
  // of 1 and of det(F), added to sums(cell, .): for volume averages. Nothing
  // is written to dst.
  template <int dim,
            int fe_degree,
            int n_q_points_1d,
            typename Number,
            typename Material,
            typename FEEvaluationType>
  class LocalElasticityStressSumOperator
  {
  public:
    static constexpr unsigned int n_local_dofs = dim * Utilities::pow(fe_degree + 1, dim);
    static constexpr unsigned int n_q_points   = Utilities::pow(n_q_points_1d, dim);
    static constexpr unsigned int n_sums       = dim * dim + 2;

    using SumView = Kokkos::View<double *[n_sums], MemorySpace::Default::kokkos_space>;

    LocalElasticityStressSumOperator(const Material &material, const SumView &sums)
      : material(material)
      , sums(sums)
    {}

    DEAL_II_HOST_DEVICE void
    operator()(const typename FEEvaluationType::data_type *data,
               const DeviceVector<Number>                 &src,
               DeviceVector<Number> &) const
    {
      FEEvaluationType fe_eval(data);

      fe_eval.read_dof_values(src);
      fe_eval.evaluate(EvaluationFlags::gradients);

      const auto &precomputed = data->precomputed_data[0];
      data->for_each_quad_point(
        [&](const int &q_point)
        {
          const int cell_in_color = data->cell_range.first + q_point / static_cast<int>(n_q_points);
          const int q             = q_point % static_cast<int>(n_q_points);
          const double JxW        = precomputed.JxW_value(cell_in_color, q);

          const Tensor<2, dim, Number> grad_u = fe_eval.get_gradient(q_point);
          const Tensor<2, dim, Number> P      = material.stress(grad_u);
          Tensor<2, dim, Number>       F      = total_gradient(material, grad_u);
          for (unsigned int d = 0; d < dim; ++d)
            F[d][d] += Number(1.);

          // the points of a cell are handled by several threads
          const unsigned int cell = fe_eval.get_current_cell_index(q_point);
          for (unsigned int d = 0; d < dim; ++d)
            for (unsigned int e = 0; e < dim; ++e)
              Kokkos::atomic_add(&sums(cell, d * dim + e), static_cast<double>(P[d][e]) * JxW);
          Kokkos::atomic_add(&sums(cell, dim * dim), JxW);
          Kokkos::atomic_add(&sums(cell, dim * dim + 1), static_cast<double>(determinant(F)) * JxW);
        });
    }

  private:
    Material material;
    SumView  sums;
  };



  // linearize = false: the residual (grad v, material.stress(grad u)), storing
  // the material's linearization data (MaterialLinearization) in stored; true:
  // the linearized operator (grad v, dP(grad du)) at the data read from
  // stored. FEEvaluationType is the batched FEEvaluation.
  template <int dim,
            int fe_degree,
            int n_q_points_1d,
            typename Number,
            typename Material,
            typename FEEvaluationType,
            bool fused,
            bool linearize>
  class LocalElasticityLinearizationOperator
  {
  public:
    static constexpr unsigned int n_local_dofs = dim * Utilities::pow(fe_degree + 1, dim);
    static constexpr unsigned int n_q_points   = Utilities::pow(n_q_points_1d, dim);

    using Linearization = MaterialLinearization<dim, Number, Material>;
    using StoredData    = QuadraturePointData<Number, typename Linearization::Data>;

    DEAL_II_HOST_DEVICE
    LocalElasticityLinearizationOperator(const Material &material, const StoredData &stored)
      : material(material)
      , stored(stored)
    {}

    DEAL_II_HOST_DEVICE void
    operator()(const typename FEEvaluationType::data_type *data,
               const DeviceVector<Number>                 &src,
               DeviceVector<Number>                       &dst) const
    {
      FEEvaluationType fe_eval(data);

      fe_eval.read_dof_values(src);

      // q_point runs over the points of all cells of the batch
      const auto point_operation = [&](const Tensor<2, dim, Number> &grad, const int q_point)
      {
        const std::size_t point =
          static_cast<std::size_t>(fe_eval.get_current_cell_index(q_point)) * n_q_points +
          q_point % n_q_points;
        if (linearize)
          {
            return Linearization::linearized_stress(material, stored.get(point), grad);
          }
        else
          {
            typename Linearization::Data data;
            const Tensor<2, dim, Number> P = Linearization::stress(material, grad, data);
            stored.set(point, data);
            return P;
          }
      };

      if constexpr (fused)
        {
          fe_eval.evaluate_and_apply(EvaluationFlags::gradients, point_operation);
        }
      else
        {
          fe_eval.evaluate(EvaluationFlags::gradients);
          data->for_each_quad_point(
            [&](const int &q_point) {
              fe_eval.submit_gradient(point_operation(fe_eval.get_gradient(q_point), q_point),
                                      q_point);
            });
        }

      fe_eval.integrate(EvaluationFlags::gradients);
      fe_eval.distribute_local_to_global(dst);
    }

  private:
    Material   material;
    StoredData stored;
  };



  // The element matrices of the operator linearized at the stored data, added
  // to a matrix: for each local DoF j, the cells of a batch get its shape
  // function as source, and the result, as in
  // LocalElasticityLinearizationOperator, is column j of their element
  // matrices. matrix.add(row, column, value) takes the DoF indices of
  // MatrixFree (owned DoFs first, then ghosts); Dirichlet constrained DoFs are
  // left out. No hanging nodes.
  template <int dim,
            int fe_degree,
            int n_q_points_1d,
            typename Number,
            typename Material,
            typename FEEvaluationType,
            typename MatrixAccess>
  class LocalElasticityMatrixOperator
  {
  public:
    static constexpr unsigned int n_scalar_dofs = Utilities::pow(fe_degree + 1, dim);
    static constexpr unsigned int n_local_dofs  = dim * n_scalar_dofs;
    static constexpr unsigned int n_q_points    = Utilities::pow(n_q_points_1d, dim);

    using Linearization = MaterialLinearization<dim, Number, Material>;
    using StoredData    = QuadraturePointData<Number, typename Linearization::Data>;

    LocalElasticityMatrixOperator(const Material     &material,
                                  const StoredData   &stored,
                                  const MatrixAccess &matrix)
      : material(material)
      , stored(stored)
      , matrix(matrix)
    {}

    DEAL_II_HOST_DEVICE void
    operator()(const typename FEEvaluationType::data_type *data,
               const DeviceVector<Number> &,
               DeviceVector<Number> &) const
    {
      FEEvaluationType fe_eval(data);

      const auto &precomputed  = data->precomputed_data[0];
      const auto &values       = data->shared_data[0].values;
      const int   first_cell   = data->cell_range.first;
      const int   n_batch_dofs = data->batch_size() * static_cast<int>(n_scalar_dofs);

      for (unsigned int j = 0; j < n_local_dofs; ++j)
        {
          const int          j_scalar    = j % n_scalar_dofs;
          const unsigned int j_component = j / n_scalar_dofs;

          Kokkos::parallel_for(Kokkos::TeamVectorRange(data->team_member, n_batch_dofs),
                               [&](const int &t)
                               {
                                 for (unsigned int c = 0; c < dim; ++c)
                                   values(t, c) =
                                     (t % static_cast<int>(n_scalar_dofs) == j_scalar &&
                                      c == j_component) ?
                                       Number(1.) :
                                       Number(0.);
                               });
          data->team_member.team_barrier();

          fe_eval.evaluate(EvaluationFlags::gradients);
          data->for_each_quad_point(
            [&](const int &q_point)
            {
              const std::size_t point =
                static_cast<std::size_t>(fe_eval.get_current_cell_index(q_point)) * n_q_points +
                q_point % n_q_points;
              fe_eval.submit_gradient(Linearization::linearized_stress(
                                        material, stored.get(point), fe_eval.get_gradient(q_point)),
                                      q_point);
            });
          fe_eval.integrate(EvaluationFlags::gradients);

          Kokkos::parallel_for(Kokkos::TeamVectorRange(data->team_member, n_batch_dofs),
                               [&](const int &t)
                               {
                                 const int  cell = first_cell + t / static_cast<int>(n_scalar_dofs);
                                 const int  i    = t % static_cast<int>(n_scalar_dofs);
                                 const auto column = precomputed.dof_indices(j, cell);
                                 if (column == numbers::invalid_unsigned_int)
                                   return;
                                 for (unsigned int c = 0; c < dim; ++c)
                                   {
                                     const auto row =
                                       precomputed.dof_indices(i + n_scalar_dofs * c, cell);
                                     if (row != numbers::invalid_unsigned_int)
                                       matrix.add(row, column, values(t, c));
                                   }
                               });
          // the next column overwrites the values
          data->team_member.team_barrier();
        }
    }

  private:
    Material     material;
    StoredData   stored;
    MatrixAccess matrix;
  };



  // The operator linearized at u as LocalElasticityLinearizationOperator, but
  // with grad u recomputed from u in every application: u is evaluated with
  // the team memory of dof handler 1, set up for the same DoFHandler as 0. The
  // point operation works on the reference gradients of u and du, as left in
  // shared memory by evaluate() (fused: as passed by
  // evaluate_and_apply_in_reference()), so that the inverse Jacobian is loaded
  // once per point for both.
  template <int dim,
            int fe_degree,
            int n_q_points_1d,
            typename Number,
            typename Material,
            typename FEEvaluationType,
            bool fused>
  class LocalElasticityLinearizedRecomputeOperator
  {
  public:
    static constexpr unsigned int n_local_dofs = dim * Utilities::pow(fe_degree + 1, dim);
    static constexpr unsigned int n_q_points   = Utilities::pow(n_q_points_1d, dim);

    DEAL_II_HOST_DEVICE
    LocalElasticityLinearizedRecomputeOperator(const Material             &material,
                                               const DeviceVector<Number> &u)
      : material(material)
      , u(u)
    {}

    DEAL_II_HOST_DEVICE void
    operator()(const typename FEEvaluationType::data_type *data,
               const DeviceVector<Number>                 &src,
               DeviceVector<Number>                       &dst) const
    {
      FEEvaluationType fe_eval_u(data, 1);
      fe_eval_u.read_dof_values(u);
      fe_eval_u.evaluate(EvaluationFlags::gradients);

      FEEvaluationType fe_eval(data, 0);
      fe_eval.read_dof_values(src);

      const auto &precomputed = data->precomputed_data[0];
      const auto &grad_u_ref  = data->shared_data[1].gradients;

      // cell: first_cell + the cell within the color, q: the point within the
      // cell; flux = JxW J^{-1} dP, dP at grad u = grad_u_ref J^{-1} and
      // grad du = grad_ref J^{-1}
      const auto reference_operation =
        [&](const Number (&grad_ref)[dim][dim], const int cell, const int q, Number (&flux)[dim][dim])
      {
        const int cell_in_color = cell - static_cast<int>(precomputed.first_cell);
        const int q_point       = (cell_in_color - data->cell_range.first) * n_q_points + q;

        // all entries loaded, the off-diagonal ones of Cartesian cells zeroed
        const unsigned int index = precomputed.inv_jacobian_index(cell_in_color, q);
        const bool         is_cartesian =
          precomputed.cell_type(cell_in_color) ==
          ::dealii::internal::MatrixFreeFunctions::cartesian;
        Number inv_jac[dim][dim];
        for (unsigned int d_1 = 0; d_1 < dim; ++d_1)
          for (unsigned int d_2 = 0; d_2 < dim; ++d_2)
            {
              const Number value  = precomputed.inv_jacobian(index, d_1, d_2);
              inv_jac[d_1][d_2] = (d_1 == d_2 || !is_cartesian) ? value : Number(0);
            }

        Tensor<2, dim, Number> grad_u, grad_du;
        for (unsigned int c = 0; c < dim; ++c)
          for (unsigned int d_1 = 0; d_1 < dim; ++d_1)
            {
              Number sum_u = 0., sum_du = 0.;
              for (unsigned int d_2 = 0; d_2 < dim; ++d_2)
                {
                  sum_u += inv_jac[d_2][d_1] * grad_u_ref(q_point, d_2, c);
                  sum_du += inv_jac[d_2][d_1] * grad_ref[c][d_2];
                }
              grad_u[c][d_1]  = sum_u;
              grad_du[c][d_1] = sum_du;
            }

        const Tensor<2, dim, Number> dP  = material.linearized_stress(grad_u, grad_du);
        const Number                 JxW = precomputed.JxW_value(cell_in_color, q);
        for (unsigned int c = 0; c < dim; ++c)
          for (unsigned int d_1 = 0; d_1 < dim; ++d_1)
            {
              Number sum = 0.;
              for (unsigned int d_2 = 0; d_2 < dim; ++d_2)
                sum += inv_jac[d_1][d_2] * dP[c][d_2];
              flux[c][d_1] = sum * JxW;
            }
      };

      if constexpr (fused)
        {
          fe_eval.evaluate_and_apply_in_reference(EvaluationFlags::gradients,
                                                  reference_operation);
        }
      else
        {
          // as the general branch of evaluate_and_apply_in_reference()
          fe_eval.evaluate(EvaluationFlags::gradients);
          const auto &gradients = data->shared_data[0].gradients;
          data->for_each_quad_point(
            [&](const int &q_point)
            {
              Number grad_ref[dim][dim], flux[dim][dim];
              for (unsigned int c = 0; c < dim; ++c)
                for (unsigned int d = 0; d < dim; ++d)
                  grad_ref[c][d] = gradients(q_point, d, c);
              reference_operation(grad_ref,
                                  static_cast<int>(precomputed.first_cell) +
                                    data->cell_range.first + q_point / static_cast<int>(n_q_points),
                                  q_point % static_cast<int>(n_q_points),
                                  flux);
              for (unsigned int c = 0; c < dim; ++c)
                for (unsigned int d = 0; d < dim; ++d)
                  gradients(q_point, d, c) = flux[c][d];
            });
        }

      fe_eval.integrate(EvaluationFlags::gradients);
      fe_eval.distribute_local_to_global(dst);
    }

  private:
    Material             material;
    DeviceVector<Number> u;
  };



  // The linearized form at one quadrature point, at the data stored by
  // evaluate_residual_and_linearize(), for MatrixFreeTools::compute_diagonal().
  template <int dim, int fe_degree, int n_q_points_1d, typename Number, typename Material>
  class ElasticityLinearizedOperatorQuad
  {
  public:
    static constexpr unsigned int n_q_points = Utilities::pow(n_q_points_1d, dim);

    using Linearization = MaterialLinearization<dim, Number, Material>;
    using StoredData    = QuadraturePointData<Number, typename Linearization::Data>;

    DEAL_II_HOST_DEVICE
    ElasticityLinearizedOperatorQuad(const Material &material, const StoredData &stored)
      : material(material)
      , stored(stored)
    {}

    DEAL_II_HOST_DEVICE void
    operator()(Portable::FEEvaluation<dim, fe_degree, n_q_points_1d, dim, Number> *fe_eval,
               const int                                                           q_point) const
    {
      const std::size_t point =
        static_cast<std::size_t>(fe_eval->get_current_cell_index()) * n_q_points + q_point;
      fe_eval->submit_gradient(Linearization::linearized_stress(material,
                                                                stored.get(point),
                                                                fe_eval->get_gradient(q_point)),
                               q_point);
    }

  private:
    Material   material;
    StoredData stored;
  };

} // namespace Portable

DEAL_II_NAMESPACE_CLOSE

#endif
