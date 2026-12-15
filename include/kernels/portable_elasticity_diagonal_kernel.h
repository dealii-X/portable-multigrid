#ifndef portable_elasticity_diagonal_kernel_h
#define portable_elasticity_diagonal_kernel_h

#include <deal.II/base/tensor.h>
#include <deal.II/base/utilities.h>

#include <deal.II/matrix_free/portable_matrix_free.h>

#include <Kokkos_Core.hpp>

#include <type_traits>

#include "kernels/portable_local_elasticity_operator.h"
#include "matrix_free_dealii/portable_batched_cell_loop.h"
#include "matrix_free_dealii/portable_batched_tensor_product_kernels.h"

DEAL_II_NAMESPACE_OPEN

namespace Portable
{
  // Diagonal of the linearized elasticity operator without unit vectors. With
  // g_j = J^{-T} e_j and C^c[j][l] = JxW (dP(e_c x g_j) g_l)_c at a point,
  //   D_(i,c) = sum_q sum_{j,l} d_j phi_i d_l phi_i C^c[j][l],
  // and d_j phi_i d_l phi_i is a tensor product of the Hadamard products
  // S.S, S.S', S'.S' of the 1d shape values S and derivatives S'. Both parts
  // are then gradient integrations: the pairs j = l with ("values",
  // "gradients") = (S.S, S'.S') of C^c[m][m], the pairs j < l with
  // (S.S', S.S) of C^c[j][l] + C^c[l][j], {j, l} = the directions other than
  // m (2d: a values integration with S.S' of C^c[0][1] + C^c[1][0]).

  template <typename Material, typename = void>
  struct HasFoldedLinearization : std::false_type
  {};

  template <typename Material>
  struct HasFoldedLinearization<Material, std::void_t<typename Material::FoldedLinearizationData>>
    : std::true_type
  {};

  // The data of a point for its dim^2 tangent evaluations, prepared once:
  // the folded data if the material has it (OgdenMaterial), else the stored
  // data or, at level 0, grad u.
  template <int dim, typename Number, typename Material>
  struct DiagonalLinearization
  {
    using Linearization = MaterialLinearization<dim, Number, Material>;

    static constexpr bool folded        = HasFoldedLinearization<Material>::value;
    static constexpr bool from_solution = Linearization::from_solution;

    DEAL_II_HOST_DEVICE static auto
    prepare(const Material                     &material,
            const Tensor<2, dim, Number>       &grad_u,
            const typename Linearization::Data &data)
    {
      if constexpr (folded && from_solution)
        {
          return material.folded_linearization_data(grad_u);
        }
      else if constexpr (folded)
        {
          return material.folded_linearization_data(data);
        }
      else if constexpr (from_solution)
        {
          return grad_u;
        }
      else
        {
          return data;
        }
    }

    template <typename Prepared>
    DEAL_II_HOST_DEVICE static Tensor<2, dim, Number>
    linearized_stress(const Material               &material,
                      const Prepared               &prepared,
                      const Tensor<2, dim, Number> &G)
    {
      if constexpr (folded)
        {
          return Material::folded_linearized_stress(prepared, G);
        }
      else if constexpr (from_solution)
        {
          return material.linearized_stress(prepared, G);
        }
      else
        {
          return Linearization::linearized_stress(material, prepared, G);
        }
    }
  };



  // S.S, S.S', S'.S' in team memory
  template <typename Number>
  struct SquaredShapeData
  {
    using ViewType =
      Kokkos::View<Number *,
                   MemorySpace::Default::kokkos_space::execution_space::scratch_memory_space,
                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

    ViewType values_values;
    ViewType values_gradients;
    ViewType gradients_gradients;
  };



  // The point operation and integration of the diagonal for a batch of
  // cells: dof handler 0 holds C^c[m][m] in its gradients and the result in
  // its values, dof handler 1 (set up for the same DoFHandler) the
  // off-diagonal pairs in its gradients, after the gradients of u at level 0
  // (from_solution); the two scratch pads are the temporary arrays.
  template <int dim,
            int fe_degree,
            int n_q_points_1d,
            typename Number,
            typename Material,
            typename FEEvaluationType>
  class LocalElasticityDiagonalOperator
  {
  public:
    static constexpr unsigned int n_q_points = Utilities::pow(n_q_points_1d, dim);

    using Linearization      = MaterialLinearization<dim, Number, Material>;
    using StoredData         = QuadraturePointData<Number, typename Linearization::Data>;
    using PointLinearization = DiagonalLinearization<dim, Number, Material>;

    static constexpr bool from_solution = Linearization::from_solution;

    DEAL_II_HOST_DEVICE
    LocalElasticityDiagonalOperator(const Material             &material,
                                    const StoredData           &stored,
                                    const DeviceVector<Number> &u)
      : material(material)
      , stored(stored)
      , u(u)
    {}

    DEAL_II_HOST_DEVICE void
    operator()(const typename FEEvaluationType::data_type *data,
               const SquaredShapeData<Number>             &squared,
               DeviceVector<Number>                       &dst) const
    {
      if (from_solution)
        {
          FEEvaluationType fe_eval_u(data, 1);
          fe_eval_u.read_dof_values(u);
          fe_eval_u.evaluate(EvaluationFlags::gradients);
        }

      const auto &precomputed    = data->precomputed_data[0];
      const auto &diagonal_pairs = data->shared_data[0].gradients;
      const auto &off_diagonal   = data->shared_data[1].gradients;

      data->for_each_quad_point(
        [&](const int &q_point)
        {
          const int cell_in_color = data->cell_range.first + q_point / static_cast<int>(n_q_points);
          const int q             = q_point % static_cast<int>(n_q_points);

          const unsigned int index        = precomputed.inv_jacobian_index(cell_in_color, q);
          const bool         is_cartesian = precomputed.cell_type(cell_in_color) ==
                                    ::dealii::internal::MatrixFreeFunctions::cartesian;
          Number inv_jac[dim][dim];
          for (unsigned int d_1 = 0; d_1 < dim; ++d_1)
            for (unsigned int d_2 = 0; d_2 < dim; ++d_2)
              {
                const Number value = precomputed.inv_jacobian(index, d_1, d_2);
                inv_jac[d_1][d_2]  = (d_1 == d_2 || !is_cartesian) ? value : Number(0);
              }
          const Number JxW = precomputed.JxW_value(cell_in_color, q);

          // level 0: grad u from the reference gradients, read before the
          // off-diagonal pairs overwrite them
          Tensor<2, dim, Number> grad_u;
          if (from_solution)
            {
              for (unsigned int c = 0; c < dim; ++c)
                for (unsigned int d_1 = 0; d_1 < dim; ++d_1)
                  {
                    Number sum = 0.;
                    for (unsigned int d_2 = 0; d_2 < dim; ++d_2)
                      sum += inv_jac[d_2][d_1] * off_diagonal(q_point, d_2, c);
                    grad_u[c][d_1] = sum;
                  }
            }

          const std::size_t point =
            static_cast<std::size_t>(precomputed.first_cell + cell_in_color) * n_q_points + q;
          const auto prepared = PointLinearization::prepare(material, grad_u, stored.get(point));

          // C[c][j][l]
          Number C[dim][dim][dim];
          for (unsigned int c = 0; c < dim; ++c)
            for (unsigned int j = 0; j < dim; ++j)
              {
                Tensor<2, dim, Number> G;
                for (unsigned int d = 0; d < dim; ++d)
                  G[c][d] = inv_jac[j][d];

                const Tensor<2, dim, Number> dP =
                  PointLinearization::linearized_stress(material, prepared, G);

                for (unsigned int l = 0; l < dim; ++l)
                  {
                    Number sum = 0.;
                    for (unsigned int d = 0; d < dim; ++d)
                      sum += dP[c][d] * inv_jac[l][d];
                    C[c][j][l] = JxW * sum;
                  }
              }

          for (unsigned int c = 0; c < dim; ++c)
            for (unsigned int m = 0; m < dim; ++m)
              {
                diagonal_pairs(q_point, m, c) = C[c][m][m];
                if (dim == 3)
                  {
                    const unsigned int j        = (m == 0) ? 1 : 0;
                    const unsigned int l        = (m == 2) ? 1 : 2;
                    off_diagonal(q_point, m, c) = C[c][j][l] + C[c][l][j];
                  }
                else if (dim == 2)
                  {
                    off_diagonal(q_point, m, c) = (m == 0) ? C[c][0][1] + C[c][1][0] : Number(0);
                  }
              }
        });

      integrate(data, squared);

      FEEvaluationType fe_eval(data, 0);
      fe_eval.distribute_local_to_global(dst);
    }

  private:
    DEAL_II_HOST_DEVICE static void
    integrate(const typename FEEvaluationType::data_type *data,
              const SquaredShapeData<Number>             &squared)
    {
      using Evaluator = Copy::Portable::internal::batched::EvaluatorTensorProduct<
        Copy::Portable::internal::evaluate_general,
        dim,
        fe_degree + 1,
        n_q_points_1d,
        Number>;

      const int batch_size = data->batch_size();

      auto no_temp = Kokkos::subview(data->shared_data[0].scratch_pad, Kokkos::make_pair(0, 0));
      // diagonal pairs and, swapped, the off-diagonal ones
      const Evaluator eval_a(data->team_member,
                             squared.values_values,
                             squared.gradients_gradients,
                             typename SquaredShapeData<Number>::ViewType(),
                             no_temp,
                             batch_size);
      const Evaluator eval_b(data->team_member,
                             squared.values_gradients,
                             squared.values_values,
                             typename SquaredShapeData<Number>::ViewType(),
                             no_temp,
                             batch_size);

      const auto &diagonal_pairs = data->shared_data[0].gradients;
      const auto &off_diagonal   = data->shared_data[1].gradients;

      for (unsigned int c = 0; c < dim; ++c)
        {
          auto out = Kokkos::subview(data->shared_data[0].values, Kokkos::ALL, c);
          auto f_a = Kokkos::subview(diagonal_pairs, Kokkos::ALL, Kokkos::ALL, c);
          auto f_b = Kokkos::subview(off_diagonal, Kokkos::ALL, Kokkos::ALL, c);

          if constexpr (dim == 2)
            {
              auto temp =
                Kokkos::subview(data->shared_data[0].scratch_pad,
                                Kokkos::make_pair(0, batch_size * (fe_degree + 1) * n_q_points_1d));

              eval_a.template derivative<1, false, false, false>(
                Kokkos::subview(f_a, Kokkos::ALL, 1), temp);
              eval_a.template value<0, false, false, false>(temp, out);
              eval_a.template value<1, false, false, false>(Kokkos::subview(f_a, Kokkos::ALL, 0),
                                                            temp);
              eval_a.template derivative<0, false, true, false>(temp, out);

              eval_b.template value<1, false, false, false>(Kokkos::subview(f_b, Kokkos::ALL, 0),
                                                            temp);
              eval_b.template value<0, false, true, false>(temp, out);
            }
          else if constexpr (dim == 3)
            {
              auto temp1 = Kokkos::subview(
                data->shared_data[0].scratch_pad,
                Kokkos::make_pair(0, batch_size * n_q_points_1d * n_q_points_1d * (fe_degree + 1)));
              auto temp2 = Kokkos::subview(data->shared_data[1].scratch_pad,
                                           Kokkos::make_pair(0,
                                                             batch_size * (fe_degree + 1) *
                                                               (fe_degree + 1) * n_q_points_1d));

              integrate_gradients<false>(eval_a, f_a, out, temp1, temp2);
              integrate_gradients<true>(eval_b, f_b, out, temp1, temp2);
            }
        }
    }

    // the gradient integration of FEEvaluationImpl in 3d
    template <bool add,
              typename Evaluator,
              typename GradientView,
              typename OutView,
              typename TempView>
    DEAL_II_HOST_DEVICE static void
    integrate_gradients(const Evaluator    &eval,
                        const GradientView &f,
                        const OutView      &out,
                        const TempView     &temp1,
                        const TempView     &temp2)
    {
      eval.template derivative<2, false, false, false>(Kokkos::subview(f, Kokkos::ALL, 2), temp1);
      eval.template value<1, false, false, false>(temp1, temp2);
      eval.template value<2, false, false, false>(Kokkos::subview(f, Kokkos::ALL, 1), temp1);
      eval.template derivative<1, false, true, false>(temp1, temp2);
      eval.template value<0, false, add, false>(temp2, out);
      eval.template value<2, false, false, false>(Kokkos::subview(f, Kokkos::ALL, 0), temp1);
      eval.template value<1, false, false, false>(temp1, temp2);
      eval.template derivative<0, false, true, false>(temp2, out);
    }

    Material             material;
    StoredData           stored;
    DeviceVector<Number> u;
  };



  // ApplyKernel with two dof handlers and the squared shape data, set up once
  // per team: func(data, squared, dst) per batch.
  template <int dim, typename Number, typename Functor>
  struct DiagonalKernel
  {
    using TeamHandle =
      Kokkos::TeamPolicy<MemorySpace::Default::kokkos_space::execution_space>::member_type;
    using PrecomputedArray =
      Kokkos::Array<Copy::Portable::internal::batched::PrecomputedData<dim, Number>,
                    n_max_dof_handlers>;
    using SharedData = Copy::Portable::internal::batched::SharedData<dim, Number>;

    static constexpr unsigned int n_dof_handler = 2;

    static std::size_t
    shmem_size(const PrecomputedArray &precomputed_data, const int batch_size)
    {
      const std::size_t n_shape = precomputed_data[0].shape_values.size();
      return Copy::Portable::internal::batched::shmem_size<dim, Number>(Functor::n_q_points,
                                                                        batch_size,
                                                                        n_dof_handler,
                                                                        precomputed_data) +
             3 * SquaredShapeData<Number>::ViewType::shmem_size(n_shape);
    }

    DEAL_II_HOST_DEVICE void
    operator()(const TeamHandle &team_member) const
    {
      Kokkos::Array<SharedData, n_max_dof_handlers> shared_data;
      shared_data[0].reinit(team_member, Functor::n_q_points, batch_size, precomputed_data[0]);
      shared_data[1].reinit(team_member, Functor::n_q_points, batch_size, precomputed_data[1]);

      const auto        &shape_values    = precomputed_data[0].shape_values;
      const auto        &shape_gradients = precomputed_data[0].shape_gradients;
      const unsigned int n_shape         = shape_values.size();

      using ViewType = typename SquaredShapeData<Number>::ViewType;
      const SquaredShapeData<Number> squared{ViewType(team_member.team_shmem(), n_shape),
                                             ViewType(team_member.team_shmem(), n_shape),
                                             ViewType(team_member.team_shmem(), n_shape)};
      Kokkos::parallel_for(Kokkos::TeamVectorRange(team_member, n_shape),
                           [&](const int i)
                           {
                             const Number s = shape_values[i];
                             const Number g = shape_gradients[i];

                             squared.values_values(i)       = s * s;
                             squared.values_gradients(i)    = s * g;
                             squared.gradients_gradients(i) = g * g;
                           });
      team_member.team_barrier();

      const int n_cells = precomputed_data[0].n_cells;
      for (int batch = team_member.league_rank(); batch * batch_size < n_cells;
           batch += team_member.league_size())
        {
          const int                    first = batch * batch_size;
          const Kokkos::pair<int, int> cell_range(
            first, (first + batch_size < n_cells) ? first + batch_size : n_cells);

          const Copy::Portable::internal::batched::BatchedData<dim, Number> data{
            team_member,
            Functor::n_q_points,
            n_dof_handler,
            cell_range,
            precomputed_data,
            shared_data};

          DeviceVector<Number> nonconstdst = dst;
          func(&data, squared, nonconstdst);
        }
    }

    Functor                    func;
    const PrecomputedArray     precomputed_data;
    const int                  batch_size;
    const DeviceVector<Number> dst;
  };

} // namespace Portable

DEAL_II_NAMESPACE_CLOSE

#endif
