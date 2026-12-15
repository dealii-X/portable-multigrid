#ifndef portable_elasticity_operator_dealii_h
#define portable_elasticity_operator_dealii_h

#include <deal.II/base/quadrature_lib.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/mapping_q.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/la_parallel_vector.h>

#include <deal.II/matrix_free/portable_fe_evaluation.h>
#include <deal.II/matrix_free/portable_matrix_free.h>

#include "kernels/portable_local_elasticity_operator.h"

DEAL_II_NAMESPACE_OPEN

namespace Portable
{
  // The operator of ElasticityOperator with deal.II's own cell loop and
  // FEEvaluation (one cell per team) on a Portable::MatrixFree it keeps: the
  // reference of the tests and benchmarks.
  template <int dim,
            int fe_degree,
            typename number,
            typename Material = LinearElasticMaterial<dim, number>,
            int n_q_points_1d = fe_degree + 1>
  class ElasticityOperatorDealii
  {
  public:
    using VectorType = LinearAlgebra::distributed::Vector<number, MemorySpace::Default>;

    ElasticityOperatorDealii(const DoFHandler<dim>           &dof_handler,
                             const AffineConstraints<number> &constraints,
                             const Material                  &material,
                             const bool                       overlap_communication_computation)
      : material(material)
    {
      typename MatrixFree<dim, number>::AdditionalData additional_data;
      additional_data.mapping_update_flags              = update_gradients | update_JxW_values;
      additional_data.overlap_communication_computation = overlap_communication_computation;

      matrix_free.reinit(MappingQ<dim>(fe_degree),
                         dof_handler,
                         constraints,
                         QGauss<1>(n_q_points_1d),
                         additional_data);
    }

    void
    initialize_dof_vector(VectorType &vec) const
    {
      matrix_free.initialize_dof_vector(vec);
    }

    // dst, src: of initialize_dof_vector(), deal.II's loop compares the
    // pointers to the partitioners
    void
    vmult(VectorType &dst, const VectorType &src) const
    {
      dst = 0.;
      matrix_free.cell_loop(LocalOperator(material), src, dst);
      matrix_free.copy_constrained_values(src, dst);
    }

  private:
    using LocalOperator =
      LocalElasticityOperator<dim,
                              fe_degree,
                              n_q_points_1d,
                              number,
                              Material,
                              FEEvaluation<dim, fe_degree, n_q_points_1d, dim, number>>;

    MatrixFree<dim, number> matrix_free;
    Material                material;
  };
} // namespace Portable

DEAL_II_NAMESPACE_CLOSE

#endif
