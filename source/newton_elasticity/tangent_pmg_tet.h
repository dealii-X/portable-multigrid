#ifndef newton_elasticity_tangent_pmg_tet_h
#define newton_elasticity_tangent_pmg_tet_h

// TangentPMG on tetrahedra: levels of degree p, p - 1, ..., 1, each a
// TetElasticityTangentLevelOperator, TetPolynomialTransfer between them,
// No AMG on degree 1 yet.

#include <deal.II/fe/fe_simplex_p.h>

#include "multigrid/portable_tet_polynomial_transfer.h"
#include "operators/portable_tet_elasticity_tangent_level_operator.h"
#include "tangent_pmg.h"

DEAL_II_NAMESPACE_OPEN

template <typename Number, typename Material>
struct TetTangentLevels
{
  static constexpr int dim = 3;

  using VectorType = LinearAlgebra::distributed::Vector<Number, MemorySpace::Default>;

  template <int fe_degree>
  using Operator = Portable::TetElasticityTangentLevelOperator<fe_degree, Number, Material>;

  template <int p_coarse, int p_fine>
  using Transfer = Portable::TetPolynomialTransfer<p_coarse, p_fine, Number>;

  template <int fe_degree>
  static std::integral_constant<int, fe_degree>
  degree_of(const Operator<fe_degree> &);

  static constexpr int
  coarse_degree(const int fe_degree)
  {
    return fe_degree - 1;
  }

  static std::unique_ptr<FESystem<dim>>
  make_fe(const unsigned int fe_degree)
  {
    return std::make_unique<FESystem<dim>>(FE_SimplexP<dim>(fe_degree), dim);
  }

  static constexpr bool has_amg = false;
};



template <typename Number, typename Material>
using TetTangentPMG = TangentPMG<3, Number, Material, TetTangentLevels<Number, Material>>;

DEAL_II_NAMESPACE_CLOSE

#endif
