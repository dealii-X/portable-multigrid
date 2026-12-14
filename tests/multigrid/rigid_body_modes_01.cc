// rigid_body_modes() of tangent_muelu.h against
// DoFTools::extract_rigid_body_modes(): hexahedra (FE_Q, MappingQ) and
// tetrahedra (FE_SimplexP, MappingFE) of degree 1 (one pass over the vertices)
// and 2 (DoFTools), on a shifted and sheared mesh.

#include <deal.II/base/mpi.h>

#include <deal.II/distributed/shared_tria.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/mapping_fe.h>
#include <deal.II/fe/mapping_q.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>

#include <string>

#include "../tests.h"

#include "../../source/newton_elasticity/tangent_muelu.h"

using namespace dealii;

constexpr int dim = 3;

void
test(const std::string &name, const bool simplex, const unsigned int degree)
{
  parallel::shared::Triangulation<dim> tria(MPI_COMM_WORLD);
  if (simplex)
    GridGenerator::subdivided_hyper_cube_with_simplices(tria, 3);
  else
    GridGenerator::subdivided_hyper_cube(tria, 3);
  // away from the origin and not aligned with the axes
  GridTools::transform(
    [](const Point<dim> &p) {
      return Point<dim>(0.4 + p[0] + 0.3 * p[1], -0.7 + p[1] - 0.2 * p[2], 1.1 + p[2] + 0.1 * p[0]);
    },
    tria);

  std::unique_ptr<FiniteElement<dim>> fe_scalar;
  std::unique_ptr<Mapping<dim>>       mapping;
  if (simplex)
    {
      fe_scalar = std::make_unique<FE_SimplexP<dim>>(degree);
      mapping   = std::make_unique<MappingFE<dim>>(FE_SimplexP<dim>(1));
    }
  else
    {
      fe_scalar = std::make_unique<FE_Q<dim>>(degree);
      mapping   = std::make_unique<MappingQ<dim>>(1);
    }
  DoFHandler<dim> dof_handler(tria);
  dof_handler.distribute_dofs(FESystem<dim>(*fe_scalar, dim));

  const auto modes     = rigid_body_modes(*mapping, dof_handler);
  const auto reference = DoFTools::extract_rigid_body_modes(*mapping, dof_handler);

  double difference = 0.;
  for (unsigned int m = 0; m < reference.size(); ++m)
    {
      AssertDimension(modes[m].size(), reference[m].size());
      for (unsigned int i = 0; i < reference[m].size(); ++i)
        difference = std::max(difference, std::abs(modes[m][i] - reference[m][i]));
    }
  difference = Utilities::MPI::max(difference, MPI_COMM_WORLD);

  deallog << name << " degree " << degree << ", dofs = " << dof_handler.n_dofs() << ", "
          << modes.size() << " modes: " << (difference < 1e-14 ? "OK" : "difference") << std::endl;
}



int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  mpi_initlog();

  for (const unsigned int degree : {1u, 2u})
    {
      test("hexahedra", false, degree);
      test("tetrahedra", true, degree);
    }
}
