// Portable::make_periodicity_constraints(): every slave has the component and
// the position, up to the period 1, of its master, and there is one master for
// each class of DoFs at the same periodic position. Squares and cubes with
// standard cells, also refined, and two slabs with the periodic faces rotated
// and mirrored against each other in all ways.

#include <deal.II/distributed/tria.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/mapping_q1.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>

#include <map>
#include <set>

#include "../tests.h"

#include "base/periodicity_constraints.h"
#include "deformed_mesh_util.h"

using namespace dealii;
using namespace deformed_mesh_test;

template <int dim>
void
test(const unsigned int degree,
     const unsigned int n,
     const unsigned int n_refinements,
     const int          rotation = -1)
{
  parallel::distributed::Triangulation<dim> triangulation(MPI_COMM_WORLD);
  if constexpr (dim == 3)
    if (rotation >= 0)
      make_rotated_slabs(triangulation, n, rotation);
  if (rotation < 0)
    GridGenerator::subdivided_hyper_cube(triangulation, n, 0., 1., true);

  std::set<unsigned int> orientations;
  for (unsigned int d = 0; d < dim; ++d)
    {
      std::vector<GridTools::PeriodicFacePair<typename Triangulation<dim>::cell_iterator>> pairs;
      GridTools::collect_periodic_faces(triangulation, 2 * d, 2 * d + 1, d, pairs);
      for (const auto &pair : pairs)
        orientations.insert(pair.orientation);
    }
  add_periodicity(triangulation);
  triangulation.refine_global(n_refinements);

  const FESystem<dim> fe(FE_Q<dim>(degree), dim);
  DoFHandler<dim>     dof_handler(triangulation);
  dof_handler.distribute_dofs(fe);
  const IndexSet owned    = dof_handler.locally_owned_dofs();
  const IndexSet relevant = DoFTools::extract_locally_relevant_dofs(dof_handler);

  AffineConstraints<double> constraints(owned, relevant);
  Portable::make_periodicity_constraints(dof_handler, constraints);
  constraints.close();

  // component and position of all DoFs
  const auto points = DoFTools::map_dofs_to_support_points(MappingQ1<dim>(), dof_handler);
  std::map<types::global_dof_index, unsigned int> components;
  std::vector<types::global_dof_index>            indices(fe.n_dofs_per_cell());
  for (const auto &cell : dof_handler.active_cell_iterators())
    if (!cell->is_artificial())
      {
        cell->get_dof_indices(indices);
        for (unsigned int i = 0; i < indices.size(); ++i)
          components[indices[i]] = fe.system_to_component_index(i).first;
      }

  unsigned int n_wrong = 0;
  for (const auto &line : constraints.get_lines())
    {
      bool right = line.entries.size() == 1 && line.entries[0].second == 1. &&
                   components.at(line.index) == components.at(line.entries[0].first);
      for (unsigned int d = 0; right && d < dim; ++d)
        {
          const double distance =
            std::abs(points.at(line.index)[d] - points.at(line.entries[0].first)[d]);
          right = std::min(distance, std::abs(distance - 1.)) < 1e-10;
        }
      n_wrong += !right;
    }

  // with the positions right, this number is reached only by one master each
  const unsigned int n_slabs   = (rotation < 0) ? 1 : 2;
  const unsigned int n_lines   = n * Utilities::pow(2, n_refinements) * degree;
  const unsigned int n_lines_z = n_lines / n * (n + 1 - n_slabs);
  const unsigned int n_expected =
    dim * (Utilities::pow(n_lines + 1, dim - 1) * (n_lines_z + n_slabs) -
           Utilities::pow(n_lines, dim - 1) * (n_lines_z + n_slabs - 1));
  const unsigned int n_slaves = gather_constraints(constraints, owned).n_constraints();

  deallog << "dim = " << dim << ", degree = " << degree << ", cells = " << n << "^" << dim
          << ", refinements = " << n_refinements << ", rotation = " << rotation
          << ", face orientations";
  for (const auto orientation : orientations)
    deallog << " " << orientation;
  deallog << ": " << n_expected << " slaves, "
          << (Utilities::MPI::sum(n_wrong, MPI_COMM_WORLD) == 0 && n_slaves == n_expected ? "OK" :
                                                                                            "wrong")
          << std::endl;
  AssertThrow(
    constraints.is_consistent_in_parallel(Utilities::MPI::all_gather(MPI_COMM_WORLD, owned),
                                          DoFTools::extract_locally_active_dofs(dof_handler),
                                          MPI_COMM_WORLD),
    ExcInternalError());
}



int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi_init(argc, argv, 1);
  MPILogInitAll                    log;

  for (unsigned int degree = 1; degree <= 4; ++degree)
    {
      test<2>(degree, 3, 0);
      test<2>(degree, 3, 1);
      test<3>(degree, 3, 0);
      test<3>(degree, 3, 1, 18);
    }
  // one for each of the 8 orientations
  for (int rotation = 0; rotation < 24; rotation += 3)
    test<3>(4, 3, 0, rotation);
}
