// DoFTools::make_periodicity_constraints() for tetrahedra, which is wrong for
// hexahedra (see periodicity_constraints_01): every slave has the component
// and the position, up to the period 1, of its master, and there is one master
// for each class of DoFs at the same periodic position. Also with the vertices
// of the cells numbered at random, as in a mesh file.

#include <deal.II/distributed/fully_distributed_tria.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/mapping_fe.h>

#include <deal.II/grid/grid_tools.h>

#include <array>
#include <cmath>
#include <map>
#include <set>
#include <vector>

#include "../tests.h"

#include "deformed_mesh_util.h"
#include "periodic_tet_util.h"

using namespace dealii;
using namespace periodic_tet_test;

void
test(const unsigned int degree, const unsigned int n, const bool permuted)
{
  parallel::fullydistributed::Triangulation<dim> triangulation(MPI_COMM_WORLD);
  create_box(triangulation, n, permuted);

  std::set<unsigned int> orientations;
  for (unsigned int d = 0; d < dim; ++d)
    {
      std::vector<GridTools::PeriodicFacePair<Triangulation<dim>::cell_iterator>> pairs;
      GridTools::collect_periodic_faces(static_cast<const Triangulation<dim> &>(triangulation),
                                        first_id + 2 * d,
                                        first_id + 2 * d + 1,
                                        d,
                                        pairs);
      for (const auto &pair : pairs)
        orientations.insert(pair.orientation);
    }
  const auto all_orientations = Utilities::MPI::compute_set_union(orientations, MPI_COMM_WORLD);

  const FESystem<dim> fe(FE_SimplexP<dim>(degree), dim);
  DoFHandler<dim>     dof_handler(triangulation);
  dof_handler.distribute_dofs(fe);
  const IndexSet owned    = dof_handler.locally_owned_dofs();
  const IndexSet relevant = DoFTools::extract_locally_relevant_dofs(dof_handler);

  AffineConstraints<double> constraints(owned, relevant);
  for (unsigned int d = 0; d < dim; ++d)
    DoFTools::make_periodicity_constraints(
      dof_handler, first_id + 2 * d, first_id + 2 * d + 1, d, constraints);
  constraints.close();

  // component and position of all DoFs
  const MappingFE<dim> mapping(FE_SimplexP<dim>(1));
  const auto           points = DoFTools::map_dofs_to_support_points(mapping, dof_handler);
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

  // the number of DoFs less the one of different positions modulo 1
  std::set<std::array<long long, dim + 1>> positions;
  for (const auto i : owned)
    {
      std::array<long long, dim + 1> key;
      for (unsigned int d = 0; d < dim; ++d)
        key[d] = (std::llround(points.at(i)[d] * 1e8) + 100000000) % 100000000;
      key[dim] = components.at(i);
      positions.insert(key);
    }
  for (const auto &other :
       Utilities::MPI::all_gather(MPI_COMM_WORLD,
                                  std::vector<std::array<long long, dim + 1>>(positions.begin(),
                                                                              positions.end())))
    positions.insert(other.begin(), other.end());
  const unsigned int n_expected = dof_handler.n_dofs() - positions.size();
  const unsigned int n_slaves =
    deformed_mesh_test::gather_constraints(constraints, owned).n_constraints();

  deallog << "degree = " << degree << ", grid = " << n << "^" << dim << ", face orientations";
  for (const auto orientation : all_orientations)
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

  for (unsigned int degree = 1; degree <= 3; ++degree)
    for (const bool permuted : {false, true})
      test(degree, 4, permuted);
}
