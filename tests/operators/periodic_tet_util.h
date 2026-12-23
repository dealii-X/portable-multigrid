#ifndef tests_periodic_tet_util_h
#define tests_periodic_tet_util_h

// A periodic box of tetrahedra on a parallel::fullydistributed::Triangulation

#include <deal.II/distributed/fully_distributed_tria.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/tria.h>
#include <deal.II/grid/tria_description.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/vector.h>

#include <cmath>
#include <random>
#include <utility>
#include <vector>

#include "deformed_mesh_util.h"

namespace periodic_tet_test
{
  using namespace dealii;

  constexpr int dim = 3;

  // the faces at 0 and 1 in direction d have the boundary ids first_id + 2 d
  // and first_id + 2 d + 1: not 0, the id of the outer faces of ghost cells
  constexpr types::boundary_id first_id = 1;

  // 5 tetrahedra per cell of an n x n x n grid, n even (the diagonals of
  // opposite faces match), moved by a displacement of period 1; blocks of
  // consecutive cells per rank. permuted: the vertices of each cell in a random
  // even permutation, for all orientations of the faces.
  inline void
  create_box(parallel::fullydistributed::Triangulation<dim> &tria,
             const unsigned int                              n,
             const bool                                      permuted = false)
  {
    Triangulation<dim> serial;
    GridGenerator::subdivided_hyper_cube_with_simplices(serial, n, 0., 1., true);
    if (permuted)
      {
        auto [vertices, cells, subcell_data] = GridTools::get_coarse_mesh_description(serial);
        std::minstd_rand random(1);
        for (auto &cell : cells)
          for (unsigned int k = 0; k < 4; ++k)
            {
              // a cycle of three vertices
              const unsigned int fixed = random() % 4;
              std::swap(cell.vertices[(fixed + 1) % 4], cell.vertices[(fixed + 2) % 4]);
              std::swap(cell.vertices[(fixed + 2) % 4], cell.vertices[(fixed + 3) % 4]);
            }
        serial.clear();
        serial.create_triangulation(vertices, cells, subcell_data);
      }
    for (const auto &face : serial.active_face_iterators())
      if (face->at_boundary())
        face->set_boundary_id(face->boundary_id() + first_id);
    GridTools::transform(
      [](const Point<dim> &p)
      {
        Point<dim> result = p;
        for (unsigned int d = 0; d < dim; ++d)
          result[d] += 0.03 * std::sin(2. * numbers::PI * p[(d + 1) % dim] + d);
        return result;
      },
      serial);

    const unsigned int n_ranks = Utilities::MPI::n_mpi_processes(tria.get_mpi_communicator());
    for (const auto &cell : serial.active_cell_iterators())
      cell->set_subdomain_id(cell->active_cell_index() * n_ranks / serial.n_active_cells());

    // of serial: the cells behind the periodic faces become ghost cells
    const auto add_periodicity = [](Triangulation<dim> &triangulation)
    {
      std::vector<GridTools::PeriodicFacePair<Triangulation<dim>::cell_iterator>> pairs;
      for (unsigned int d = 0; d < dim; ++d)
        GridTools::collect_periodic_faces(
          triangulation, first_id + 2 * d, first_id + 2 * d + 1, d, pairs);
      triangulation.add_periodicity(pairs);
    };
    add_periodicity(serial);
    tria.create_triangulation(
      TriangulationDescription::Utilities::create_description_from_triangulation(
        serial, tria.get_mpi_communicator()));
    add_periodicity(tria);
  }



  // periodicity in all directions, zero at the vertex at the centre; every
  // stride-th of the other DoFs without a constraint is prescribed
  template <typename Number>
  void
  make_constraints(const DoFHandler<dim>     &dof_handler,
                   const unsigned int         stride,
                   AffineConstraints<Number> &constraints,
                   IndexSet                  &prescribed)
  {
    const IndexSet relevant = DoFTools::extract_locally_relevant_dofs(dof_handler);
    constraints.reinit(dof_handler.locally_owned_dofs(), relevant);
    for (unsigned int d = 0; d < dim; ++d)
      DoFTools::make_periodicity_constraints(
        dof_handler, first_id + 2 * d, first_id + 2 * d + 1, d, constraints);

    Point<dim> centre;
    for (unsigned int d = 0; d < dim; ++d)
      centre[d] = 0.5 + 0.03 * std::sin(numbers::PI + d);
    for (const auto &cell : dof_handler.active_cell_iterators())
      if (!cell->is_artificial())
        for (const unsigned int v : cell->vertex_indices())
          if (cell->vertex(v).distance(centre) < 1e-10)
            for (unsigned int c = 0; c < dim; ++c)
              if (!constraints.is_constrained(cell->vertex_dof_index(v, c)))
                constraints.add_line(cell->vertex_dof_index(v, c));
    constraints.close();

    prescribed = IndexSet(dof_handler.n_dofs());
    const auto all_constraints =
      deformed_mesh_test::gather_constraints(constraints, dof_handler.locally_owned_dofs());
    if (stride > 0)
      for (types::global_dof_index i = 0; i < dof_handler.n_dofs(); i += stride)
        if (!all_constraints.is_constrained(i) && relevant.is_element(i))
          prescribed.add_index(i);
  }



  // the values of all ranks on every rank, and back
  template <typename VectorType>
  Vector<double>
  to_host(const VectorType &vec, const IndexSet &owned)
  {
    LinearAlgebra::ReadWriteVector<double> rw(owned);
    rw.import_elements(vec, VectorOperation::insert);
    Vector<double> host(owned.size());
    for (const auto i : owned)
      host[i] = rw(i);
    Utilities::MPI::sum(host, MPI_COMM_WORLD, host);
    return host;
  }

  template <typename VectorType>
  void
  to_device(VectorType &vec, const Vector<double> &host, const IndexSet &owned)
  {
    LinearAlgebra::ReadWriteVector<double> rw(owned);
    for (const auto i : owned)
      rw(i) = host[i];
    vec.import_elements(rw, VectorOperation::insert);
  }

  inline IndexSet
  gather_index_set(const IndexSet &indices, const IndexSet &owned)
  {
    IndexSet result(owned.size());
    for (const auto &values :
         Utilities::MPI::all_gather(MPI_COMM_WORLD, (indices & owned).get_index_vector()))
      for (const auto i : values)
        result.add_index(i);
    return result;
  }
} // namespace periodic_tet_test

#endif
