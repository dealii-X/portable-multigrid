#ifndef newton_elasticity_pinned_vertex_h
#define newton_elasticity_pinned_vertex_h

#include <deal.II/base/bounding_box.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/point.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/grid/tria.h>

#include <deal.II/lac/affine_constraints.h>

#include <algorithm>
#include <array>
#include <limits>

// --periodic of the Newton drivers: the vertex with w = 0.

// The vertex closest to point, the first one in x, y, z among equal ones, the
// same on all ranks; not on the box.
template <int dim>
dealii::Point<dim>
find_pinned_vertex(const dealii::Triangulation<dim> &tria,
                   const dealii::BoundingBox<dim>   &box,
                   const dealii::Point<dim>         &point)
{
  using namespace dealii;

  const MPI_Comm comm            = tria.get_mpi_communicator();
  const auto     for_each_vertex = [&](const auto &f)
  {
    for (const auto &cell : tria.active_cell_iterators())
      if (cell->is_locally_owned())
        for (const unsigned int v : cell->vertex_indices())
          f(cell->vertex(v));
  };
  double distance = std::numeric_limits<double>::max();
  for_each_vertex([&](const Point<dim> &x) { distance = std::min(distance, x.distance(point)); });
  distance = Utilities::MPI::min(distance, comm) + 1e-8 * box.side_length(0);

  std::array<double, dim> closest;
  closest.fill(std::numeric_limits<double>::max());
  for_each_vertex(
    [&](const Point<dim> &x)
    {
      std::array<double, dim> candidate;
      for (unsigned int d = 0; d < dim; ++d)
        candidate[d] = x[d];
      if (x.distance(point) <= distance)
        closest = std::min(closest, candidate);
    });
  for (const auto &candidate : Utilities::MPI::all_gather(comm, closest))
    closest = std::min(closest, candidate);

  Point<dim> vertex;
  for (unsigned int d = 0; d < dim; ++d)
    vertex[d] = closest[d];
  for (unsigned int d = 0; d < dim; ++d)
    AssertThrow(std::min(vertex[d] - box.lower_bound(d), box.upper_bound(d) - vertex[d]) >
                  1e-8 * box.side_length(d),
                ExcMessage("--pinned-point: the closest vertex lies on the box"));
  return vertex;
}



// w = 0 at the vertex
template <int dim, typename Number>
void
constrain_pinned_vertex(const dealii::DoFHandler<dim>     &dof_handler,
                        const dealii::BoundingBox<dim>    &box,
                        const dealii::Point<dim>          &vertex,
                        dealii::AffineConstraints<Number> &constraints)
{
  for (const auto &cell : dof_handler.active_cell_iterators())
    if (!cell->is_artificial())
      for (const unsigned int v : cell->vertex_indices())
        if (cell->vertex(v).distance(vertex) < 1e-10 * box.side_length(0))
          for (unsigned int c = 0; c < dim; ++c)
            if (!constraints.is_constrained(cell->vertex_dof_index(v, c)))
              constraints.add_line(cell->vertex_dof_index(v, c));
}

#endif
