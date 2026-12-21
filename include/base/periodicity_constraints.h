#ifndef periodicity_constraints_h
#define periodicity_constraints_h

#include <deal.II/base/mpi.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/fe.h>

#include <deal.II/grid/grid_tools.h>

#include <deal.II/lac/affine_constraints.h>

#include <algorithm>
#include <map>
#include <vector>

DEAL_II_NAMESPACE_OPEN

namespace Portable
{
  namespace internal
  {
    // vertex v of face_1 is a translate of vertex result[v] of face_2
    template <int dim, typename FaceIterator>
    std::vector<unsigned int>
    match_periodic_vertices(const FaceIterator &face_1,
                            const FaceIterator &face_2,
                            const unsigned int  direction)
    {
      std::vector<unsigned int> result;
      for (const unsigned int v : face_1->vertex_indices())
        for (const unsigned int w : face_2->vertex_indices())
          {
            Tensor<1, dim> difference = face_1->vertex(v) - face_2->vertex(w);
            difference[direction]     = 0.;
            if (difference.norm() < 1e-6 * face_1->diameter())
              result.push_back(w);
          }
      AssertThrow(result.size() == face_1->n_vertices(),
                  ExcMessage("Opposite periodic faces are not translates of each other"));
      return result;
    }



    // DoF i of the first face is at the position of DoF result[i] of the
    // second one, if their vertices match as in vertex_map
    template <int dim>
    std::vector<unsigned int>
    match_periodic_dofs(const FiniteElement<dim> &fe, const std::vector<unsigned int> &vertex_map)
    {
      const std::vector<Point<dim - 1>> &points = fe.get_unit_face_support_points();
      std::vector<unsigned int>          result;
      for (unsigned int i = 0; i < points.size(); ++i)
        {
          Point<dim - 1> x;
          for (unsigned int v = 0; v < vertex_map.size(); ++v)
            x += GeometryInfo<dim - 1>::d_linear_shape_function(points[i], v) *
                 GeometryInfo<dim - 1>::unit_cell_vertex(vertex_map[v]);
          for (unsigned int j = 0; j < points.size(); ++j)
            if (fe.face_system_to_component_index(i).first ==
                  fe.face_system_to_component_index(j).first &&
                x.distance(points[j]) < 1e-10)
              result.push_back(j);
        }
      AssertThrow(result.size() == points.size(), ExcInternalError());
      return result;
    }



    // calls f(i, j) for the pairs of DoFs on the active children of two
    // opposite faces; child v of a face is the one at its vertex v
    template <typename FaceIterator, typename Function>
    void
    for_each_periodic_dof_pair(const FaceIterator              &face_1,
                               const FaceIterator              &face_2,
                               const std::vector<unsigned int> &vertex_map,
                               const std::vector<unsigned int> &dof_map,
                               const Function                  &f)
    {
      if (face_1->has_children() && face_2->has_children())
        {
          for (unsigned int v = 0; v < vertex_map.size(); ++v)
            for_each_periodic_dof_pair(
              face_1->child(v), face_2->child(vertex_map[v]), vertex_map, dof_map, f);
          return;
        }

      // false for the faces of artificial cells, which may be coarser than in
      // the forest
      const auto get_dofs =
        [&](const FaceIterator &face, std::vector<types::global_dof_index> &dofs)
      {
        dofs.assign(dof_map.size(), numbers::invalid_dof_index);
        if (face->has_children())
          return true;
        face->get_dof_indices(dofs);
        return std::find(dofs.begin(), dofs.end(), numbers::invalid_dof_index) == dofs.end();
      };
      std::vector<types::global_dof_index> dofs_1, dofs_2;
      if (!get_dofs(face_1, dofs_1) || !get_dofs(face_2, dofs_2))
        return;
      AssertThrow(!face_1->has_children() && !face_2->has_children(),
                  ExcMessage("Periodic faces of different refinement are not supported"));
      for (unsigned int i = 0; i < dof_map.size(); ++i)
        f(dofs_1[i], dofs_2[dof_map[i]]);
    }
  } // namespace internal



  // Periodicity in all directions of a box whose faces have the boundary ids
  // 2 d and 2 d + 1: u_s = u_m for the DoFs at the same position up to
  // translation, the master being the smallest index. For hexahedral FE_Q
  // elements and systems of them, without hanging nodes on these faces.
  //
  // Instead of DoFTools::make_periodicity_constraints(): in deal.II 9.9.0-pre
  // it pairs the wrong DoFs inside faces and on lines, from degree 3 on, if
  // the faces are rotated against each other (an assertion in debug mode only).
  //
  // On several ranks after Triangulation::add_periodicity(); complete for the
  // DoFs of the locally owned cells.
  template <int dim, typename number>
  void
  make_periodicity_constraints(const DoFHandler<dim>     &dof_handler,
                               AffineConstraints<number> &constraints)
  {
    const FiniteElement<dim> &fe = dof_handler.get_fe();
    AssertThrow(fe.reference_cell().is_hyper_cube() && fe.has_face_support_points(),
                ExcNotImplemented());

    // classes of equal DoFs: a tree for each, the smallest index at the root
    std::map<types::global_dof_index, types::global_dof_index> parent;
    const auto                                                 root = [&](types::global_dof_index i)
    {
      parent.emplace(i, i);
      while (parent.at(i) != i)
        i = parent.at(i) = parent.at(parent.at(i));
      return i;
    };

    for (unsigned int d = 0; d < dim; ++d)
      {
        std::vector<GridTools::PeriodicFacePair<typename DoFHandler<dim>::cell_iterator>> pairs;
        GridTools::collect_periodic_faces(dof_handler, 2 * d, 2 * d + 1, d, pairs);
        for (const auto &pair : pairs)
          {
            const auto face_1     = pair.cell[0]->face(pair.face_idx[0]);
            const auto face_2     = pair.cell[1]->face(pair.face_idx[1]);
            const auto vertex_map = internal::match_periodic_vertices<dim>(face_1, face_2, d);
            internal::for_each_periodic_dof_pair(
              face_1,
              face_2,
              vertex_map,
              internal::match_periodic_dofs(fe, vertex_map),
              [&](const types::global_dof_index i, const types::global_dof_index j)
              {
                const auto [master, slave] = std::minmax({root(i), root(j)});
                parent.at(slave)           = master;
              });
          }
      }

    std::vector<types::global_dof_index> dofs;
    for (const auto &[i, p] : parent)
      dofs.push_back(i);
    for (const auto i : dofs)
      if (const types::global_dof_index master = root(i); master != i)
        {
          AssertThrow(!constraints.is_constrained(i),
                      ExcMessage("A periodic degree of freedom is already constrained"));
          constraints.add_line(i);
          constraints.add_entry(i, master, number(1));
        }
  }
} // namespace Portable

DEAL_II_NAMESPACE_CLOSE

#endif
