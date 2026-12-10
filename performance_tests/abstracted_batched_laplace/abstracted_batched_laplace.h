// Declarations shared by program.cc and the per-degree translation units of
// abstracted_batched_laplace.templates.h.

#ifndef abstracted_batched_laplace_h
#define abstracted_batched_laplace_h

#include <cstddef>
#include <vector>

namespace multigrid
{
  // set from the 6th command line argument: 'd' deforms the mesh so that all
  // cells are general ones (per-point geometry in every variant)
  extern bool deform_grid;
  // cells per batch of the batched variants, 0: LaplaceOperator's default;
  // all variants are timed for each entry on the same mesh and operator
  extern std::vector<unsigned int> cells_per_batch;

  // LaplaceProblem<3, fe_degree>::run()
  template <int fe_degree>
  void
  run(const std::size_t min_size, const std::size_t max_size, const bool use_doubling_mesh);
} // namespace multigrid

#endif
