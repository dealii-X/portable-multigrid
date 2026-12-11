// Timing of the vmult variants of Portable LaplaceOperator (BK3, the batched
// FEEvaluation ones and deal.II's) on 3d meshes of growing size. One
// translation unit per degree (instantiations.cmake): only the degrees of the
// CMake variable ABSTRACTED_BATCHED_LAPLACE_DEGREES are compiled, all of them
// (1 to 9) by default; LaplaceProblem lives in
// abstracted_batched_laplace.templates.h.

#include <deal.II/base/exceptions.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/utilities.h>

#include <iostream>
#include <sstream>
#include <string>

#include "abstracted_batched_laplace.h"

// the degrees compiled (instantiations.cmake), all by default
#ifndef ABSTRACTED_BATCHED_LAPLACE_DEGREE_1
#  define ABSTRACTED_BATCHED_LAPLACE_DEGREE_1 1
#endif
#ifndef ABSTRACTED_BATCHED_LAPLACE_DEGREE_2
#  define ABSTRACTED_BATCHED_LAPLACE_DEGREE_2 1
#endif
#ifndef ABSTRACTED_BATCHED_LAPLACE_DEGREE_3
#  define ABSTRACTED_BATCHED_LAPLACE_DEGREE_3 1
#endif
#ifndef ABSTRACTED_BATCHED_LAPLACE_DEGREE_4
#  define ABSTRACTED_BATCHED_LAPLACE_DEGREE_4 1
#endif
#ifndef ABSTRACTED_BATCHED_LAPLACE_DEGREE_5
#  define ABSTRACTED_BATCHED_LAPLACE_DEGREE_5 1
#endif
#ifndef ABSTRACTED_BATCHED_LAPLACE_DEGREE_6
#  define ABSTRACTED_BATCHED_LAPLACE_DEGREE_6 1
#endif
#ifndef ABSTRACTED_BATCHED_LAPLACE_DEGREE_7
#  define ABSTRACTED_BATCHED_LAPLACE_DEGREE_7 1
#endif
#ifndef ABSTRACTED_BATCHED_LAPLACE_DEGREE_8
#  define ABSTRACTED_BATCHED_LAPLACE_DEGREE_8 1
#endif
#ifndef ABSTRACTED_BATCHED_LAPLACE_DEGREE_9
#  define ABSTRACTED_BATCHED_LAPLACE_DEGREE_9 1
#endif

namespace multigrid
{
  bool                      deform_grid     = false;
  std::vector<unsigned int> cells_per_batch = {0};
} // namespace multigrid

using namespace dealii;

int
main(int argc, char *argv[])
{
  try
    {
      using namespace multigrid;

      Utilities::MPI::MPI_InitFinalize mpi_init(argc, argv, 1);

      unsigned int dimension         = 3;
      unsigned int degree            = numbers::invalid_unsigned_int;
      std::size_t  maxsize           = static_cast<std::size_t>(-1);
      std::size_t  minsize           = 1;
      bool         use_doubling_mesh = true;
      if (argc == 1)
        {
          if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
            std::cout << "Expected at least one argument." << std::endl
                      << "Usage:" << std::endl
                      << "./program dimension degree minsize maxsize doubling deformed "
                      << "cells_per_batch" << std::endl
                      << "cells_per_batch: comma-separated list, e.g. 0,1,2,4 "
                      << "(0: the default rule), all timed on the same mesh" << std::endl
                      << "The parameters degree to maxsize are integers, "
                      << "the last selects between a square mesh or a doubling mesh" << std::endl;
          return 1;
        }

      if (argc > 1)
        dimension = std::atoi(argv[1]);
      if (argc > 2)
        degree = std::atoi(argv[2]);
      if (argc > 3)
        minsize = std::atoll(argv[3]);
      if (argc > 4)
        maxsize = std::atoll(argv[4]);
      if (argc > 5)
        use_doubling_mesh = argv[5][0] == 'd';
      if (argc > 6)
        deform_grid = argv[6][0] == 'd';
      if (argc > 7)
        {
          cells_per_batch.clear();
          std::stringstream list(argv[7]);
          std::string       entry;
          while (std::getline(list, entry, ','))
            cells_per_batch.push_back(std::stoi(entry));
          AssertThrow(!cells_per_batch.empty(), ExcMessage("Empty cells_per_batch list."));
        }

      dimension = 3;
      AssertThrow(dimension == 2 || dimension == 3, ExcMessage("Dimension must be 2 or 3."));

      if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
        std::cout << "Settings of parameters: " << std::endl
                  << "Number of MPI ranks:            "
                  << Utilities::MPI::n_mpi_processes(MPI_COMM_WORLD) << std::endl
                  << "Dimension:                      " << dimension << std::endl
                  << "Polynomial degree:              " << degree << std::endl
                  << "Minimum size:                   " << minsize << std::endl
                  << "Maximum size:                   " << maxsize << std::endl
                  << "Use doubling mesh:              " << use_doubling_mesh << std::endl
                  << "Deformed mesh:                  " << deform_grid << std::endl
                  << "Cells per batch (0: default):  ";
      if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
        {
          for (const unsigned int batch : cells_per_batch)
            std::cout << ' ' << batch;
          std::cout << std::endl << std::endl;
        }

      switch (degree)
        {
#if ABSTRACTED_BATCHED_LAPLACE_DEGREE_1
          case 1:
            run<1>(minsize, maxsize, use_doubling_mesh);
            break;
#endif
#if ABSTRACTED_BATCHED_LAPLACE_DEGREE_2
          case 2:
            run<2>(minsize, maxsize, use_doubling_mesh);
            break;
#endif
#if ABSTRACTED_BATCHED_LAPLACE_DEGREE_3
          case 3:
            run<3>(minsize, maxsize, use_doubling_mesh);
            break;
#endif
#if ABSTRACTED_BATCHED_LAPLACE_DEGREE_4
          case 4:
            run<4>(minsize, maxsize, use_doubling_mesh);
            break;
#endif
#if ABSTRACTED_BATCHED_LAPLACE_DEGREE_5
          case 5:
            run<5>(minsize, maxsize, use_doubling_mesh);
            break;
#endif
#if ABSTRACTED_BATCHED_LAPLACE_DEGREE_6
          case 6:
            run<6>(minsize, maxsize, use_doubling_mesh);
            break;
#endif
#if ABSTRACTED_BATCHED_LAPLACE_DEGREE_7
          case 7:
            run<7>(minsize, maxsize, use_doubling_mesh);
            break;
#endif
#if ABSTRACTED_BATCHED_LAPLACE_DEGREE_8
          case 8:
            run<8>(minsize, maxsize, use_doubling_mesh);
            break;
#endif
#if ABSTRACTED_BATCHED_LAPLACE_DEGREE_9
          case 9:
            run<9>(minsize, maxsize, use_doubling_mesh);
            break;
#endif
          default:
            AssertThrow(false,
                        ExcMessage("Degree " + std::to_string(degree) +
                                   " not compiled, see ABSTRACTED_BATCHED_LAPLACE_DEGREES"));
        }
    }
  catch (std::exception &exc)
    {
      std::cerr << std::endl
                << std::endl
                << "----------------------------------------------------" << std::endl;
      std::cerr << "Exception on processing: " << std::endl
                << exc.what() << std::endl
                << "Aborting!" << std::endl
                << "----------------------------------------------------" << std::endl;
      return 1;
    }
  catch (...)
    {
      std::cerr << std::endl
                << std::endl
                << "----------------------------------------------------" << std::endl;
      std::cerr << "Unknown exception!" << std::endl
                << "Aborting!" << std::endl
                << "----------------------------------------------------" << std::endl;
      return 1;
    }


  return 0;
}
