#pragma once

// The threads of a graph as HPX threads, for GGML_HPX (see ggml-cpu-hpx.cpp)

#ifdef __cplusplus
extern "C" {
#endif

// calls start(data, n) once with the number of threads there will be, then runs
// f(data, ith) for ith from 0 to n - 1, all at the same time. n is n_threads,
// or the number of HPX's worker threads if there are fewer
void ggml_hpx_parallel(int n_threads, void (*start)(void *, int), void (*f)(void *, int), void * data);

// lets other HPX threads run on this worker thread
void ggml_hpx_yield(void);

#ifdef __cplusplus
}
#endif
