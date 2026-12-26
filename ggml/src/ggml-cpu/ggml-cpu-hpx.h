#pragma once

// The threads of a graph as HPX threads, for GGML_HPX (see ggml-cpu-hpx.cpp)

#ifdef __cplusplus
extern "C" {
#endif

// runs f(data, ith) for ith from 0 to n_threads - 1, all at the same time
void ggml_hpx_parallel(int n_threads, void (*f)(void *, int), void * data);

// lets other HPX threads run on this worker thread
void ggml_hpx_yield(void);

#ifdef __cplusplus
}
#endif
