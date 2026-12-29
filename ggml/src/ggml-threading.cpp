#if defined(GGML_USE_HPX)
#include <hpx/modules/synchronization.hpp>
#endif

#include "ggml-threading.h"
#include <mutex>

#if defined(GGML_USE_HPX)
// an HPX thread that waits for a std::mutex stops its worker thread. This one
// lets other HPX threads run, and works without a running runtime, too
hpx::spinlock ggml_critical_section_mutex;
#else
std::mutex ggml_critical_section_mutex;
#endif

void ggml_critical_section_start() {
    ggml_critical_section_mutex.lock();
}

void ggml_critical_section_end(void) {
    ggml_critical_section_mutex.unlock();
}
