// LocalAI: weight streaming hints for the model loader (patches/0061).
#include "localai-stream.h"

#include <atomic>

static std::atomic<bool> g_localai_stream_active{false};

void localai_stream_set_active(bool active) {
    g_localai_stream_active.store(active);
}

bool localai_stream_active(void) {
    return g_localai_stream_active.load();
}
