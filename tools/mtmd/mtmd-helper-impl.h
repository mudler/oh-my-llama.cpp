#pragma once

#include "mtmd.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

// mono pcm at rate resampled to target as torchaudio.functional.resample does, see mtmd_helper_init_opt::audio_resample_sinc
std::vector<float> mtmd_helper_resample_sinc(const std::vector<float> & pcm, int32_t rate, int32_t target);

// Drain complete frames in codec batches. Only advance past a batch after it decodes.
template <typename Decode>
bool mtmd_helper_fish_dac_decode(mtmd_gen_audio_type type, size_t n_frames, size_t & n_decoded,
                               bool stream, bool flush, Decode decode) {
    const size_t chunk_frames = type == MTMD_GEN_AUDIO_TYPE_DRAMA3 && n_decoded == 0 ? 1 : 7;
    if (!flush && (!stream || n_frames - n_decoded < chunk_frames)) {
        return true;
    }
    while (n_decoded < n_frames) {
        const size_t n = std::min(n_frames - n_decoded, (size_t) 64);
        if (!decode(n_decoded, n)) {
            return false;
        }
        n_decoded += n;
    }
    return true;
}

// Sophon-TTS-Flash encodes its voices as codec rows, including a bare
// English name for chelsie. A fully qualified name selects that exact row.
template <typename Lookup>
llama_token mtmd_sophon_speaker(const std::string & voice, const std::string & lang, Lookup lookup) {
    const std::string prefix = "<|spk_" + (voice.empty() ? std::string("chelsie") : voice);
    const auto localized = lookup(prefix + (lang == "chinese" ? "_zh|>" : "_en|>"));
    return localized == LLAMA_TOKEN_NULL ? lookup(prefix + "|>") : localized;
}

// The decoder carries state between batches. Match the reference server
// cadence (12.5 frames/s) while leaving reference audio on full windows.
inline size_t mtmd_qwen3tts_window(bool sophon_stream, bool first, size_t full_window) {
    return sophon_stream ? std::min<size_t>(first ? 8 : 10, full_window) : full_window;
}
