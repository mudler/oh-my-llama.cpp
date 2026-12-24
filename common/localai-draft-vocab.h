// SPDX-License-Identifier: MIT
// LocalAI: the shortlist of a draft vocabulary trim (patches/0019). The decision
// logic is draft_vocab_policy.h, copied next to this file by prepare.sh.

#pragma once

#include "draft_vocab_policy.h"
#include "llama.h"

#include <vector>

// The ids of the shortlist of `size` ids: control and user-defined tokens, then the lowest ids.
static inline std::vector<llama_token> localai_draft_vocab_ids(const llama_vocab * vocab, int32_t size) {
    const int32_t n = llama_vocab_n_tokens(vocab);
    std::vector<bool> keep(n, false);
    for (llama_token i = 0; i < n; ++i) {
        const auto a = llama_vocab_get_attr(vocab, i);
        keep[i] = (a & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED)) != 0 || llama_vocab_is_eog(vocab, i);
    }
    const auto ids = draft_vocab_policy::shortlist(n, size, keep);
    return std::vector<llama_token>(ids.begin(), ids.end());
}
