// Copyright (c) 2026 TheHPXProject
//
// SPDX-License-Identifier: MIT

#include "shared_prefixes.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

size_t common_prefix_length(const std::vector<llama_token> & a, const std::vector<llama_token> & b) {
    const size_t n = std::min(a.size(), b.size());
    return static_cast<size_t>(std::mismatch(a.begin(), a.begin() + static_cast<std::ptrdiff_t>(n), b.begin()).first -
                               a.begin());
}

shared_prefixes::shared_prefixes(llama_context * ctx, const kv_cache_access & cache, size_t limit) :
    ctx_(ctx), cache_(cache), limit_(limit) {}

size_t shared_prefixes::usable(size_t common, const std::vector<llama_token> & prompt) {
    const size_t n = prompt.empty() ? 0 : std::min(common, prompt.size() - 1);
    return n < min_tokens ? 0 : n;
}

size_t shared_prefixes::find(const std::vector<llama_token> & prompt, size_t & n) const {
    size_t best = 0;
    n           = 0;
    for (size_t i = 0; i < kept_.size(); i++) {
        const size_t m = usable(common_prefix_length(kept_[i].tokens, prompt), prompt);
        const bool   shorter = m != 0 && m == n && kept_[i].tokens.size() < kept_[best].tokens.size();
        if (m > n || shorter) {
            best = i;
            n    = m;
        }
    }
    return best;
}

size_t shared_prefixes::kept(const std::vector<llama_token> & prompt) const {
    size_t n = 0;
    find(prompt, n);
    return n;
}

size_t shared_prefixes::in_recent(const std::string & session, const std::vector<llama_token> & prompt) const {
    size_t n = 0;
    for (const recent_prompt & r : recent_) {
        if (!session.empty() && r.session == session) continue;
        const size_t common = common_prefix_length(r.tokens, prompt);
        // Without both sessions: a prompt that continues the other one may be
        // the same conversation
        const bool other_session = !session.empty() && !r.session.empty();
        if (!other_session && common == r.tokens.size()) continue;
        n = std::max(n, usable(common, prompt));
    }
    return n;
}

void shared_prefixes::remember(const std::string & session, const std::vector<llama_token> & prompt) {
    // Two for each beginning that can be kept, so that the kinds of prompts
    // may alternate
    if (recent_.size() >= 2 * limit_) recent_.pop_front();
    recent_.push_back({ session, prompt });
}

void shared_prefixes::save(llama_seq_id seq_id, const std::vector<llama_token> & tokens, size_t n) {
    // Whole rows of tiles only: the rest of the last row is computed with the
    // prompt
    if (cache_.has_tiles()) n -= n % session_tile;
    if (n < min_tokens || n > tokens.size()) {
        throw std::runtime_error("a shared beginning can't have " + std::to_string(n) + " tokens");
    }

    // before the new one is made, so that there are never more than limit_
    if (kept_.size() >= limit_) {
        kept_.erase(std::min_element(kept_.begin(), kept_.end(),
                                     [](const prefix & a, const prefix & b) { return a.used < b.used; }));
    }

    prefix p;
    p.tokens.assign(tokens.begin(), tokens.begin() + static_cast<std::ptrdiff_t>(n));
    p.used = ++uses_;
    if (cache_.has_tiles()) {
        p.tiles.push_back(cache_.read(seq_id, 0, static_cast<uint32_t>(n)));
    } else {
        const auto end = static_cast<llama_pos>(n);
        p.state.resize(llama_state_seq_get_size_range(ctx_, seq_id, 0, end));
        const size_t written =
            llama_state_seq_get_data_range(ctx_, p.state.data(), p.state.size(), seq_id, 0, end);
        if (written == 0 || written != p.state.size()) {
            throw std::runtime_error("the cells of a shared beginning can't be read");
        }
    }

    kept_.push_back(std::move(p));
}

size_t shared_prefixes::load(llama_seq_id seq_id, const std::vector<llama_token> & prompt) {
    size_t       n = 0;
    const size_t i = find(prompt, n);
    if (n == 0) return 0;

    prefix &             p   = kept_[i];
    const llama_memory_t mem = llama_get_memory(ctx_);
    try {
        if (cache_.has_tiles()) {
            cache_.append(seq_id, p.tiles);
        } else if (llama_state_seq_set_data(ctx_, p.state.data(), p.state.size(), seq_id) != p.state.size()) {
            throw std::runtime_error("the cells of a shared beginning can't be written");
        }
        // only the first part of it may fit
        if (n < p.tokens.size() && !llama_memory_seq_rm(mem, seq_id, static_cast<llama_pos>(n), -1)) {
            throw std::runtime_error("the end of a shared beginning can't be removed");
        }
        if (llama_memory_seq_pos_max(mem, seq_id) + 1 != static_cast<llama_pos>(n)) {
            throw std::runtime_error("the sequence doesn't have the shared beginning");
        }
    } catch (...) {
        llama_memory_seq_rm(mem, seq_id, -1, -1);
        throw;
    }
    p.used = ++uses_;
    return n;
}
