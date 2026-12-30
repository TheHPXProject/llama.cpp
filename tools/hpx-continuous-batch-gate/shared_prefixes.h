// Copyright (c) 2026 TheHPXProject
//
// SPDX-License-Identifier: MIT

// The beginnings that the prompts of different sessions have in common, for
// instance the instructions and tools of an agent. An engine keeps a copy of
// their cells in the KV cache outside of the cache, and puts it into the
// sequence of a new request, so that the model computes only the rest of its
// prompt. They are found by comparing tokens: nobody has to name them.
//
// Only for the thread that uses the context.

#pragma once

#include "kv_cache_access.h"
#include "llama.h"
#include "session_parts.h"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <string>
#include <vector>

class shared_prefixes {
public:
    // A beginning counts from this many tokens on, and a longer one is worth
    // keeping beside a shorter one if it has this many more. The templates of
    // all prompts have a few tokens in common.
    static constexpr size_t min_tokens = 64;

    // Keeps at most `limit` beginnings (> 0). `cache` has to stay valid.
    shared_prefixes(llama_context * ctx, const kv_cache_access & cache, size_t limit);

    // How many of the first tokens of `prompt` could come from a prompt that
    // begins with the same `common` tokens: at least one has to be computed,
    // for the logits. 0 if they are too few.
    static size_t usable(size_t common, const std::vector<llama_token> & prompt);

    // What load would give for this prompt
    size_t kept(const std::vector<llama_token> & prompt) const;

    // The prompts of the last requests, of which only the tokens are
    // remembered: what this one has in common with one of them (as usable).
    // The history of a conversation isn't a beginning for others, so this
    // leaves out prompts of the same session. If one of the two has no session
    // (empty), it leaves out those that this prompt continues or repeats, as
    // the next turn of a conversation does.
    size_t in_recent(const std::string & session, const std::vector<llama_token> & prompt) const;
    void remember(const std::string & session, const std::vector<llama_token> & prompt);

    // Keeps the first n tokens of a sequence whose cache has at least these;
    // `tokens` are the sequence's. First drops the beginning that wasn't used
    // for the longest time if there are too many, which is gone also if the
    // cells can't be read then. Throws std::runtime_error.
    void save(llama_seq_id seq_id, const std::vector<llama_token> & tokens, size_t n);

    // Puts what fits best into an empty sequence, which has the first tokens
    // of the prompt then: as many as returned, 0 if nothing fits. Throws
    // std::runtime_error, and the sequence is empty then.
    size_t load(llama_seq_id seq_id, const std::vector<llama_token> & prompt);

private:
    struct prefix {
        std::vector<llama_token>  tokens;
        // the cells: as tiles (one part), or as llama.cpp's sequence state
        std::vector<session_part> tiles;
        session_bytes             state;
        uint64_t                  used = 0;
    };

    struct recent_prompt {
        std::string              session;
        std::vector<llama_token> tokens;
    };

    // The index of the one that fits best, and how many tokens of it do. Of
    // several that give the same, it is the shortest: load copies all of it.
    size_t find(const std::vector<llama_token> & prompt, size_t & n) const;

    llama_context *                      ctx_;
    const kv_cache_access &              cache_;
    size_t                               limit_;
    uint64_t                             uses_ = 0;
    std::vector<prefix>                  kept_;
    std::deque<recent_prompt>            recent_;
};

// How many tokens the two have in common at their beginning
size_t common_prefix_length(const std::vector<llama_token> & a, const std::vector<llama_token> & b);
