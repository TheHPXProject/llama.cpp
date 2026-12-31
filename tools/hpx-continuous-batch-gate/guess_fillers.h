// Fillers for sequences with fewer guesses than others in the same batch.
//
// With a stream of the KV cache for each sequence, llama.cpp computes a batch
// in passes (ubatches), each with equally many tokens of sequences whose ids
// follow each other. Sequences with different numbers of guesses therefore take
// several passes. A device that needs nearly as long for a few tokens as for
// many is faster with one pass and some tokens more. Equal numbers alone don't
// ensure that: a sequence without tokens, or with a short rest of its prompt,
// parts those around it. So the passes are counted.

#pragma once

#include "llama.h"

#include <cstddef>
#include <vector>

// The number of passes that llama.cpp takes for a batch, by the same rules as
// llama_batch_allocr::split_aligned() and split_equal() with sequential = true.
// rows: the sequence of each token, in the order of the batch. first_pos: the
// position of the first token of each sequence, by id, the others follow without
// a gap; empty if the passes aren't aligned (llama_ubatch_aligned()). llama.cpp
// doesn't align them with a sliding window or several positions for each token:
// the number can be wrong then, and with it the choice of the fillers, which
// costs time but changes no result.
std::size_t count_passes(const std::vector<llama_seq_id> & rows,
                         const std::vector<llama_pos> & first_pos,
                         std::size_t n_ubatch);

struct sequence_guesses {
    llama_seq_id seq_id;
    std::size_t  guesses;    // how many it has
    std::size_t  most;       // how many it can have, with fillers
};

// How many fillers each sequence should get. Sequences whose ids follow each
// other are filled up to the most guesses among them, or not at all if that
// saves no pass or doesn't fit into the batch. rows, first_pos: as above, without
// guesses, which follow in the order of the sequences. max_rows: the most tokens
// in the batch.
std::vector<std::size_t> guess_fillers(
    const std::vector<llama_seq_id> & rows,
    const std::vector<llama_pos> & first_pos,
    const std::vector<sequence_guesses> & sequences, std::size_t max_rows,
    std::size_t n_ubatch);
