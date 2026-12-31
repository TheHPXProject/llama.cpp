#include "guess_fillers.h"

#include <algorithm>
#include <cstddef>
#include <vector>

namespace {

// Removes the first tokens of each sequence, as many as n says (and sets n to 0)
void take_first(std::vector<llama_seq_id> & rows, std::vector<std::size_t> & n) {
    rows.erase(std::remove_if(rows.begin(), rows.end(),
                   [&n](llama_seq_id s) {
                       std::size_t & left = n[static_cast<std::size_t>(s)];
                       return left != 0 && left-- != 0;
                   }),
               rows.end());
}

}    // namespace

std::size_t count_passes(const std::vector<llama_seq_id> & rows,
                         const std::vector<llama_pos> & first_pos,
                         std::size_t n_ubatch) {
    if (rows.empty()) return 0;

    // the tokens of each sequence that no pass has taken yet
    std::vector<std::size_t> left(
        static_cast<std::size_t>(*std::max_element(rows.begin(), rows.end())) + 1);
    for (const llama_seq_id s : rows) left[static_cast<std::size_t>(s)]++;

    std::vector<llama_seq_id> todo = rows;
    std::size_t               passes = 0;

    // Aligned passes come first: each has a full block of one sequence, from a
    // multiple of n_ubatch on, or the tokens before the first such block
    if (!first_pos.empty()) {
        std::vector<std::size_t> taken(left.size());
        for (std::size_t s = 0; s != left.size(); ++s) {
            if (left[s] == 0) continue;
            const std::size_t over = static_cast<std::size_t>(first_pos[s]) % n_ubatch;
            const std::size_t lead = over == 0 ? 0 : n_ubatch - over;
            if (left[s] < lead + n_ubatch) continue;
            const std::size_t blocks = (left[s] - lead) / n_ubatch;
            passes += blocks + (lead != 0 ? 1 : 0);
            taken[s] = lead + blocks * n_ubatch;
            left[s] -= taken[s];
        }
        take_first(todo, taken);
    }

    while (!todo.empty()) {
        // in the order of the batch, each id has to be the next one
        std::vector<llama_seq_id> together;
        for (const llama_seq_id s : todo) {
            if (!together.empty() && s != together.back() + 1) continue;
            together.push_back(s);
            if (together.size() > n_ubatch) break;
        }
        // equally many of each, until one has no more or the pass is full
        std::size_t each = left[static_cast<std::size_t>(together.front())];
        for (const llama_seq_id s : together) {
            each = std::min(each, left[static_cast<std::size_t>(s)]);
        }
        each = std::min(each,
                        std::max<std::size_t>(n_ubatch / together.size(), 1));
        // the first ones in the batch
        std::vector<std::size_t> taken(left.size());
        for (const llama_seq_id s : together) {
            taken[static_cast<std::size_t>(s)] = each;
            left[static_cast<std::size_t>(s)] -= each;
        }
        take_first(todo, taken);
        passes++;
    }
    return passes;
}

std::vector<std::size_t> guess_fillers(
        const std::vector<llama_seq_id> & rows,
        const std::vector<llama_pos> & first_pos,
        const std::vector<sequence_guesses> & sequences, std::size_t max_rows,
        std::size_t n_ubatch) {
    std::vector<std::size_t> fillers(sequences.size());

    std::size_t n_rows = rows.size();
    for (const sequence_guesses & s : sequences) n_rows += s.guesses;
    if (n_rows == rows.size()) return fillers;    // no guesses to match

    const auto passes_with = [&](const std::vector<std::size_t> & more) {
        std::vector<llama_seq_id> all = rows;
        for (std::size_t i = 0; i != sequences.size(); ++i) {
            all.insert(all.end(), sequences[i].guesses + more[i],
                       sequences[i].seq_id);
        }
        return count_passes(all, first_pos, n_ubatch);
    };

    std::size_t passes = passes_with(fillers);
    for (std::size_t begin = 0, end = 0; begin != sequences.size(); begin = end) {
        // Only sequences whose ids follow each other can share a pass: each
        // such group gets fillers or not
        std::size_t most = 0;
        do {
            most = std::max(most, sequences[end].guesses);
            ++end;
        } while (end != sequences.size() &&
                 sequences[end].seq_id == sequences[end - 1].seq_id + 1);

        std::vector<std::size_t> more = fillers;
        std::size_t              sum  = 0;
        for (std::size_t i = begin; i != end; ++i) {
            if (sequences[i].most < most) continue;
            more[i] = most - sequences[i].guesses;
            sum += more[i];
        }
        if (sum == 0 || n_rows + sum > max_rows) continue;

        if (const std::size_t n = passes_with(more); n < passes) {
            passes  = n;
            fillers = more;
            n_rows += sum;
        }
    }
    return fillers;
}
