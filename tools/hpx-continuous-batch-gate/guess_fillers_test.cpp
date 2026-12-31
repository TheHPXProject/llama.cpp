// guess_fillers_test.cpp: the passes of a batch, and which sequences get
// fillers, without a model.

#include "guess_fillers.h"

#include <cstddef>
#include <cstdio>
#include <vector>

using ids   = std::vector<llama_seq_id>;
using sizes = std::vector<std::size_t>;

int main() {
    int failed = 0;
    const auto check = [&failed](const char * what, bool ok) {
        if (!ok) {
            std::printf("FAIL: %s\n", what);
            failed++;
        }
    };

    check("no tokens", count_passes({}, {}, 32) == 0);
    check("a token each", count_passes({0, 1, 2}, {}, 32) == 1);
    check("1, 4 and 2 tokens", count_passes({0, 1, 2, 1, 1, 1, 2}, {}, 32) == 3);
    check("equally many", count_passes({0, 1, 0, 1, 0, 1}, {}, 32) == 1);
    check("an id is missing", count_passes({0, 2}, {}, 32) == 2);
    check("ids that go down", count_passes({1, 0}, {}, 32) == 2);
    check("a long prompt", count_passes(ids(20, 0), {}, 8) == 3);
    check("full passes", count_passes({0, 1, 2, 0, 1, 2}, {}, 4) == 2);
    check("the last tokens of a prompt, and guesses",
          count_passes({0, 1, 1, 1, 0, 0, 0}, {}, 32) == 2);

    // one token for each sequence, and guesses
    const auto fillers = [](const std::vector<sequence_guesses> & sequences,
                            std::size_t max_rows = 256,
                            std::size_t n_ubatch = 32) {
        ids rows;
        for (const sequence_guesses & s : sequences) rows.push_back(s.seq_id);
        return guess_fillers(rows, {}, sequences, max_rows, n_ubatch);
    };
    check("no sequences", fillers({}).empty());
    check("no guesses", fillers({{0, 0, 7}, {1, 0, 7}}) == sizes{0, 0});
    check("different numbers",
          fillers({{0, 0, 7}, {1, 3, 7}, {2, 1, 7}}) == sizes{3, 0, 2});
    check("the same number", fillers({{0, 3, 7}, {1, 3, 7}}) == sizes{0, 0});
    check("alone", fillers({{4, 3, 7}}) == sizes{0});
    check("an idle sequence between them",
          fillers({{0, 3, 7}, {2, 0, 7}}) == sizes{0, 0});
    check("two groups", fillers({{0, 3, 7}, {1, 0, 7}, {3, 0, 7}, {4, 2, 7}}) ==
                            sizes{0, 3, 2, 0});
    check("no room in the cache of the one in the middle",
          fillers({{0, 3, 7}, {1, 0, 2}, {2, 0, 7}}) == sizes{0, 0, 0});
    check("no room in the cache of the last one",
          fillers({{0, 3, 7}, {1, 0, 7}, {2, 0, 2}}) == sizes{0, 0, 0});
    check("no room in the batch",
          fillers({{0, 3, 7}, {1, 0, 7}}, 7) == sizes{0, 0});
    check("just enough room in the batch",
          fillers({{0, 3, 7}, {1, 0, 7}}, 8) == sizes{0, 3});
    check("no room in a pass",
          fillers({{0, 3, 7}, {1, 0, 7}}, 256, 4) == sizes{0, 0});

    // sequence 1 reads its prompt, and can't have guesses
    const std::vector<sequence_guesses> around = {
        {0, 3, 7}, {1, 0, 0}, {2, 0, 7}};
    check("the last token of a prompt between them",
          guess_fillers({0, 1, 2}, {}, around, 256, 32) == sizes{0, 0, 0});
    check("a longer rest of a prompt between them",
          guess_fillers({0, 1, 1, 1, 1, 2}, {}, around, 256, 32) == sizes{0, 0, 3});

    // aligned passes, of 8 tokens
    check("two full blocks and a rest", count_passes(ids(20, 0), {0}, 8) == 3);
    check("tokens before a full block", count_passes(ids(12, 0), {5}, 8) == 3);
    check("no full block after them", count_passes(ids(10, 0), {5}, 8) == 2);
    const ids others = {0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2};
    check("a full block and other sequences",
          count_passes(others, {4, 0, 4}, 8) == 4);
    check("the same, not aligned", count_passes(others, {}, 8) == 2);
    // The prompt of sequence 1 has 9 tokens. Aligned, the first 8 have a pass of
    // their own, and only the last one can share one with the others: a filler
    // for sequence 0 would add a pass. Not aligned, it saves one.
    ids rows(11, 1);
    rows.front() = 0;
    rows.back()  = 2;
    const std::vector<sequence_guesses> beside = {
        {0, 0, 7}, {1, 0, 0}, {2, 1, 7}};
    check("beside a full block of a prompt",
          guess_fillers(rows, {4, 0, 4}, beside, 256, 8) == sizes{0, 0, 0});
    check("beside a prompt, not aligned",
          guess_fillers(rows, {}, beside, 256, 8) == sizes{1, 0, 0});

    std::printf("GUESS_FILLERS_TEST: %s\n", failed == 0 ? "PASS" : "FAIL");
    return failed == 0 ? 0 : 1;
}
