// token_guesser_test.cpp: the guesses of token_guesser, without a model.

#include "token_guesser.h"

#include <cstdio>
#include <vector>

using tokens = std::vector<llama_token>;

int main() {
    int failed = 0;
    const auto check = [&failed](const char * what, const tokens & guess,
                                 const tokens & expected) {
        if (guess != expected) {
            std::printf("FAIL: %s\n", what);
            failed++;
        }
    };

    token_guesser g;
    check("empty text", g.guess({}, 4), {});
    check("short text", g.guess({1, 2}, 4), {});
    check("nothing matches", g.guess({1, 2, 3, 4, 5}, 4), {});
    check("two tokens aren't enough", g.guess({1, 2, 9, 8, 1, 2}, 4), {});
    check("three tokens", g.guess({1, 2, 3, 9, 8, 1, 2, 3}, 2), {9, 8});
    check("no guesses wanted", g.guess({1, 2, 3, 9, 1, 2, 3}, 0), {});
    check("the last match", g.guess({1, 2, 3, 7, 1, 2, 3, 8, 1, 2, 3}, 1), {8});
    check("the longest match",
          g.guess({5, 1, 2, 3, 7, 6, 1, 2, 3, 8, 5, 1, 2, 3}, 1), {7});
    check("a match that overlaps the end", g.guess({4, 4, 4, 4}, 3), {4});

    g.remember({1, 2, 3, 20, 21});
    check("a reply", g.guess({1, 2, 3}, 4), {20, 21});
    check("the text before a reply", g.guess({1, 2, 3, 9, 1, 2, 3}, 1), {9});
    check("the end of a reply", g.guess({3, 20, 21}, 4), {});
    g.remember({1, 2, 3, 30});
    check("the newest reply", g.guess({1, 2, 3}, 4), {30});
    g.remember({});
    check("an empty reply", g.guess({1, 2, 3}, 4), {30});
    for (int i = 0; i < 64; i++) g.remember({40, 41, 42, 43});
    check("a forgotten reply", g.guess({1, 2, 3}, 4), {});

    std::printf("TOKEN_GUESSER_TEST: %s\n", failed == 0 ? "PASS" : "FAIL");
    return failed == 0 ? 0 : 1;
}
