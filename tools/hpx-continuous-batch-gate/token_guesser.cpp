#include "token_guesser.h"

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <utility>

namespace {

// How many tokens at the end of the text have to match. Fewer than 3 are
// often followed by something else, more than 5 don't improve the guesses.
constexpr std::ptrdiff_t shortest_match = 3;
constexpr std::ptrdiff_t longest_match  = 5;

constexpr std::size_t max_replies = 64;

}  // namespace

std::vector<llama_token> token_guesser::guess(
        const std::vector<llama_token> & text, std::size_t max_tokens) const {
    const auto size = static_cast<std::ptrdiff_t>(text.size());
    if (max_tokens == 0) return {};

    for (std::ptrdiff_t n = std::min(longest_match, size);
         n >= shortest_match; --n) {
        std::vector<llama_token> found;
        const auto look_up = [&](const std::vector<llama_token> & in) {
            if (in.empty()) return false;
            // at least one token has to follow the match
            const auto last  = std::prev(in.end());
            const auto match =
                std::find_end(in.begin(), last, text.end() - n, text.end());
            if (match == last) return false;
            const auto next  = match + n;
            const auto count = std::min(
                max_tokens, static_cast<std::size_t>(in.end() - next));
            found.assign(next, next + static_cast<std::ptrdiff_t>(count));
            return true;
        };
        if (look_up(text) ||
            std::any_of(replies_.begin(), replies_.end(), look_up)) {
            return found;
        }
    }
    return {};
}

void token_guesser::remember(std::vector<llama_token> reply) {
    replies_.push_front(std::move(reply));
    if (replies_.size() > max_replies) replies_.pop_back();
}
