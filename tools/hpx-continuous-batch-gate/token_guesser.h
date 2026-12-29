// Guesses the next tokens of a conversation by looking them up.
//
// Agents repeat names of tools, JSON and numbers. The last few tokens of a
// conversation often occurred before, in it or in the reply to another
// request: what followed there is the guess. One step of the model can check
// several guesses, and gains a token for each right one.

#pragma once

#include "llama.h"

#include <cstddef>
#include <deque>
#include <vector>

class token_guesser {
public:
    // Up to max_tokens tokens that may follow the text, none if its end didn't
    // occur before. The longest match counts, then the last one, first in the
    // text and then in the replies.
    std::vector<llama_token> guess(const std::vector<llama_token> & text,
                                   std::size_t max_tokens) const;

    // Keeps a finished reply to look up in, and forgets the oldest one if
    // there are too many.
    void remember(std::vector<llama_token> reply);

private:
    std::deque<std::vector<llama_token>> replies_;    // the newest first
};
