#include "jarvis/tokenizer/bpe.h"

#include "jarvis/tokenizer/tokenizer_error.h"

#include <limits>
#include <queue>
#include <stdexcept>
#include <utility>

namespace jarvis::tokenizer {
namespace {

std::uint64_t pair_key(const std::uint32_t left,
                       const std::uint32_t right) noexcept {
    return (static_cast<std::uint64_t>(left) << 32U) | right;
}

struct Node final {
    std::uint32_t token{0};
    std::size_t previous{0};
    std::size_t next{0};
    std::uint64_t version{0};
    bool alive{true};
};

struct Candidate final {
    std::uint32_t rank{0};
    std::size_t left{0};
    std::size_t right{0};
    std::uint64_t left_version{0};
    std::uint64_t right_version{0};
    std::uint32_t output_token{0};
};

struct LaterCandidate final {
    bool operator()(const Candidate& lhs, const Candidate& rhs) const noexcept {
        if (lhs.rank != rhs.rank) {
            return lhs.rank > rhs.rank;
        }
        return lhs.left > rhs.left;
    }
};

}  // namespace

Bpe Bpe::compile(const std::span<const BpeMergeSpec> merges,
                 const std::span<const std::string> id_to_token,
                 const TokenLookup& token_lookup) {
    Bpe result;
    result.rules_.reserve(merges.size());
    for (std::size_t rank = 0; rank < merges.size(); ++rank) {
        if (rank > std::numeric_limits<std::uint32_t>::max()) {
            throw TokenizerError("BPE merge rank exceeds uint32 range");
        }
        const BpeMergeSpec& merge = merges[rank];
        if (merge.left.empty() || merge.right.empty()) {
            throw TokenizerError("BPE merge contains an empty symbol");
        }
        const auto left = token_lookup(merge.left);
        const auto right = token_lookup(merge.right);
        if (!left || !right) {
            throw TokenizerError("BPE merge references a token absent from the vocabulary");
        }
        if (*left >= id_to_token.size() || *right >= id_to_token.size()) {
            throw TokenizerError("BPE merge references an out-of-range vocabulary id");
        }
        const std::string& left_text = id_to_token[*left];
        const std::string& right_text = id_to_token[*right];
        if (right_text.size() > std::numeric_limits<std::size_t>::max() - left_text.size()) {
            throw TokenizerError("BPE merged token size overflows size_t");
        }
        std::string merged_text;
        merged_text.reserve(left_text.size() + right_text.size());
        merged_text.append(left_text);
        merged_text.append(right_text);
        const auto output = token_lookup(merged_text);
        if (!output) {
            throw TokenizerError("BPE merge output is absent from the vocabulary");
        }
        const auto [unused, inserted] = result.rules_.emplace(
            pair_key(*left, *right),
            Rule{static_cast<std::uint32_t>(rank), *output});
        (void)unused;
        if (!inserted) {
            throw TokenizerError("BPE merge table contains a duplicate symbol pair");
        }
    }
    return result;
}

std::vector<std::uint32_t> Bpe::apply(
    const std::span<const std::uint32_t> initial_tokens) const {
    if (initial_tokens.size() < 2) {
        return {initial_tokens.begin(), initial_tokens.end()};
    }

    std::vector<Node> nodes(initial_tokens.size());
    for (std::size_t index = 0; index < initial_tokens.size(); ++index) {
        nodes[index].token = initial_tokens[index];
        nodes[index].previous = index == 0 ? initial_tokens.size() : index - 1;
        nodes[index].next = index + 1 == initial_tokens.size()
            ? initial_tokens.size()
            : index + 1;
    }

    std::priority_queue<Candidate, std::vector<Candidate>, LaterCandidate> candidates;
    const auto add_pair = [this, &nodes, &candidates](const std::size_t left_index) {
        const Node& left = nodes[left_index];
        if (!left.alive || left.next >= nodes.size()) {
            return;
        }
        const Node& right = nodes[left.next];
        if (!right.alive) {
            return;
        }
        const auto found = rules_.find(pair_key(left.token, right.token));
        if (found == rules_.end()) {
            return;
        }
        candidates.push(Candidate{found->second.rank, left_index, left.next,
                                  left.version, right.version,
                                  found->second.output_token});
    };

    for (std::size_t index = 0; index + 1 < nodes.size(); ++index) {
        add_pair(index);
    }

    while (!candidates.empty()) {
        const Candidate candidate = candidates.top();
        candidates.pop();
        Node& left = nodes[candidate.left];
        Node& right = nodes[candidate.right];
        if (!left.alive || !right.alive || left.next != candidate.right ||
            left.version != candidate.left_version ||
            right.version != candidate.right_version) {
            continue;
        }
        const auto current_rule = rules_.find(pair_key(left.token, right.token));
        if (current_rule == rules_.end() ||
            current_rule->second.rank != candidate.rank ||
            current_rule->second.output_token != candidate.output_token) {
            continue;
        }

        const std::size_t previous = left.previous;
        const std::size_t next = right.next;
        left.token = candidate.output_token;
        ++left.version;
        left.next = next;
        right.alive = false;
        ++right.version;
        if (next < nodes.size()) {
            nodes[next].previous = candidate.left;
        }
        if (previous < nodes.size()) {
            add_pair(previous);
        }
        add_pair(candidate.left);
    }

    std::vector<std::uint32_t> result;
    result.reserve(initial_tokens.size());
    std::size_t index = 0;
    while (index < nodes.size() && !nodes[index].alive) {
        ++index;
    }
    while (index < nodes.size()) {
        result.push_back(nodes[index].token);
        index = nodes[index].next;
    }
    return result;
}

std::size_t Bpe::merge_count() const noexcept {
    return rules_.size();
}

}  // namespace jarvis::tokenizer
