#include "api/stop_sequence_filter.h"

#include <iostream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

int failures = 0;

#define CHECK(condition)                                                            \
    do {                                                                            \
        if (!(condition)) {                                                         \
            std::cerr << __FILE__ << ':' << __LINE__ << ": CHECK failed: "         \
                      << #condition << '\n';                                       \
            ++failures;                                                             \
        }                                                                           \
    } while (false)

void test_empty_stop_list_is_transparent() {
    jarvis::api::StopSequenceFilter filter({});
    const auto first = filter.append("hello");
    CHECK(first.text == "hello");
    CHECK(!first.matched);
    CHECK(filter.finish().empty());
}

void test_stop_sequence_can_cross_chunks() {
    jarvis::api::StopSequenceFilter filter({"<END>"});
    const auto first = filter.append("hello <");
    CHECK(first.text == "hello ");
    CHECK(!first.matched);

    const auto second = filter.append("EN");
    CHECK(second.text.empty());
    CHECK(!second.matched);

    const auto third = filter.append("D>ignored after stop");
    CHECK(third.text.empty());
    CHECK(third.matched);
    CHECK(filter.matched());
    CHECK(filter.finish().empty());
    CHECK(filter.append("later").text.empty());
}

void test_incomplete_prefix_is_flushed_at_end() {
    jarvis::api::StopSequenceFilter filter({"<END>"});
    const auto first = filter.append("answer<EN");
    CHECK(first.text == "answer");
    CHECK(!first.matched);
    CHECK(filter.finish() == "<EN");
}

void test_earliest_completed_stop_wins() {
    jarvis::api::StopSequenceFilter filter({"XYZ", "BCD"});
    const auto result = filter.append("prefixBCDtailXYZ");
    CHECK(result.text == "prefix");
    CHECK(result.matched);
    CHECK(filter.finish().empty());
}

void test_unicode_stop_is_byte_exact_and_preserves_utf8() {
    jarvis::api::StopSequenceFilter filter({"\xe7\xbb\x88" "\xe4\xba\x86"});
    const auto first = filter.append("\xe5\x9b\x9e" "\xe7\xad\x94: " "\xe7\xbb\x88");
    CHECK(first.text == "\xe5\x9b\x9e" "\xe7\xad\x94: ");
    CHECK(!first.matched);

    const auto second = filter.append("\xe4\xba\x86tail");
    CHECK(second.text.empty());
    CHECK(second.matched);
}

void test_unmatched_text_before_later_stop_is_emitted() {
    jarvis::api::StopSequenceFilter filter({"END", "STOP"});
    const auto result = filter.append("plain output END hidden");
    CHECK(result.text == "plain output ");
    CHECK(result.matched);
}

}  // namespace

int main() {
    test_empty_stop_list_is_transparent();
    test_stop_sequence_can_cross_chunks();
    test_incomplete_prefix_is_flushed_at_end();
    test_earliest_completed_stop_wins();
    test_unicode_stop_is_byte_exact_and_preserves_utf8();
    test_unmatched_text_before_later_stop_is_emitted();

    if (failures != 0) {
        std::cerr << failures << " stop-sequence filter checks failed\n";
        return 1;
    }
    std::cout << "All stop-sequence filter checks passed\n";
    return 0;
}
