// include/strata/spec/suffix_drafter.hpp - plan v0.3 P6: the suffix-lookup drafter (no weights, no GPU).
//
// Proposes the tokens that followed the longest earlier occurrence of the sequence's current suffix: when the
// output quotes its input (edits, refactors, repeated code) the continuation is usually exact, and a verify pass
// accepts many tokens at once. It needs no model and costs microseconds.
//
// Index: every trigram and every 6-gram of the history (prompt + accepted output) maps to its ways() most recent end
// positions in fixed-size open-addressing tables, so memory is bounded (~200 bytes per history token) and appends are
// O(1).  A proposal first tries the last hit's sequential continuation (the copy it was reading), then the 6-gram's
// ends, then the trigram's, extends each match backwards up to `max_match`, and takes the longest (the first tried on
// ties).  The 6-gram index keeps a long copy findable where a common code trigram (indentation, braces) has pushed its
// end out of the trigram's ways.  Matches shorter than `min_match` propose nothing.
//
// The 6-gram index and the cursor are upstream Strata's SuffixDrafter v5 (alesha-pro/Strata 758f359).  On a replay of
// 108 real OpenCode sessions (tools/ngram_lookup_sim.py --drafter v5, 3.8M decode tokens, latest's --window 4) they
// raise accepted lookup drafts 16.5% -> 19.1% of decode tokens and decode 77.7 -> 78.5 tok/s (Qwen4's own sessions
// 80.0 -> 83.0).  Drafts only shape a window; what is written is the target's own picks, so the text is unchanged.
// STRATA_SUFFIX_V5=0: the trigram index alone with 4 ways, as before (an A/B in one binary).
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::spec {

class SuffixDrafter {
public:
    static constexpr int WAYS = 8;   ///< the most ends a key keeps (v5); STRATA_SUFFIX_V5=0 keeps 4

    explicit SuffixDrafter(int min_match = 3, int max_match = 32, size_t capacity_tokens = 1u << 19);

    void reset();
    /// Add tokens to the history (the prompt, then every accepted token).
    void append(const int32_t* tokens, size_t n);
    void append(int32_t token) { append(&token, 1); }

    /// Write up to `max_k` proposed next tokens to `out`; returns how many (0 = no match of at least min_match).
    int propose(int max_k, int32_t* out);

    /// --lookup-chain: as propose(), for the history followed by `extra` (the draft head's proposal for the next
    /// tokens), so the lookup continues where those drafts end. The history itself is unchanged; the extra tokens are
    /// only part of the suffix being matched and may be read back as part of a periodic continuation.
    int propose_after(const int32_t* extra, int n_extra, int max_k, int32_t* out);

    /// Length of the match behind the last proposal (0 if none).
    int last_match() const { return last_match_; }
    size_t size() const { return hist_.size(); }
    const std::vector<int32_t>& history() const { return hist_; }

private:
    struct Slot {
        uint64_t key = 0;             // n-gram hash + 1 (0 = empty)
        uint32_t pos[WAYS] = {};      // end positions, most recent first
        uint8_t n = 0;
    };
    Slot* find_slot(std::vector<Slot>& tab, uint64_t key, bool insert);
    const Slot* find_slot(const std::vector<Slot>& tab, uint64_t key) const;
    void add_end(Slot* s, size_t end) const;
    uint64_t key3_at(size_t end) const;
    uint64_t key6_at(size_t end) const;

    int min_match_, max_match_;
    bool v5_ = true;                  // STRATA_SUFFIX_V5 (read once, at construction)
    int ways_ = WAYS;
    std::vector<int32_t> hist_;
    std::vector<Slot> table_;         // trigram ends
    std::vector<Slot> table6_;        // 6-gram ends (v5 only)
    size_t mask_ = 0;
    int last_match_ = 0;
    // v5's cursor: the last proposal's match end and the history end it was made at
    size_t last_hit_end_ = 0, last_hit_cur_ = 0;
    bool has_cursor_ = false;
};

}  // namespace strata::spec
