#pragma once

#include "hex_board.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

namespace hexzero {

struct MCTSConfig {
    float c_puct = 1.5f;
    float fpu_reduction = 0.25f;
    float dirichlet_alpha_scale = 10.0f;  // alpha = scale / N_legal
    float dirichlet_eps = 0.25f;
    float virtual_loss_weight = 1.0f;
};

// Compact 28-byte arena-allocated MCTS node.
// Value sign convention (Convention A):
//   `value_sum / visits` is the mean value of THIS node's board state from the
//   perspective of the player TO MOVE at THIS node (+1 = player-to-move wins).
//   Therefore, when parent `u` evaluates child `c`, Q_u(c) = -c.value_sum / c.visits.
//   In backup, value is negated at every ply walking from leaf to root.
struct MCTSNode {
    float prior = 0.0f;
    float value_sum = 0.0f;
    int32_t visits = 0;
    int32_t first_child = -1;
    int32_t parent = -1;
    uint16_t virtual_loss = 0;
    uint16_t num_children = 0;
    uint16_t move = 0;        // real move index (r*N + c) played from parent -> this node
    uint8_t flags = 0;        // bit0: expanded, bit1: terminal
    int8_t terminal_val = 0;  // value for player-to-move at terminal node (-1 in Hex)

    inline bool is_expanded() const { return (flags & 1u) != 0; }
    inline bool is_terminal() const { return (flags & 2u) != 0; }
    inline void set_expanded() { flags |= 1u; }
    inline void set_terminal(int8_t v) {
        flags |= 2u;
        terminal_val = v;
    }
};

static_assert(sizeof(MCTSNode) <= 32, "MCTSNode should remain <= 32 bytes for cache density");

class MCTSTree {
public:
    std::vector<MCTSNode> arena;
    int32_t root_idx = 0;
    bool root_noise_applied = false;

    explicit MCTSTree(size_t reserve_nodes = 4096) {
        arena.reserve(reserve_nodes);
        reset();
    }

    void reset() {
        arena.clear();
        arena.emplace_back();
        root_idx = 0;
        root_noise_applied = false;
    }

    inline int32_t root_visits() const { return arena[root_idx].visits; }

    // Root value from perspective of player TO MOVE at root.
    inline float root_value() const {
        const MCTSNode& r = arena[root_idx];
        return (r.visits > 0) ? (r.value_sum / static_cast<float>(r.visits)) : 0.0f;
    }

    inline bool is_root_expanded() const { return arena[root_idx].is_expanded(); }

    // Descend tree via PUCT + FPU + Virtual Loss.
    // - If terminal leaf is reached: backs up immediately (no virtual loss left),
    //   sets `out_is_terminal = true`, returns leaf index.
    // - If an unexpanded leaf already has pending virtual_loss > 0 (duplicate in wave):
    //   sets `out_is_duplicate = true`, leaves virtual_loss unchanged, returns -1.
    // - Otherwise: applies virtual_loss += 1 on path from root to leaf, returns leaf index
    //   with `out_board` holding the board state at `leaf_idx`.
    int32_t select_leaf(const HexBoard& root_board, HexBoard& out_board,
                        const MCTSConfig& cfg, bool& out_is_terminal,
                        bool& out_is_duplicate) {
        out_is_terminal = false;
        out_is_duplicate = false;
        out_board = root_board;

        int32_t path[MAX_CELLS + 2];
        int path_len = 0;
        int32_t cur = root_idx;
        path[path_len++] = cur;

        while (arena[cur].is_expanded() && !arena[cur].is_terminal() &&
               arena[cur].num_children > 0) {
            const MCTSNode& parent_node = arena[cur];
            const float parent_v =
                (parent_node.visits > 0)
                    ? (parent_node.value_sum / static_cast<float>(parent_node.visits))
                    : 0.0f;
            const float fpu = std::max(-1.0f, parent_v - cfg.fpu_reduction);
            const int32_t parent_n =
                std::max(1, parent_node.visits + static_cast<int32_t>(parent_node.virtual_loss));
            const float c_sqrt_n = cfg.c_puct * std::sqrt(static_cast<float>(parent_n));

            const int32_t fc = parent_node.first_child;
            const int32_t nc = static_cast<int32_t>(parent_node.num_children);

            int32_t best_idx = fc;
            float best_score = -std::numeric_limits<float>::infinity();

            for (int32_t i = 0; i < nc; ++i) {
                const int32_t c_idx = fc + i;
                const MCTSNode& ch = arena[c_idx];
                const int32_t n_eff = ch.visits + static_cast<int32_t>(ch.virtual_loss);
                float q;
                if (n_eff == 0) {
                    q = fpu;
                } else {
                    q = (-ch.value_sum -
                         cfg.virtual_loss_weight * static_cast<float>(ch.virtual_loss)) /
                        static_cast<float>(n_eff);
                }
                const float u = c_sqrt_n * ch.prior / (1.0f + static_cast<float>(n_eff));
                const float score = q + u;
                if (score > best_score) {
                    best_score = score;
                    best_idx = c_idx;
                }
            }

            cur = best_idx;
            path[path_len++] = cur;
            out_board.play_unchecked(arena[cur].move);
        }

        // Check terminal state (either cached or newly detected on out_board).
        if (arena[cur].is_terminal() || out_board.is_terminal()) {
            // In Hex, the player who JUST moved into `cur` is the only player who can win,
            // so the player TO MOVE at `cur` has lost (-1) unless somehow root started won.
            int8_t tv = -1;
            if (out_board.winner == out_board.current_player) {
                tv = 1;
            }
            arena[cur].set_terminal(tv);
            backup_no_vl(cur, static_cast<float>(tv));
            out_is_terminal = true;
            return cur;
        }

        // Non-terminal unexpanded leaf: guard against submitting the same leaf twice in one wave.
        if (arena[cur].virtual_loss > 0) {
            out_is_duplicate = true;
            return -1;
        }

        // Apply virtual loss along path root -> leaf.
        for (int i = 0; i < path_len; ++i) {
            arena[path[i]].virtual_loss = static_cast<uint16_t>(arena[path[i]].virtual_loss + 1);
        }
        return cur;
    }

    // Immediate backup for terminal leaf (no virtual loss was applied).
    void backup_no_vl(int32_t leaf_idx, float leaf_val) {
        float v = leaf_val;
        int32_t cur = leaf_idx;
        while (cur != -1) {
            arena[cur].visits += 1;
            arena[cur].value_sum += v;
            v = -v;
            cur = arena[cur].parent;
        }
    }

    // Apply Dirichlet noise to root children's priors (once per move on full searches).
    void apply_root_dirichlet(const MCTSConfig& cfg, std::mt19937_64& rng) {
        if (root_noise_applied || !arena[root_idx].is_expanded()) return;
        const int32_t nc = static_cast<int32_t>(arena[root_idx].num_children);
        if (nc <= 1 || cfg.dirichlet_eps <= 0.0f) {
            root_noise_applied = true;
            return;
        }
        const float alpha = cfg.dirichlet_alpha_scale / static_cast<float>(nc);
        std::gamma_distribution<float> gamma_dist(alpha, 1.0f);

        float noise[MAX_CELLS];
        float sum = 0.0f;
        for (int32_t i = 0; i < nc; ++i) {
            float g = gamma_dist(rng);
            noise[i] = g;
            sum += g;
        }

        const int32_t fc = arena[root_idx].first_child;
        const float eps = cfg.dirichlet_eps;
        if (sum > 1e-12f) {
            const float inv_sum = 1.0f / sum;
            for (int32_t i = 0; i < nc; ++i) {
                arena[fc + i].prior =
                    (1.0f - eps) * arena[fc + i].prior + eps * (noise[i] * inv_sum);
            }
        } else {
            const float unif = 1.0f / static_cast<float>(nc);
            for (int32_t i = 0; i < nc; ++i) {
                arena[fc + i].prior = (1.0f - eps) * arena[fc + i].prior + eps * unif;
            }
        }
        root_noise_applied = true;
    }

    // Expand `leaf_idx` using canonical NN policy logits [N*N] and value `v_leaf`
    // (perspective of player TO MOVE at `leaf_board`), clear virtual loss, and back up.
    void expand_and_backup(int32_t leaf_idx, const HexBoard& leaf_board,
                           const float* canon_policy_logits, float v_leaf,
                           const MCTSConfig& cfg, bool want_root_dirichlet,
                           std::mt19937_64& rng) {
        if (!arena[leaf_idx].is_expanded() && !leaf_board.is_terminal()) {
            const int n = leaf_board.n;
            const int n2 = leaf_board.n2;
            const int p = leaf_board.current_player;

            int legal[MAX_CELLS];
            float logits[MAX_CELLS];
            int num_legal = 0;
            float max_logit = -std::numeric_limits<float>::infinity();

            for (int real_m = 0; real_m < n2; ++real_m) {
                if (leaf_board.cells[real_m] == CELL_EMPTY) {
                    const int canon_m = real_to_canonical_move(real_m, p, n);
                    const float lg = canon_policy_logits[canon_m];
                    legal[num_legal] = real_m;
                    logits[num_legal] = lg;
                    if (lg > max_logit) max_logit = lg;
                    ++num_legal;
                }
            }

            if (num_legal > 0) {
                float probs[MAX_CELLS];
                float sum_exp = 0.0f;
                for (int i = 0; i < num_legal; ++i) {
                    float e = std::exp(logits[i] - max_logit);
                    probs[i] = e;
                    sum_exp += e;
                }
                const float inv_sum =
                    (sum_exp > 0.0f && std::isfinite(sum_exp))
                        ? (1.0f / sum_exp)
                        : (1.0f / static_cast<float>(num_legal));

                const int32_t fc = static_cast<int32_t>(arena.size());
                arena.resize(arena.size() + static_cast<size_t>(num_legal));
                // Do not hold references across arena.resize!
                arena[leaf_idx].first_child = fc;
                arena[leaf_idx].num_children = static_cast<uint16_t>(num_legal);
                arena[leaf_idx].set_expanded();

                for (int i = 0; i < num_legal; ++i) {
                    MCTSNode& ch = arena[fc + i];
                    ch.prior = (sum_exp > 0.0f && std::isfinite(sum_exp))
                                   ? (probs[i] * inv_sum)
                                   : inv_sum;
                    ch.parent = leaf_idx;
                    ch.move = static_cast<uint16_t>(legal[i]);
                }
            } else {
                arena[leaf_idx].set_expanded();
            }
        }

        if (leaf_idx == root_idx && want_root_dirichlet && !root_noise_applied) {
            apply_root_dirichlet(cfg, rng);
        }

        // Clear virtual loss and back up negated values to root.
        float v = v_leaf;
        int32_t cur = leaf_idx;
        while (cur != -1) {
            if (arena[cur].virtual_loss > 0) {
                arena[cur].virtual_loss =
                    static_cast<uint16_t>(arena[cur].virtual_loss - 1);
            }
            arena[cur].visits += 1;
            arena[cur].value_sum += v;
            v = -v;
            cur = arena[cur].parent;
        }
    }

    // Write normalized root visit distribution in CANONICAL coordinates into `out_pi` [N*N].
    void get_canonical_policy(const HexBoard& root_board, float* out_pi) const {
        const int n = root_board.n;
        const int n2 = root_board.n2;
        const int p = root_board.current_player;
        std::memset(out_pi, 0, static_cast<size_t>(n2) * sizeof(float));

        const MCTSNode& root = arena[root_idx];
        if (!root.is_expanded() || root.num_children == 0) return;

        int64_t total_visits = 0;
        const int32_t fc = root.first_child;
        const int32_t nc = static_cast<int32_t>(root.num_children);
        for (int32_t i = 0; i < nc; ++i) {
            total_visits += arena[fc + i].visits;
        }
        if (total_visits <= 0) {
            const float u = 1.0f / static_cast<float>(nc);
            for (int32_t i = 0; i < nc; ++i) {
                int canon_m = real_to_canonical_move(arena[fc + i].move, p, n);
                out_pi[canon_m] = u;
            }
            return;
        }
        const float inv = 1.0f / static_cast<float>(total_visits);
        for (int32_t i = 0; i < nc; ++i) {
            int canon_m = real_to_canonical_move(arena[fc + i].move, p, n);
            out_pi[canon_m] = static_cast<float>(arena[fc + i].visits) * inv;
        }
    }

    // Select a real move from root children using temperature `tau`.
    // tau <= 1e-3: greedy argmax visits (random tie-breaking).
    // tau == 1.0: sample proportional to visit count.
    int select_move(float temperature, std::mt19937_64& rng) const {
        const MCTSNode& root = arena[root_idx];
        if (!root.is_expanded() || root.num_children == 0) return -1;

        const int32_t fc = root.first_child;
        const int32_t nc = static_cast<int32_t>(root.num_children);

        if (temperature <= 1e-3f) {
            int32_t best_visits = -1;
            float best_prior = -1.0f;
            int best_moves[MAX_CELLS];
            int num_best = 0;
            for (int32_t i = 0; i < nc; ++i) {
                const int32_t v = arena[fc + i].visits;
                const float pr = arena[fc + i].prior;
                if (v > best_visits || (v == best_visits && pr > best_prior + 1e-7f)) {
                    best_visits = v;
                    best_prior = pr;
                    best_moves[0] = arena[fc + i].move;
                    num_best = 1;
                } else if (v == best_visits && std::abs(pr - best_prior) <= 1e-7f) {
                    best_moves[num_best++] = arena[fc + i].move;
                }
            }
            if (num_best == 1) return best_moves[0];
            std::uniform_int_distribution<int> dist(0, num_best - 1);
            return best_moves[dist(rng)];
        }

        double weights[MAX_CELLS];
        double total = 0.0;
        const double inv_t = 1.0 / static_cast<double>(temperature);
        for (int32_t i = 0; i < nc; ++i) {
            const double v = static_cast<double>(arena[fc + i].visits);
            double w = (std::abs(temperature - 1.0f) < 1e-4f)
                           ? v
                           : (v > 0.0 ? std::pow(v, inv_t) : 0.0);
            weights[i] = w;
            total += w;
        }
        if (total <= 0.0) {
            std::uniform_int_distribution<int> dist(0, nc - 1);
            return arena[fc + dist(rng)].move;
        }
        std::uniform_real_distribution<double> udist(0.0, total);
        double r = udist(rng);
        double acc = 0.0;
        for (int32_t i = 0; i < nc; ++i) {
            acc += weights[i];
            if (r <= acc) return arena[fc + i].move;
        }
        return arena[fc + nc - 1].move;
    }

    // Reuse the subtree rooted at `real_move` via BFS compaction into a fresh arena.
    // Returns true if subtree was reused, false if reset.
    bool advance_root(int real_move) {
        const MCTSNode& root = arena[root_idx];
        if (!root.is_expanded() || root.num_children == 0) {
            reset();
            return false;
        }
        int32_t target = -1;
        const int32_t fc = root.first_child;
        const int32_t nc = static_cast<int32_t>(root.num_children);
        for (int32_t i = 0; i < nc; ++i) {
            if (arena[fc + i].move == static_cast<uint16_t>(real_move)) {
                target = fc + i;
                break;
            }
        }
        if (target == -1 || !arena[target].is_expanded() || arena[target].visits <= 0) {
            reset();
            return false;
        }

        std::vector<MCTSNode> next_arena;
        next_arena.reserve(std::min<size_t>(arena.size(), static_cast<size_t>(arena[target].visits) * 32 + 256));

        MCTSNode new_root = arena[target];
        new_root.parent = -1;
        new_root.virtual_loss = 0;
        next_arena.push_back(new_root);

        for (size_t i = 0; i < next_arena.size(); ++i) {
            const int32_t old_fc = next_arena[i].first_child;
            const uint16_t ch_cnt = next_arena[i].num_children;
            if (old_fc >= 0 && ch_cnt > 0) {
                const int32_t new_fc = static_cast<int32_t>(next_arena.size());
                next_arena.resize(next_arena.size() + static_cast<size_t>(ch_cnt));
                for (uint16_t k = 0; k < ch_cnt; ++k) {
                    MCTSNode ch = arena[old_fc + k];
                    ch.parent = static_cast<int32_t>(i);
                    ch.virtual_loss = 0;
                    next_arena[new_fc + k] = ch;
                }
                next_arena[i].first_child = new_fc;
            }
        }

        arena.swap(next_arena);
        root_idx = 0;
        root_noise_applied = false;
        return true;
    }
};

// Fast pure UCT MCTS with random rollouts (for Phase 3 validation gate: >95% vs 1,000-playout MCTS).
class PureMCTS {
public:
    struct UCTNode {
        float win_sum = 0.0f;  // from player-to-move at THIS node's perspective (+1 win, -1 loss)
        int32_t visits = 0;
        int32_t parent = -1;
        int32_t first_child = -1;
        uint16_t num_children = 0;
        uint16_t expanded_children = 0;
        uint16_t move = 0;
        uint8_t is_terminal = 0;
    };

    float c_uct;
    FastRNG rng;
    std::vector<UCTNode> arena;

    explicit PureMCTS(float c = 1.41421356f, uint64_t seed = 12345)
        : c_uct(c), rng(seed) {}

    // Run `num_simulations` UCT rollouts and return best real move index.
    int search(const HexBoard& root_board, int num_simulations) {
        if (root_board.is_terminal()) return -1;
        arena.clear();
        arena.reserve(static_cast<size_t>(num_simulations) * 2 + 64);

        // Create root node
        arena.emplace_back();
        init_untried(0, root_board);

        for (int sim = 0; sim < num_simulations; ++sim) {
            HexBoard b = root_board;
            int32_t cur = 0;

            // Selection
            while (!arena[cur].is_terminal &&
                   arena[cur].expanded_children == arena[cur].num_children &&
                   arena[cur].num_children > 0) {
                const float log_n = std::log(static_cast<float>(std::max(1, arena[cur].visits)));
                const int32_t fc = arena[cur].first_child;
                const int32_t nc = static_cast<int32_t>(arena[cur].num_children);
                int32_t best = fc;
                float best_score = -std::numeric_limits<float>::infinity();
                for (int32_t i = 0; i < nc; ++i) {
                    const UCTNode& ch = arena[fc + i];
                    const float q = -ch.win_sum / static_cast<float>(ch.visits);
                    const float u = c_uct * std::sqrt(log_n / static_cast<float>(ch.visits));
                    if (q + u > best_score) {
                        best_score = q + u;
                        best = fc + i;
                    }
                }
                cur = best;
                b.play_unchecked(arena[cur].move);
            }

            // Expansion (one random untried move)
            if (!arena[cur].is_terminal &&
                arena[cur].expanded_children < arena[cur].num_children) {
                const int32_t fc = arena[cur].first_child;
                const uint16_t exp_cnt = arena[cur].expanded_children;
                const uint16_t rem = static_cast<uint16_t>(arena[cur].num_children - exp_cnt);
                const uint16_t pick = static_cast<uint16_t>(rng.next_u32(rem));
                const int32_t c_idx = fc + exp_cnt;
                const int32_t swap_idx = fc + exp_cnt + pick;
                // Swap child moves in arena (unexpanded nodes are pre-allocated contiguously)
                std::swap(arena[c_idx].move, arena[swap_idx].move);
                arena[cur].expanded_children = static_cast<uint16_t>(exp_cnt + 1);

                cur = c_idx;
                b.play_unchecked(arena[cur].move);
                if (b.is_terminal()) {
                    arena[cur].is_terminal = 1;
                } else {
                    init_untried(cur, b);
                }
            }

            // Random Rollout
            const int player_at_cur = b.current_player;
            const int w = b.rollout_random(rng);
            float v = (w == player_at_cur) ? 1.0f : -1.0f;

            // Backup (negate at every ply)
            while (cur != -1) {
                arena[cur].visits += 1;
                arena[cur].win_sum += v;
                v = -v;
                cur = arena[cur].parent;
            }
        }

        // Pick most-visited child of root
        const int32_t fc = arena[0].first_child;
        const int32_t nc = static_cast<int32_t>(arena[0].num_children);
        int32_t best_visits = -1;
        int best_move = -1;
        for (int32_t i = 0; i < nc; ++i) {
            if (arena[fc + i].visits > best_visits) {
                best_visits = arena[fc + i].visits;
                best_move = arena[fc + i].move;
            }
        }
        return best_move;
    }

private:
    void init_untried(int32_t node_idx, const HexBoard& b) {
        if (b.is_terminal()) {
            arena[node_idx].is_terminal = 1;
            return;
        }
        const int n2 = b.n2;
        int legal[MAX_CELLS];
        int num_legal = 0;
        for (int i = 0; i < n2; ++i) {
            if (b.cells[i] == CELL_EMPTY) legal[num_legal++] = i;
        }
        if (num_legal == 0) {
            arena[node_idx].is_terminal = 1;
            return;
        }
        const int32_t fc = static_cast<int32_t>(arena.size());
        arena.resize(arena.size() + static_cast<size_t>(num_legal));
        arena[node_idx].first_child = fc;
        arena[node_idx].num_children = static_cast<uint16_t>(num_legal);
        arena[node_idx].expanded_children = 0;
        for (int i = 0; i < num_legal; ++i) {
            arena[fc + i].parent = node_idx;
            arena[fc + i].move = static_cast<uint16_t>(legal[i]);
        }
    }
};

}  // namespace hexzero
