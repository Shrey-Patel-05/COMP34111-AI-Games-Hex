#pragma once

#include "hex_board.hpp"
#include "mcts.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

namespace hexzero {

// Bit flags stored per training sample (1 byte)
static constexpr uint8_t SAMPLE_FLAG_TRAIN_POLICY = 1u << 0;
static constexpr uint8_t SAMPLE_FLAG_HAS_AUX = 1u << 1;

struct SelfPlayConfig {
    int board_size = 11;
    int num_games = 128;
    int leaves_per_tree = 4;
    int max_batch_leaves = 512;

    // KataGo Playout Cap Randomization
    int sims_fast = 60;
    int sims_full = 400;
    float p_full_search = 0.25f;

    // MCTS hyperparameters
    MCTSConfig mcts;

    // Temperature & subtree reuse
    int temp_plies = 16;          // tau=1.0 for plies [0, temp_plies), greedy afterward
    float temp_opening = 1.0f;
    bool reuse_subtree = true;

    // Hybrid 80/20 opening curriculum (Stage 1 Swap Workflow)
    float opening_seed_prob = 0.0f;
    std::vector<int> opening_seed_moves;

    // Resignation + 10% no-resign calibration
    bool resign_enabled = false;
    float resign_threshold = -0.95f;
    int resign_consecutive = 3;
    float no_resign_prob = 0.10f;

    uint64_t seed = 42;
};

struct CompletedSample {
    int board_size;
    std::vector<uint8_t> state;   // [3, N+2, N+2]
    std::vector<float> policy;    // [N*N] canonical
    std::vector<uint8_t> aux;     // [N*N] canonical binary winning chain
    int8_t value;                 // +1 or -1 from player-to-move perspective
    uint8_t flags;                // bit0: train_policy, bit1: has_aux
};

struct ResignStats {
    uint64_t total_games = 0;
    uint64_t resigned_games = 0;
    uint64_t calibration_games = 0;
    uint64_t calibration_would_resign = 0;
    uint64_t calibration_false_resign = 0;
};

// Lock-free single-threaded batched wave self-play manager (128+ concurrent games).
// 3-step loop:
//   1. collect_leaves(states_out_ptr, max_leaves) -> n_leaves
//   2. GPU forward pass in Python -> (policy_logits [n_leaves, N*N], values [n_leaves])
//   3. apply_evals_and_backup(policy_ptr, value_ptr, n_leaves) -> n_finished_games
class SelfPlayManager {
public:
    SelfPlayConfig cfg;
    std::mt19937_64 rng;

    struct PendingLeaf {
        int game_idx;
        int32_t node_idx;
        HexBoard board;
    };

    struct TrajectoryStep {
        std::vector<uint8_t> state;  // [3, N+2, N+2]
        std::vector<float> policy;   // [N*N] (empty if fast search)
        uint8_t player;
        bool train_policy;
    };

    struct GameSlot {
        HexBoard board;
        MCTSTree tree;
        std::vector<TrajectoryStep> trajectory;
        bool is_full_search = true;
        int target_sims = 400;
        int sims_added_this_move = 0;
        bool disable_resign = false;
        int low_val_streak[2] = {0, 0};
        bool would_have_resigned[2] = {false, false};
        int seeded_move = -1;

        explicit GameSlot(int n) : board(n), tree(4096) {}
    };

    std::vector<GameSlot> games;
    std::vector<PendingLeaf> pending;
    std::vector<CompletedSample> completed_samples;
    ResignStats resign_stats;
    uint64_t total_evals = 0;
    uint64_t total_terminal_backups = 0;
    uint64_t reported_finished_games = 0;
    int round_robin_cursor = 0;

    explicit SelfPlayManager(const SelfPlayConfig& config)
        : cfg(config), rng(config.seed) {
        games.reserve(static_cast<size_t>(cfg.num_games));
        for (int i = 0; i < cfg.num_games; ++i) {
            games.emplace_back(cfg.board_size);
            init_game(i);
        }
        pending.reserve(static_cast<size_t>(cfg.max_batch_leaves));
    }

    // Update resignation settings dynamically mid-training without losing active games.
    void set_resign_config(bool enabled, float threshold, int consecutive,
                           float no_resign_prob) {
        cfg.resign_enabled = enabled;
        cfg.resign_threshold = threshold;
        cfg.resign_consecutive = consecutive;
        cfg.no_resign_prob = no_resign_prob;
    }

    // Step 1: Collect up to `max_leaves` non-terminal leaves into zero-copy uint8 buffer
    // of shape [max_leaves, 3, N+2, N+2].
    int collect_leaves(uint8_t* states_out, int max_leaves) {
        pending.clear();
        const int cap = std::min(max_leaves, cfg.max_batch_leaves);
        const int P = cfg.board_size + 2;
        const size_t state_stride = static_cast<size_t>(3 * P * P);
        const int num_g = static_cast<int>(games.size());

        // Round-robin across games so every active game gets fair batch slots
        int stall_passes = 0;
        while (static_cast<int>(pending.size()) < cap && stall_passes < 2) {
            bool collected_any_in_pass = false;
            for (int k = 0; k < num_g && static_cast<int>(pending.size()) < cap; ++k) {
                const int g_idx = (round_robin_cursor + k) % num_g;
                GameSlot& g = games[g_idx];

                // If a reused subtree on a fast search already satisfies target_sims,
                // step the move immediately before collecting.
                int safety = 0;
                while (move_ready_to_commit(g) && safety < cfg.board_size * cfg.board_size + 4) {
                    commit_move(g_idx);
                    ++safety;
                }

                // Collect up to `leaves_per_tree` distinct leaves from this game
                int leaves_for_game = 0;
                int term_guard = 0;
                const int max_term_guard = std::max(cfg.sims_full, 64) * 2;
                while (leaves_for_game < cfg.leaves_per_tree &&
                       static_cast<int>(pending.size()) < cap &&
                       term_guard < max_term_guard) {
                    if (move_ready_to_commit(g)) {
                        // NEVER mutate/reset g.tree while pending leaves still reference its arena!
                        if (leaves_for_game > 0) break;
                        commit_move(g_idx);
                        continue;
                    }

                    // Ensure Dirichlet noise is applied if root was reused and already expanded
                    if (g.is_full_search && g.tree.is_root_expanded() &&
                        !g.tree.root_noise_applied) {
                        g.tree.apply_root_dirichlet(cfg.mcts, rng);
                    }

                    HexBoard leaf_board;
                    bool is_term = false;
                    bool is_dup = false;
                    int32_t leaf_idx = g.tree.select_leaf(
                        g.board, leaf_board, cfg.mcts, is_term, is_dup);

                    if (is_term) {
                        g.sims_added_this_move += 1;
                        total_terminal_backups += 1;
                        ++term_guard;
                        continue;
                    }
                    if (is_dup || leaf_idx < 0) {
                        break;
                    }

                    const size_t slot = pending.size();
                    leaf_board.encode_canonical(states_out + slot * state_stride);
                    pending.push_back(PendingLeaf{g_idx, leaf_idx, leaf_board});
                    ++leaves_for_game;
                    collected_any_in_pass = true;
                }
            }
            round_robin_cursor = (round_robin_cursor + std::max(1, num_g / 4)) % num_g;
            if (!collected_any_in_pass) ++stall_passes;
            else break;  // One full round across all active games per GPU wave
        }

        return static_cast<int>(pending.size());
    }

    // Step 3: Apply batched NN (policy_logits [n_leaves, N*N], values [n_leaves]) and back up.
    // Returns number of games finished since the previous call (including during collect_leaves).
    int apply_evals_and_backup(const float* policy_logits, const float* values,
                               int n_leaves) {
        const int n2 = cfg.board_size * cfg.board_size;
        const int count = std::min(n_leaves, static_cast<int>(pending.size()));

        for (int i = 0; i < count; ++i) {
            const PendingLeaf& pl = pending[i];
            GameSlot& g = games[pl.game_idx];
            g.tree.expand_and_backup(
                pl.node_idx,
                pl.board,
                policy_logits + static_cast<size_t>(i) * static_cast<size_t>(n2),
                values[i],
                cfg.mcts,
                g.is_full_search,
                rng);
            g.sims_added_this_move += 1;
            total_evals += 1;
        }
        pending.clear();

        // Advance any games that have reached their playout cap.
        for (int g_idx = 0; g_idx < static_cast<int>(games.size()); ++g_idx) {
            if (move_ready_to_commit(games[g_idx])) {
                commit_move(g_idx);
            }
        }

        const int delta = static_cast<int>(resign_stats.total_games - reported_finished_games);
        reported_finished_games = resign_stats.total_games;
        return delta;
    }

    size_t num_completed_samples() const { return completed_samples.size(); }

    void clear_completed_samples() { completed_samples.clear(); }

private:
    bool move_ready_to_commit(const GameSlot& g) const {
        if (!g.tree.is_root_expanded()) return false;
        if (g.is_full_search) {
            // Require target_sims total visits AND at least half as fresh sims when reusing
            // so root Dirichlet noise meaningfully explores alternatives.
            const int min_new = std::max(1, g.target_sims / 2);
            return g.tree.root_visits() >= g.target_sims &&
                   g.sims_added_this_move >= min_new;
        }
        return g.tree.root_visits() >= g.target_sims && g.sims_added_this_move >= 1;
    }

    void pick_next_search_budget(GameSlot& g) {
        std::uniform_real_distribution<float> u(0.0f, 1.0f);
        g.is_full_search = (u(rng) < cfg.p_full_search);
        g.target_sims = g.is_full_search ? cfg.sims_full : cfg.sims_fast;
        g.sims_added_this_move = 0;
    }

    void init_game(int g_idx) {
        GameSlot& g = games[g_idx];
        g.board.reset(cfg.board_size);
        g.tree.reset();
        g.trajectory.clear();
        g.low_val_streak[0] = 0;
        g.low_val_streak[1] = 0;
        g.would_have_resigned[0] = false;
        g.would_have_resigned[1] = false;
        g.seeded_move = -1;

        std::uniform_real_distribution<float> u(0.0f, 1.0f);
        g.disable_resign = (u(rng) < cfg.no_resign_prob);

        // Hybrid 80/20 opening curriculum: seed ply 1 from known fair-boundary moves
        if (cfg.opening_seed_prob > 0.0f && !cfg.opening_seed_moves.empty() &&
            u(rng) < cfg.opening_seed_prob) {
            std::uniform_int_distribution<size_t> mdist(0, cfg.opening_seed_moves.size() - 1);
            int seed_mv = cfg.opening_seed_moves[mdist(rng)];
            if (g.board.play_move(seed_mv)) {
                g.seeded_move = seed_mv;
            }
        }

        pick_next_search_budget(g);
    }

    void commit_move(int g_idx) {
        GameSlot& g = games[g_idx];
        const int n = cfg.board_size;
        const int n2 = n * n;
        const int P = n + 2;
        const uint8_t cur_p = g.board.current_player;
        const float root_v = g.tree.root_value();

        // Resignation tracking & calibration
        if (root_v < cfg.resign_threshold) {
            g.low_val_streak[cur_p] += 1;
        } else {
            g.low_val_streak[cur_p] = 0;
        }

        if (g.low_val_streak[cur_p] >= cfg.resign_consecutive) {
            g.would_have_resigned[cur_p] = true;
            if (cfg.resign_enabled && !g.disable_resign) {
                finalize_game(g_idx, static_cast<int>(cur_p ^ 1), /*resigned=*/true);
                return;
            }
        }

        // Record training position BEFORE playing the selected move
        TrajectoryStep step;
        step.state.resize(static_cast<size_t>(3 * P * P));
        g.board.encode_canonical(step.state.data());
        step.player = cur_p;
        step.train_policy = g.is_full_search;
        if (g.is_full_search) {
            step.policy.resize(static_cast<size_t>(n2));
            g.tree.get_canonical_policy(g.board, step.policy.data());
        }
        g.trajectory.push_back(std::move(step));

        // Select move with temperature schedule
        const float tau =
            (static_cast<int>(g.board.ply) < cfg.temp_plies) ? cfg.temp_opening : 0.0f;
        int chosen = g.tree.select_move(tau, rng);
        if (chosen < 0 || !g.board.is_legal(chosen)) {
            // Fallback: pick first legal move (should never happen)
            for (int i = 0; i < n2; ++i) {
                if (g.board.cells[i] == CELL_EMPTY) {
                    chosen = i;
                    break;
                }
            }
        }

        const bool was_full = g.is_full_search;
        g.board.play_unchecked(chosen);

        if (g.board.is_terminal()) {
            finalize_game(g_idx, g.board.winner, /*resigned=*/false);
            return;
        }

        // Subtree reuse on full searches; reset on fast searches
        if (cfg.reuse_subtree && was_full) {
            g.tree.advance_root(chosen);
        } else {
            g.tree.reset();
        }
        pick_next_search_budget(g);
    }

    void finalize_game(int g_idx, int winner, bool resigned) {
        GameSlot& g = games[g_idx];
        const int n = cfg.board_size;
        const int n2 = n * n;

        resign_stats.total_games += 1;
        if (resigned) {
            resign_stats.resigned_games += 1;
        } else if (g.disable_resign) {
            resign_stats.calibration_games += 1;
            for (int p = 0; p < 2; ++p) {
                if (g.would_have_resigned[p]) {
                    resign_stats.calibration_would_resign += 1;
                    if (winner == p) {
                        resign_stats.calibration_false_resign += 1;
                    }
                }
            }
        }

        // Compute exact Union-Find winning connected chain mask (real coords) if natural win
        uint8_t real_aux[MAX_CELLS];
        bool has_aux = false;
        if (!resigned && g.board.winner != -1) {
            has_aux = g.board.compute_winning_chain_real(real_aux);
        } else {
            std::memset(real_aux, 0, static_cast<size_t>(n2));
        }

        // Emit completed samples for every recorded ply
        for (auto& step : g.trajectory) {
            CompletedSample s;
            s.board_size = n;
            s.state = std::move(step.state);
            if (step.train_policy) {
                s.policy = std::move(step.policy);
            } else {
                s.policy.assign(static_cast<size_t>(n2), 0.0f);
            }
            s.aux.resize(static_cast<size_t>(n2));
            if (has_aux) {
                HexBoard::orient_mask_canonical(real_aux, s.aux.data(), step.player, n);
            } else {
                std::memset(s.aux.data(), 0, static_cast<size_t>(n2));
            }
            s.value = (static_cast<int>(step.player) == winner) ? int8_t{1} : int8_t{-1};
            s.flags = 0;
            if (step.train_policy) s.flags |= SAMPLE_FLAG_TRAIN_POLICY;
            if (has_aux) s.flags |= SAMPLE_FLAG_HAS_AUX;
            completed_samples.push_back(std::move(s));
        }

        // Immediately recycle this slot for a new game so batches stay 100% full
        init_game(g_idx);
    }
};

// General-purpose K-tree batched MCTS pool for:
//   - Offline 61-move swap book compilation (61 concurrent trees x 5k-10k sims)
//   - Batched evaluation arena (64-128 concurrent games)
//   - Single-position deep search (1 tree x 1-8 virtual-loss leaves)
class BatchedSearchPool {
public:
    int board_size;
    MCTSConfig cfg;
    int leaves_per_tree;
    std::mt19937_64 rng;

    struct Pending {
        int tree_idx;
        int32_t node_idx;
        HexBoard board;
    };

    std::vector<HexBoard> boards;
    std::vector<MCTSTree> trees;
    std::vector<int> target_sims;
    std::vector<int> sims_done;
    std::vector<bool> use_dirichlet;
    std::vector<Pending> pending;

    BatchedSearchPool(int n, int num_trees, const MCTSConfig& mcts_cfg,
                      int leaves_per_tree_ = 4, uint64_t seed = 101)
        : board_size(n),
          cfg(mcts_cfg),
          leaves_per_tree(leaves_per_tree_),
          rng(seed) {
        boards.reserve(static_cast<size_t>(num_trees));
        trees.reserve(static_cast<size_t>(num_trees));
        target_sims.assign(static_cast<size_t>(num_trees), 0);
        sims_done.assign(static_cast<size_t>(num_trees), 0);
        use_dirichlet.assign(static_cast<size_t>(num_trees), false);
        for (int i = 0; i < num_trees; ++i) {
            boards.emplace_back(n);
            trees.emplace_back(4096);
        }
    }

    void set_position(int idx, const HexBoard& b, int sims, bool add_dirichlet = false,
                      bool reset_tree = true) {
        boards[idx] = b;
        if (reset_tree) trees[idx].reset();
        target_sims[idx] = sims;
        sims_done[idx] = 0;
        use_dirichlet[idx] = add_dirichlet;
    }

    // Advance tree `idx` by playing `real_move` on `boards[idx]` and reusing its subtree.
    bool advance_position(int idx, int real_move, int sims, bool add_dirichlet = false) {
        if (!boards[idx].play_move(real_move)) return false;
        trees[idx].advance_root(real_move);
        target_sims[idx] = sims;
        sims_done[idx] = 0;
        use_dirichlet[idx] = add_dirichlet;
        return true;
    }

    bool all_done() const {
        for (size_t i = 0; i < trees.size(); ++i) {
            if (!boards[i].is_terminal() &&
                (trees[i].root_visits() < target_sims[i] || !trees[i].is_root_expanded())) {
                return false;
            }
        }
        return true;
    }

    int collect_leaves(uint8_t* states_out, int max_leaves) {
        pending.clear();
        const int P = board_size + 2;
        const size_t stride = static_cast<size_t>(3 * P * P);
        const int num_t = static_cast<int>(trees.size());

        for (int t = 0; t < num_t && static_cast<int>(pending.size()) < max_leaves; ++t) {
            if (boards[t].is_terminal()) continue;
            if (trees[t].is_root_expanded() && trees[t].root_visits() >= target_sims[t]) {
                continue;
            }
            int collected = 0;
            int term_guard = 0;
            const int max_guard = std::max(target_sims[t], 32) * 2;
            while (collected < leaves_per_tree &&
                   static_cast<int>(pending.size()) < max_leaves &&
                   term_guard < max_guard) {
                if (trees[t].is_root_expanded() && trees[t].root_visits() >= target_sims[t]) {
                    break;
                }
                if (use_dirichlet[t] && trees[t].is_root_expanded() &&
                    !trees[t].root_noise_applied) {
                    trees[t].apply_root_dirichlet(cfg, rng);
                }

                HexBoard leaf_board;
                bool is_term = false;
                bool is_dup = false;
                int32_t leaf_idx =
                    trees[t].select_leaf(boards[t], leaf_board, cfg, is_term, is_dup);
                if (is_term) {
                    sims_done[t] += 1;
                    ++term_guard;
                    continue;
                }
                if (is_dup || leaf_idx < 0) break;

                const size_t slot = pending.size();
                leaf_board.encode_canonical(states_out + slot * stride);
                pending.push_back(Pending{t, leaf_idx, leaf_board});
                ++collected;
            }
        }
        return static_cast<int>(pending.size());
    }

    void apply_evals_and_backup(const float* policy_logits, const float* values,
                                int n_leaves) {
        const int n2 = board_size * board_size;
        const int count = std::min(n_leaves, static_cast<int>(pending.size()));
        for (int i = 0; i < count; ++i) {
            const Pending& p = pending[i];
            trees[p.tree_idx].expand_and_backup(
                p.node_idx,
                p.board,
                policy_logits + static_cast<size_t>(i) * static_cast<size_t>(n2),
                values[i],
                cfg,
                use_dirichlet[p.tree_idx],
                rng);
            sims_done[p.tree_idx] += 1;
        }
        pending.clear();
    }

    void set_target_sims(int idx, int sims) {
        target_sims[idx] = sims;
    }

    int best_move(int idx, float temperature = 0.0f) {
        return trees[idx].select_move(temperature, rng);
    }

    float root_value(int idx) const { return trees[idx].root_value(); }

    int root_visits(int idx) const { return trees[idx].root_visits(); }

    bool is_root_expanded(int idx) const { return trees[idx].is_root_expanded(); }

    // Compact zero-allocation root diagnostics for fast adaptive search & early stopping:
    //   [root_visits, root_value, top1_visits, top2_visits, top1_prior, top2_prior, top1_move]
    struct RootStats {
        int32_t root_visits = 0;
        float root_value = 0.0f;
        int32_t top1_visits = 0;
        int32_t top2_visits = 0;
        float top1_prior = 0.0f;
        float top2_prior = 0.0f;
        int32_t top1_move = -1;
        bool is_expanded = false;
    };

    RootStats root_stats(int idx) const {
        RootStats s;
        const MCTSTree& tr = trees[idx];
        const MCTSNode& r = tr.arena[tr.root_idx];
        s.root_visits = r.visits;
        s.root_value = (r.visits > 0) ? (r.value_sum / static_cast<float>(r.visits)) : 0.0f;
        s.is_expanded = r.is_expanded();
        if (!s.is_expanded || r.num_children == 0) return s;

        const int32_t fc = r.first_child;
        const uint16_t nc = r.num_children;
        float top1_visit_prior = -1.0f;
        for (uint16_t i = 0; i < nc; ++i) {
            const MCTSNode& ch = tr.arena[fc + i];
            if (ch.visits > s.top1_visits ||
                (ch.visits == s.top1_visits && ch.prior > top1_visit_prior)) {
                if (i > 0) {
                    s.top2_visits = s.top1_visits;
                }
                s.top1_visits = ch.visits;
                top1_visit_prior = ch.prior;
                s.top1_move = ch.move;
            } else if (ch.visits > s.top2_visits) {
                s.top2_visits = ch.visits;
            }
            if (ch.prior >= s.top1_prior) {
                s.top2_prior = s.top1_prior;
                s.top1_prior = ch.prior;
            } else if (ch.prior > s.top2_prior) {
                s.top2_prior = ch.prior;
            }
        }
        return s;
    }

    std::vector<float> root_policy_canonical(int idx) const {
        std::vector<float> pi(static_cast<size_t>(board_size * board_size), 0.0f);
        trees[idx].get_canonical_policy(boards[idx], pi.data());
        return pi;
    }

    // Root visit counts indexed by REAL move index [N*N].
    std::vector<int32_t> root_visits_real(int idx) const {
        std::vector<int32_t> out(static_cast<size_t>(board_size * board_size), 0);
        const MCTSTree& tr = trees[idx];
        const MCTSNode& r = tr.arena[tr.root_idx];
        if (!r.is_expanded()) return out;
        for (uint16_t i = 0; i < r.num_children; ++i) {
            const MCTSNode& ch = tr.arena[r.first_child + i];
            out[ch.move] = ch.visits;
        }
        return out;
    }
};

}  // namespace hexzero
