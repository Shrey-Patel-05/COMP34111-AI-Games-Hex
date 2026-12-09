#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace hexzero {

// Supports board sizes 1..15 (7x7, 9x9, 11x11, 13x13, 14x14, 15x15).
// MAX_UF = 15*15 + 4 = 229 <= 255, keeping parent/rank arrays compact in uint8_t.
static constexpr int MAX_N = 15;
static constexpr int MAX_CELLS = MAX_N * MAX_N;
static constexpr int MAX_UF = MAX_CELLS + 4;

// Stone encodings
static constexpr uint8_t CELL_EMPTY = 0;
static constexpr uint8_t CELL_RED = 1;   // Player 0: Top (r=0) <-> Bottom (r=N-1)
static constexpr uint8_t CELL_BLUE = 2;  // Player 1: Left (c=0) <-> Right (c=N-1)

// Exact 6 Hex neighbor displacements on axial (r, c) grid:
//   (-1, 0), (-1, +1), (0, -1), (0, +1), (+1, -1), (+1, 0)
static constexpr int8_t HEX_DR[6] = {-1, -1, 0, 0, 1, 1};
static constexpr int8_t HEX_DC[6] = {0, 1, -1, 1, -1, 0};

// Fast deterministic PRNG (xorshift64*) for random playouts & tie-breaking.
struct FastRNG {
    uint64_t state;

    explicit FastRNG(uint64_t seed = 0x9E3779B97F4A7C15ULL)
        : state(seed ? seed : 0x9E3779B97F4A7C15ULL) {}

    inline uint64_t next_u64() {
        uint64_t x = state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        state = x;
        return x * 0x2545F4914F6CDD1DULL;
    }

    inline uint32_t next_u32(uint32_t bound) {
        return static_cast<uint32_t>((next_u64() >> 32) % bound);
    }

    inline float next_f32() {
        return static_cast<float>(next_u64() >> 40) * (1.0f / 16777216.0f);
    }
};

// Map between real move index (r*N + c) and canonical move index (player-to-move always Top<->Bottom).
// Player 0 (Red): identity (r, c) -> (r, c).
// Player 1 (Blue): transpose (r, c) -> (c, r). Involution (same for both directions).
inline int real_to_canonical_move(int real_move, int player, int n) {
    if (player == 0) return real_move;
    int r = real_move / n;
    int c = real_move % n;
    return c * n + r;
}

inline int canonical_to_real_move(int canon_move, int player, int n) {
    return real_to_canonical_move(canon_move, player, n);
}

// 180-degree rotation of linear move index: (r, c) -> (N-1-r, N-1-c).
inline int rotate180_move(int move, int n) {
    return (n * n - 1) - move;
}

struct HexBoard {
    uint8_t cells[MAX_CELLS];
    mutable uint8_t parent[MAX_UF];
    uint8_t rank[MAX_UF];
    int16_t n;
    int16_t n2;
    uint16_t ply;
    uint8_t current_player;  // 0 = Red, 1 = Blue
    int8_t winner;           // -1 = ongoing, 0 = Red won, 1 = Blue won

    explicit HexBoard(int board_size = 11) {
        reset(board_size);
    }

    void reset(int board_size) {
        if (board_size < 1 || board_size > MAX_N) {
            throw std::invalid_argument("board_size must be in [1, 15]");
        }
        n = static_cast<int16_t>(board_size);
        n2 = static_cast<int16_t>(board_size * board_size);
        ply = 0;
        current_player = 0;
        winner = -1;
        std::memset(cells, 0, static_cast<size_t>(n2));
        const int uf_len = n2 + 4;
        for (int i = 0; i < uf_len; ++i) {
            parent[i] = static_cast<uint8_t>(i);
            rank[i] = 0;
        }
    }

    inline int v_top() const { return n2; }
    inline int v_bot() const { return n2 + 1; }
    inline int v_left() const { return n2 + 2; }
    inline int v_right() const { return n2 + 3; }

    inline uint8_t uf_find(uint8_t x) const {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    }

    inline void uf_unite(uint8_t a, uint8_t b) {
        a = uf_find(a);
        b = uf_find(b);
        if (a == b) return;
        if (rank[a] < rank[b]) {
            parent[a] = b;
        } else if (rank[a] > rank[b]) {
            parent[b] = a;
        } else {
            parent[b] = a;
            rank[a] = static_cast<uint8_t>(rank[a] + 1);
        }
    }

    inline bool is_terminal() const { return winner != -1; }

    inline bool is_legal(int idx) const {
        return winner == -1 && idx >= 0 && idx < n2 && cells[idx] == CELL_EMPTY;
    }

    inline bool is_legal_rc(int r, int c) const {
        return winner == -1 && r >= 0 && r < n && c >= 0 && c < n &&
               cells[r * n + c] == CELL_EMPTY;
    }

    inline void play_unchecked(int idx) {
        const int r = idx / n;
        const int c = idx % n;
        const uint8_t stone = static_cast<uint8_t>(current_player + 1);
        cells[idx] = stone;

        const uint8_t uidx = static_cast<uint8_t>(idx);
        if (current_player == 0) {
            if (r == 0) uf_unite(uidx, static_cast<uint8_t>(v_top()));
            if (r == n - 1) uf_unite(uidx, static_cast<uint8_t>(v_bot()));
        } else {
            if (c == 0) uf_unite(uidx, static_cast<uint8_t>(v_left()));
            if (c == n - 1) uf_unite(uidx, static_cast<uint8_t>(v_right()));
        }

        // Connect to matching 6 Hex neighbors
        for (int d = 0; d < 6; ++d) {
            const int nr = r + HEX_DR[d];
            const int nc = c + HEX_DC[d];
            if (static_cast<unsigned>(nr) < static_cast<unsigned>(n) &&
                static_cast<unsigned>(nc) < static_cast<unsigned>(n)) {
                const int nidx = nr * n + nc;
                if (cells[nidx] == stone) {
                    uf_unite(uidx, static_cast<uint8_t>(nidx));
                }
            }
        }

        if (current_player == 0) {
            if (uf_find(static_cast<uint8_t>(v_top())) ==
                uf_find(static_cast<uint8_t>(v_bot()))) {
                winner = 0;
            }
        } else {
            if (uf_find(static_cast<uint8_t>(v_left())) ==
                uf_find(static_cast<uint8_t>(v_right()))) {
                winner = 1;
            }
        }

        ply = static_cast<uint16_t>(ply + 1);
        current_player ^= 1;
    }

    bool play_move(int idx) {
        if (!is_legal(idx)) return false;
        play_unchecked(idx);
        return true;
    }

    bool play_rc(int r, int c) {
        if (!is_legal_rc(r, c)) return false;
        play_unchecked(r * n + c);
        return true;
    }

    // Legal move indices in ascending order.
    void legal_moves(std::vector<int>& out) const {
        out.clear();
        if (winner != -1) return;
        out.reserve(static_cast<size_t>(n2 - ply));
        for (int i = 0; i < n2; ++i) {
            if (cells[i] == CELL_EMPTY) out.push_back(i);
        }
    }

    int num_legal_moves() const {
        return (winner != -1) ? 0 : (n2 - static_cast<int>(ply));
    }

    // Exact 1-move winning connection check for `player` using maintained Union-Find (<1 us).
    // Returns an empty cell index (r*n + c) completing a winning chain for `player`, or -1.
    // Note: if `winner != -1`, returns -1.
    int find_one_move_connection(int player) const {
        if (winner != -1) return -1;
        const uint8_t stone = static_cast<uint8_t>(player + 1);
        int stone_cnt = 0;
        for (int i = 0; i < n2; ++i) {
            if (cells[i] == stone) ++stone_cnt;
        }
        if (stone_cnt < n - 1) return -1;

        const uint8_t rt_a = uf_find(static_cast<uint8_t>(player == 0 ? v_top() : v_left()));
        const uint8_t rt_b = uf_find(static_cast<uint8_t>(player == 0 ? v_bot() : v_right()));
        const int n_minus_1 = n - 1;

        for (int idx = 0; idx < n2; ++idx) {
            if (cells[idx] != CELL_EMPTY) continue;
            const int r = idx / n;
            const int c = idx % n;
            bool touches_a = (player == 0) ? (r == 0) : (c == 0);
            bool touches_b = (player == 0) ? (r == n_minus_1) : (c == n_minus_1);

            for (int d = 0; d < 6; ++d) {
                const int nr = r + HEX_DR[d];
                const int nc = c + HEX_DC[d];
                if (static_cast<unsigned>(nr) < static_cast<unsigned>(n) &&
                    static_cast<unsigned>(nc) < static_cast<unsigned>(n)) {
                    const int nidx = nr * n + nc;
                    if (cells[nidx] == stone) {
                        const uint8_t root = uf_find(static_cast<uint8_t>(nidx));
                        if (root == rt_a) touches_a = true;
                        if (root == rt_b) touches_b = true;
                    }
                }
            }
            if (touches_a && touches_b) return idx;
        }
        return -1;
    }

    // Exact 2-move forced win (double-threat fork) for `player` (<5 us).
    // Returns an empty cell `m` such that playing `m` for `player` creates at least TWO
    // distinct empty cells that each complete a winning chain in 1 move (unstoppable next turn,
    // assuming the opponent has no immediate 1-move win). Returns -1 if none exists.
    int find_two_move_win(int player) const {
        if (winner != -1) return -1;
        const uint8_t stone = static_cast<uint8_t>(player + 1);
        int stone_cnt = 0;
        for (int i = 0; i < n2; ++i) {
            if (cells[i] == stone) ++stone_cnt;
        }
        if (stone_cnt < n - 2) return -1;

        const uint8_t rt_a = uf_find(static_cast<uint8_t>(player == 0 ? v_top() : v_left()));
        const uint8_t rt_b = uf_find(static_cast<uint8_t>(player == 0 ? v_bot() : v_right()));
        const int n_minus_1 = n - 1;

        int a_cells[MAX_CELLS];
        int b_cells[MAX_CELLS];
        int num_a = 0;
        int num_b = 0;

        for (int idx = 0; idx < n2; ++idx) {
            if (cells[idx] != CELL_EMPTY) continue;
            const int r = idx / n;
            const int c = idx % n;
            bool ta = (player == 0) ? (r == 0) : (c == 0);
            bool tb = (player == 0) ? (r == n_minus_1) : (c == n_minus_1);
            for (int d = 0; d < 6; ++d) {
                const int nr = r + HEX_DR[d];
                const int nc = c + HEX_DC[d];
                if (static_cast<unsigned>(nr) < static_cast<unsigned>(n) &&
                    static_cast<unsigned>(nc) < static_cast<unsigned>(n)) {
                    const int nidx = nr * n + nc;
                    if (cells[nidx] == stone) {
                        const uint8_t root = uf_find(static_cast<uint8_t>(nidx));
                        if (root == rt_a) ta = true;
                        if (root == rt_b) tb = true;
                    }
                }
            }
            if (ta && tb) {
                // Already a 1-move win; caller normally handles this first.
                return idx;
            }
            if (ta) {
                a_cells[num_a++] = idx;
            }
            if (tb) {
                b_cells[num_b++] = idx;
            }
        }

        if (num_a == 0 || num_b == 0) return -1;

        // Only empty cells touching Border A (or Border B) can expand rt_a (or rt_b) to create
        // new 1-move threats. For a candidate `m` in `a_cells`, only cells in `b_cells` can
        // become newly winning (and symmetrically `b_cells` -> `a_cells`).
        auto test_candidate = [&](int m, const int* opposite_cells, int num_opp,
                                  bool expands_a) -> bool {
            if (num_opp < 2) return false;
            HexBoard probe = *this;
            probe.current_player = static_cast<uint8_t>(player);
            probe.play_unchecked(m);
            if (probe.winner == player) return true;
            const uint8_t target_rt = probe.uf_find(static_cast<uint8_t>(
                expands_a ? (player == 0 ? probe.v_top() : probe.v_left())
                          : (player == 0 ? probe.v_bot() : probe.v_right())));
            int threats = 0;
            for (int i = 0; i < num_opp; ++i) {
                const int e = opposite_cells[i];
                if (e == m || probe.cells[e] != CELL_EMPTY) continue;
                const int er = e / n;
                const int ec = e % n;
                bool hits = false;
                for (int d = 0; d < 6; ++d) {
                    const int nr = er + HEX_DR[d];
                    const int nc = ec + HEX_DC[d];
                    if (static_cast<unsigned>(nr) < static_cast<unsigned>(n) &&
                        static_cast<unsigned>(nc) < static_cast<unsigned>(n)) {
                        const int nidx = nr * n + nc;
                        if (probe.cells[nidx] == stone &&
                            probe.uf_find(static_cast<uint8_t>(nidx)) == target_rt) {
                            hits = true;
                            break;
                        }
                    }
                }
                if (hits) {
                    ++threats;
                    if (threats >= 2) return true;
                }
            }
            return false;
        };

        for (int i = 0; i < num_a; ++i) {
            if (test_candidate(a_cells[i], b_cells, num_b, /*expands_a=*/true)) {
                return a_cells[i];
            }
        }
        for (int i = 0; i < num_b; ++i) {
            if (test_candidate(b_cells[i], a_cells, num_a, /*expands_a=*/false)) {
                return b_cells[i];
            }
        }
        return -1;
    }

    // Detect if opponent's last move `opp_move` intruded into a live 2-bridge for `player`
    // (either stone-to-stone or stone-to-edge) whose endpoints are NOT yet connected in UF.
    // Returns the unique twin carrier empty cell index to save the bridge, or -1 if none or
    // ambiguous (multiple distinct saves).
    int find_bridge_save(int opp_move, int player) const {
        if (winner != -1 || opp_move < 0 || opp_move >= n2) return -1;
        const uint8_t stone = static_cast<uint8_t>(player + 1);
        const int r = opp_move / n;
        const int c = opp_move % n;
        const int n_minus_1 = n - 1;

        // 6 cyclic neighbors around (r, c): pairs (k, (k+2)%6) share (r, c) and (k+1)%6!
        static constexpr int8_t CYC_DR[6] = {-1, -1, 0, 1, 1, 0};
        static constexpr int8_t CYC_DC[6] = {0, 1, 1, 0, -1, -1};

        int save_mv = -1;
        auto record_save = [&](int cand) -> bool {
            if (cand < 0 || cand >= n2 || cells[cand] != CELL_EMPTY) return true;
            if (save_mv == -1) {
                save_mv = cand;
                return true;
            }
            if (save_mv != cand) {
                // Multiple distinct bridges intruded simultaneously -> let search choose
                save_mv = -2;
                return false;
            }
            return true;
        };

        // 1. Stone-to-stone 2-bridges around opp_move
        for (int k = 0; k < 6; ++k) {
            const int r1 = r + CYC_DR[k];
            const int c1 = c + CYC_DC[k];
            const int r2 = r + CYC_DR[(k + 2) % 6];
            const int c2 = c + CYC_DC[(k + 2) % 6];
            if (static_cast<unsigned>(r1) >= static_cast<unsigned>(n) ||
                static_cast<unsigned>(c1) >= static_cast<unsigned>(n) ||
                static_cast<unsigned>(r2) >= static_cast<unsigned>(n) ||
                static_cast<unsigned>(c2) >= static_cast<unsigned>(n)) {
                continue;
            }
            const int idx1 = r1 * n + c1;
            const int idx2 = r2 * n + c2;
            if (cells[idx1] != stone || cells[idx2] != stone) continue;
            if (uf_find(static_cast<uint8_t>(idx1)) == uf_find(static_cast<uint8_t>(idx2))) {
                continue;  // Endpoints already connected
            }
            const int rm = r + CYC_DR[(k + 1) % 6];
            const int cm = c + CYC_DC[(k + 1) % 6];
            if (static_cast<unsigned>(rm) < static_cast<unsigned>(n) &&
                static_cast<unsigned>(cm) < static_cast<unsigned>(n)) {
                const int mid = rm * n + cm;
                if (cells[mid] == CELL_EMPTY) {
                    if (!record_save(mid)) return -1;
                }
            }
        }

        // 2. Stone-to-edge 2-bridges (Edge Template II)
        if (player == 0) {
            // Top edge (r == 0): stone at (1, c) shares (0, c) and (0, c+1); stone at (1, c-1) shares (0, c-1) and (0, c)
            if (r == 0) {
                const uint8_t rt_top = uf_find(static_cast<uint8_t>(v_top()));
                if (c + 1 < n && n >= 2 && cells[1 * n + c] == stone &&
                    uf_find(static_cast<uint8_t>(1 * n + c)) != rt_top) {
                    if (!record_save(0 * n + (c + 1))) return -1;
                }
                if (c - 1 >= 0 && n >= 2 && cells[1 * n + (c - 1)] == stone &&
                    uf_find(static_cast<uint8_t>(1 * n + (c - 1))) != rt_top) {
                    if (!record_save(0 * n + (c - 1))) return -1;
                }
            }
            // Bottom edge (r == n-1): stone at (n-2, c) shares (n-1, c-1) & (n-1, c); stone at (n-2, c+1) shares (n-1, c) & (n-1, c+1)
            if (r == n_minus_1 && n >= 2) {
                const uint8_t rt_bot = uf_find(static_cast<uint8_t>(v_bot()));
                if (c - 1 >= 0 && cells[(n - 2) * n + c] == stone &&
                    uf_find(static_cast<uint8_t>((n - 2) * n + c)) != rt_bot) {
                    if (!record_save(n_minus_1 * n + (c - 1))) return -1;
                }
                if (c + 1 < n && cells[(n - 2) * n + (c + 1)] == stone &&
                    uf_find(static_cast<uint8_t>((n - 2) * n + (c + 1))) != rt_bot) {
                    if (!record_save(n_minus_1 * n + (c + 1))) return -1;
                }
            }
        } else {
            // Left edge (c == 0): stone at (r, 1) shares (r, 0) & (r+1, 0); stone at (r-1, 1) shares (r-1, 0) & (r, 0)
            if (c == 0 && n >= 2) {
                const uint8_t rt_left = uf_find(static_cast<uint8_t>(v_left()));
                if (r + 1 < n && cells[r * n + 1] == stone &&
                    uf_find(static_cast<uint8_t>(r * n + 1)) != rt_left) {
                    if (!record_save((r + 1) * n + 0)) return -1;
                }
                if (r - 1 >= 0 && cells[(r - 1) * n + 1] == stone &&
                    uf_find(static_cast<uint8_t>((r - 1) * n + 1)) != rt_left) {
                    if (!record_save((r - 1) * n + 0)) return -1;
                }
            }
            // Right edge (c == n-1): stone at (r, n-2) shares (r-1, n-1) & (r, n-1); stone at (r+1, n-2) shares (r, n-1) & (r+1, n-1)
            if (c == n_minus_1 && n >= 2) {
                const uint8_t rt_right = uf_find(static_cast<uint8_t>(v_right()));
                if (r - 1 >= 0 && cells[r * n + (n - 2)] == stone &&
                    uf_find(static_cast<uint8_t>(r * n + (n - 2))) != rt_right) {
                    if (!record_save((r - 1) * n + n_minus_1)) return -1;
                }
                if (r + 1 < n && cells[(r + 1) * n + (n - 2)] == stone &&
                    uf_find(static_cast<uint8_t>((r + 1) * n + (n - 2))) != rt_right) {
                    if (!record_save((r + 1) * n + n_minus_1)) return -1;
                }
            }
        }

        return (save_mv >= 0) ? save_mv : -1;
    }

    // Fast 64-bit SplitMix64 Zobrist-style hash of canonical board orientation (current_player -> Top<->Bottom).
    uint64_t canonical_hash() const {
        auto mix = [](uint64_t k) -> uint64_t {
            k += 0x9E3779B97F4A7C15ULL;
            k = (k ^ (k >> 30)) * 0xBF58476D1CE4E5B9ULL;
            k = (k ^ (k >> 27)) * 0x94D049BB133111EBULL;
            return k ^ (k >> 31);
        };
        uint64_t h = mix(static_cast<uint64_t>(n));
        if (current_player == 0) {
            for (int i = 0; i < n2; ++i) {
                const uint8_t s = cells[i];
                if (s != CELL_EMPTY) {
                    // plane 0 = own (Red=1), plane 1 = opp (Blue=2)
                    h ^= mix(static_cast<uint64_t>(i) * 2ULL + static_cast<uint64_t>(s - 1));
                }
            }
        } else {
            for (int cr = 0; cr < n; ++cr) {
                for (int cc = 0; cc < n; ++cc) {
                    const uint8_t s = cells[cc * n + cr];
                    if (s != CELL_EMPTY) {
                        // plane 0 = own (Blue=2 -> 0), plane 1 = opp (Red=1 -> 1)
                        const uint64_t ch = (s == CELL_BLUE) ? 0ULL : 1ULL;
                        h ^= mix(static_cast<uint64_t>(cr * n + cc) * 2ULL + ch);
                    }
                }
            }
        }
        return h;
    }

    // Encode border-padded canonical tensor [3, N+2, N+2] into `out` (uint8).
    // Plane 0: current player stones + Top (row 0, cols 1..N) & Bottom (row N+1, cols 1..N) borders
    // Plane 1: opponent stones + Left (rows 1..N, col 0) & Right (rows 1..N, col N+1) borders
    // Plane 2: interior valid N*N mask (rows 1..N, cols 1..N)
    // All 4 dummy frame corners stay 0 for exact symmetry.
    void encode_canonical(uint8_t* out) const {
        const int P = n + 2;
        const int plane_size = P * P;
        std::memset(out, 0, static_cast<size_t>(3 * plane_size));

        uint8_t* p0 = out;
        uint8_t* p1 = out + plane_size;
        uint8_t* p2 = out + 2 * plane_size;

        // Plane 0: Top and Bottom borders (excluding corners)
        for (int pc = 1; pc <= n; ++pc) {
            p0[pc] = 1;
            p0[(n + 1) * P + pc] = 1;
        }
        // Plane 1: Left and Right borders (excluding corners)
        for (int pr = 1; pr <= n; ++pr) {
            p1[pr * P] = 1;
            p1[pr * P + (n + 1)] = 1;
        }

        if (current_player == 0) {
            // Player 0 (Red): identity orientation; Red -> p0, Blue -> p1
            for (int r = 0; r < n; ++r) {
                const int pr_off = (r + 1) * P + 1;
                const int row_off = r * n;
                for (int c = 0; c < n; ++c) {
                    p2[pr_off + c] = 1;
                    const uint8_t s = cells[row_off + c];
                    if (s == CELL_RED) {
                        p0[pr_off + c] = 1;
                    } else if (s == CELL_BLUE) {
                        p1[pr_off + c] = 1;
                    }
                }
            }
        } else {
            // Player 1 (Blue): transpose (r, c) -> (c, r) and swap channels; Blue -> p0, Red -> p1
            for (int cr = 0; cr < n; ++cr) {
                const int pr_off = (cr + 1) * P + 1;
                for (int cc = 0; cc < n; ++cc) {
                    p2[pr_off + cc] = 1;
                    // Canonical (cr, cc) reads real (cc, cr)
                    const uint8_t s = cells[cc * n + cr];
                    if (s == CELL_BLUE) {
                        p0[pr_off + cc] = 1;
                    } else if (s == CELL_RED) {
                        p1[pr_off + cc] = 1;
                    }
                }
            }
        }
    }

    // Emit binary N*N mask marking the exact physical winning connected component(s)
    // spanning Border A <-> Border B in REAL coordinates (excluding disconnected stones
    // even if they touch one border). Returns false if the game has not ended.
    bool compute_winning_chain_real(uint8_t* out) const {
        std::memset(out, 0, static_cast<size_t>(n2));
        if (winner == -1) return false;
        const uint8_t win_stone = static_cast<uint8_t>(winner + 1);

        // Pass 1: BFS from Border A (Top for Red, Left for Blue) through winning stones
        uint8_t reach_a[MAX_CELLS];
        std::memset(reach_a, 0, static_cast<size_t>(n2));
        uint8_t queue[MAX_CELLS];
        int head = 0, tail = 0;

        if (winner == 0) {
            for (int c = 0; c < n; ++c) {
                if (cells[c] == win_stone) {
                    reach_a[c] = 1;
                    queue[tail++] = static_cast<uint8_t>(c);
                }
            }
        } else {
            for (int r = 0; r < n; ++r) {
                const int idx = r * n;
                if (cells[idx] == win_stone) {
                    reach_a[idx] = 1;
                    queue[tail++] = static_cast<uint8_t>(idx);
                }
            }
        }

        while (head < tail) {
            const int cur = queue[head++];
            const int r = cur / n;
            const int c = cur % n;
            for (int d = 0; d < 6; ++d) {
                const int nr = r + HEX_DR[d];
                const int nc = c + HEX_DC[d];
                if (static_cast<unsigned>(nr) < static_cast<unsigned>(n) &&
                    static_cast<unsigned>(nc) < static_cast<unsigned>(n)) {
                    const int nidx = nr * n + nc;
                    if (!reach_a[nidx] && cells[nidx] == win_stone) {
                        reach_a[nidx] = 1;
                        queue[tail++] = static_cast<uint8_t>(nidx);
                    }
                }
            }
        }

        // Pass 2: BFS back from Border B stones that reached Border A -> exact spanning component(s)
        head = 0;
        tail = 0;
        if (winner == 0) {
            const int base = (n - 1) * n;
            for (int c = 0; c < n; ++c) {
                const int idx = base + c;
                if (reach_a[idx]) {
                    out[idx] = 1;
                    queue[tail++] = static_cast<uint8_t>(idx);
                }
            }
        } else {
            for (int r = 0; r < n; ++r) {
                const int idx = r * n + (n - 1);
                if (reach_a[idx]) {
                    out[idx] = 1;
                    queue[tail++] = static_cast<uint8_t>(idx);
                }
            }
        }

        while (head < tail) {
            const int cur = queue[head++];
            const int r = cur / n;
            const int c = cur % n;
            for (int d = 0; d < 6; ++d) {
                const int nr = r + HEX_DR[d];
                const int nc = c + HEX_DC[d];
                if (static_cast<unsigned>(nr) < static_cast<unsigned>(n) &&
                    static_cast<unsigned>(nc) < static_cast<unsigned>(n)) {
                    const int nidx = nr * n + nc;
                    if (!out[nidx] && reach_a[nidx]) {
                        out[nidx] = 1;
                        queue[tail++] = static_cast<uint8_t>(nidx);
                    }
                }
            }
        }
        return true;
    }

    // Orient a real-coordinate winning chain mask into canonical coordinates for `player`.
    static void orient_mask_canonical(const uint8_t* real_mask, uint8_t* canon_mask,
                                      int player, int n) {
        if (player == 0) {
            std::memcpy(canon_mask, real_mask, static_cast<size_t>(n * n));
        } else {
            for (int cr = 0; cr < n; ++cr) {
                for (int cc = 0; cc < n; ++cc) {
                    canon_mask[cr * n + cc] = real_mask[cc * n + cr];
                }
            }
        }
    }

    // Rotate the board 180 degrees in-place (preserving exact Hex game state).
    HexBoard rotated_180() const {
        HexBoard out(n);
        out.current_player = current_player;
        out.ply = ply;
        // Replay stones by inserting into UF
        for (int r = 0; r < n; ++r) {
            for (int c = 0; c < n; ++c) {
                const uint8_t s = cells[r * n + c];
                if (s == CELL_EMPTY) continue;
                const int nr = n - 1 - r;
                const int nc = n - 1 - c;
                const int nidx = nr * n + nc;
                out.cells[nidx] = s;
                const uint8_t uidx = static_cast<uint8_t>(nidx);
                if (s == CELL_RED) {
                    if (nr == 0) out.uf_unite(uidx, static_cast<uint8_t>(out.v_top()));
                    if (nr == n - 1) out.uf_unite(uidx, static_cast<uint8_t>(out.v_bot()));
                } else {
                    if (nc == 0) out.uf_unite(uidx, static_cast<uint8_t>(out.v_left()));
                    if (nc == n - 1) out.uf_unite(uidx, static_cast<uint8_t>(out.v_right()));
                }
            }
        }
        for (int r = 0; r < n; ++r) {
            for (int c = 0; c < n; ++c) {
                const int idx = r * n + c;
                const uint8_t s = out.cells[idx];
                if (s == CELL_EMPTY) continue;
                for (int d = 0; d < 6; ++d) {
                    const int nr = r + HEX_DR[d];
                    const int nc = c + HEX_DC[d];
                    if (static_cast<unsigned>(nr) < static_cast<unsigned>(n) &&
                        static_cast<unsigned>(nc) < static_cast<unsigned>(n)) {
                        const int nidx = nr * n + nc;
                        if (out.cells[nidx] == s) {
                            out.uf_unite(static_cast<uint8_t>(idx),
                                         static_cast<uint8_t>(nidx));
                        }
                    }
                }
            }
        }
        if (out.uf_find(static_cast<uint8_t>(out.v_top())) ==
            out.uf_find(static_cast<uint8_t>(out.v_bot()))) {
            out.winner = 0;
        } else if (out.uf_find(static_cast<uint8_t>(out.v_left())) ==
                   out.uf_find(static_cast<uint8_t>(out.v_right()))) {
            out.winner = 1;
        }
        return out;
    }

    // Transpose + color swap (exact Hex automorphism swapping Red <-> Blue).
    HexBoard transposed_color_swapped() const {
        HexBoard out(n);
        out.current_player = current_player ^ 1;
        out.ply = ply;
        for (int r = 0; r < n; ++r) {
            for (int c = 0; c < n; ++c) {
                const uint8_t s = cells[r * n + c];
                if (s == CELL_EMPTY) continue;
                const uint8_t swapped = (s == CELL_RED) ? CELL_BLUE : CELL_RED;
                const int nr = c;
                const int nc = r;
                const int nidx = nr * n + nc;
                out.cells[nidx] = swapped;
                const uint8_t uidx = static_cast<uint8_t>(nidx);
                if (swapped == CELL_RED) {
                    if (nr == 0) out.uf_unite(uidx, static_cast<uint8_t>(out.v_top()));
                    if (nr == n - 1) out.uf_unite(uidx, static_cast<uint8_t>(out.v_bot()));
                } else {
                    if (nc == 0) out.uf_unite(uidx, static_cast<uint8_t>(out.v_left()));
                    if (nc == n - 1) out.uf_unite(uidx, static_cast<uint8_t>(out.v_right()));
                }
            }
        }
        for (int r = 0; r < n; ++r) {
            for (int c = 0; c < n; ++c) {
                const int idx = r * n + c;
                const uint8_t s = out.cells[idx];
                if (s == CELL_EMPTY) continue;
                for (int d = 0; d < 6; ++d) {
                    const int nr = r + HEX_DR[d];
                    const int nc = c + HEX_DC[d];
                    if (static_cast<unsigned>(nr) < static_cast<unsigned>(n) &&
                        static_cast<unsigned>(nc) < static_cast<unsigned>(n)) {
                        const int nidx = nr * n + nc;
                        if (out.cells[nidx] == s) {
                            out.uf_unite(static_cast<uint8_t>(idx),
                                         static_cast<uint8_t>(nidx));
                        }
                    }
                }
            }
        }
        if (out.uf_find(static_cast<uint8_t>(out.v_top())) ==
            out.uf_find(static_cast<uint8_t>(out.v_bot()))) {
            out.winner = 0;
        } else if (out.uf_find(static_cast<uint8_t>(out.v_left())) ==
                   out.uf_find(static_cast<uint8_t>(out.v_right()))) {
            out.winner = 1;
        }
        return out;
    }

    // Play out the remainder of the game randomly; returns winner (0 or 1).
    int rollout_random(FastRNG& rng) {
        if (winner != -1) return winner;
        uint8_t empty_cells[MAX_CELLS];
        int num_empty = 0;
        for (int i = 0; i < n2; ++i) {
            if (cells[i] == CELL_EMPTY) {
                empty_cells[num_empty++] = static_cast<uint8_t>(i);
            }
        }
        // Partial Fisher-Yates shuffle on demand until someone connects.
        for (int i = 0; i < num_empty && winner == -1; ++i) {
            int j = i + static_cast<int>(rng.next_u32(static_cast<uint32_t>(num_empty - i)));
            uint8_t mv = empty_cells[j];
            empty_cells[j] = empty_cells[i];
            play_unchecked(mv);
        }
        return winner;
    }

    std::string to_ascii() const {
        std::ostringstream oss;
        // Header column letters
        oss << "   ";
        for (int c = 0; c < n; ++c) {
            oss << static_cast<char>('a' + c) << ' ';
        }
        oss << " (R: Top<->Bot, B: Left<->Right)\n";
        oss << "   ";
        for (int c = 0; c < n; ++c) oss << "R ";
        oss << "\n";

        for (int r = 0; r < n; ++r) {
            for (int s = 0; s < r; ++s) oss << ' ';
            if (r + 1 < 10) oss << ' ';
            oss << (r + 1) << " B ";
            for (int c = 0; c < n; ++c) {
                const uint8_t cell = cells[r * n + c];
                if (cell == CELL_RED) oss << "R ";
                else if (cell == CELL_BLUE) oss << "B ";
                else oss << ". ";
            }
            oss << "B " << (r + 1) << "\n";
        }

        for (int s = 0; s < n + 4; ++s) oss << ' ';
        for (int c = 0; c < n; ++c) oss << "R ";
        oss << "\n";
        return oss.str();
    }
};

struct RandomBenchmarkResult {
    int board_size;
    int num_games;
    double elapsed_sec;
    double games_per_sec;
    int red_wins;
    int blue_wins;
    uint64_t total_moves;
};

// Phase 1 exit-gate benchmark: >100k random 11x11 games/sec on a single CPU thread.
inline RandomBenchmarkResult benchmark_random_games(int board_size, int num_games,
                                                    uint64_t seed = 42) {
    FastRNG rng(seed);
    HexBoard board(board_size);
    const int n2 = board_size * board_size;
    uint8_t perm[MAX_CELLS];

    int red_wins = 0;
    int blue_wins = 0;
    uint64_t total_moves = 0;

    const auto t0 = std::chrono::steady_clock::now();
    for (int g = 0; g < num_games; ++g) {
        board.reset(board_size);
        for (int i = 0; i < n2; ++i) perm[i] = static_cast<uint8_t>(i);
        for (int i = 0; i < n2 && board.winner == -1; ++i) {
            int j = i + static_cast<int>(rng.next_u32(static_cast<uint32_t>(n2 - i)));
            uint8_t mv = perm[j];
            perm[j] = perm[i];
            board.play_unchecked(mv);
        }
        total_moves += board.ply;
        if (board.winner == 0) ++red_wins;
        else ++blue_wins;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double elapsed =
        std::chrono::duration_cast<std::chrono::duration<double>>(t1 - t0).count();

    return RandomBenchmarkResult{
        board_size,
        num_games,
        elapsed,
        elapsed > 0.0 ? static_cast<double>(num_games) / elapsed : 0.0,
        red_wins,
        blue_wins,
        total_moves,
    };
}

}  // namespace hexzero
