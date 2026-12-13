#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "hex_board.hpp"
#include "mcts.hpp"
#include "selfplay_manager.hpp"

#include <cstring>
#include <stdexcept>

namespace py = pybind11;
using namespace hexzero;

namespace {

py::array_t<uint8_t> board_encode_canonical(const HexBoard& b) {
    const int P = b.n + 2;
    py::array_t<uint8_t> arr({3, P, P});
    b.encode_canonical(arr.mutable_data());
    return arr;
}

py::array_t<uint8_t> board_cells_2d(const HexBoard& b) {
    py::array_t<uint8_t> arr({static_cast<int>(b.n), static_cast<int>(b.n)});
    std::memcpy(arr.mutable_data(), b.cells, static_cast<size_t>(b.n2));
    return arr;
}

py::array_t<uint8_t> board_winning_chain(const HexBoard& b, int perspective_player) {
    py::array_t<uint8_t> arr({static_cast<int>(b.n), static_cast<int>(b.n)});
    uint8_t real_mask[MAX_CELLS];
    if (!b.compute_winning_chain_real(real_mask)) {
        std::memset(arr.mutable_data(), 0, static_cast<size_t>(b.n2));
        return arr;
    }
    if (perspective_player < 0) {
        std::memcpy(arr.mutable_data(), real_mask, static_cast<size_t>(b.n2));
    } else {
        HexBoard::orient_mask_canonical(real_mask, arr.mutable_data(), perspective_player, b.n);
    }
    return arr;
}

int manager_collect_leaves(SelfPlayManager& mgr,
                           py::array_t<uint8_t, py::array::c_style | py::array::forcecast>& buf) {
    auto info = buf.request();
    const int P = mgr.cfg.board_size + 2;
    if (info.ndim != 4 || info.shape[1] != 3 || info.shape[2] != P || info.shape[3] != P) {
        throw std::invalid_argument(
            "states buffer must be contiguous uint8 of shape [max_leaves, 3, N+2, N+2]");
    }
    const int max_leaves = static_cast<int>(info.shape[0]);
    uint8_t* ptr = static_cast<uint8_t*>(info.ptr);
    py::gil_scoped_release release;
    return mgr.collect_leaves(ptr, max_leaves);
}

int manager_apply_evals(SelfPlayManager& mgr,
                        py::array_t<float, py::array::c_style | py::array::forcecast>& policies,
                        py::array_t<float, py::array::c_style | py::array::forcecast>& values) {
    auto pinfo = policies.request();
    auto vinfo = values.request();
    const int n2 = mgr.cfg.board_size * mgr.cfg.board_size;
    if (pinfo.ndim != 2 || pinfo.shape[1] != n2) {
        throw std::invalid_argument("policies must be float32 of shape [n_leaves, N*N]");
    }
    if (vinfo.ndim != 1 || vinfo.shape[0] != pinfo.shape[0]) {
        throw std::invalid_argument("values must be float32 of shape [n_leaves]");
    }
    const int n_leaves = static_cast<int>(pinfo.shape[0]);
    const float* pptr = static_cast<const float*>(pinfo.ptr);
    const float* vptr = static_cast<const float*>(vinfo.ptr);
    py::gil_scoped_release release;
    return mgr.apply_evals_and_backup(pptr, vptr, n_leaves);
}

py::dict manager_drain_samples(SelfPlayManager& mgr) {
    const size_t m = mgr.completed_samples.size();
    const int n = mgr.cfg.board_size;
    const int n2 = n * n;
    const int P = n + 2;
    const size_t state_bytes = static_cast<size_t>(3 * P * P);

    py::array_t<uint8_t> states({static_cast<py::ssize_t>(m), py::ssize_t{3},
                                 static_cast<py::ssize_t>(P), static_cast<py::ssize_t>(P)});
    py::array_t<float> policies({static_cast<py::ssize_t>(m), static_cast<py::ssize_t>(n2)});
    py::array_t<int8_t> values(static_cast<py::ssize_t>(m));
    py::array_t<uint8_t> aux({static_cast<py::ssize_t>(m), static_cast<py::ssize_t>(n2)});
    py::array_t<uint8_t> flags(static_cast<py::ssize_t>(m));

    uint8_t* sp = states.mutable_data();
    float* pp = policies.mutable_data();
    int8_t* vp = values.mutable_data();
    uint8_t* ap = aux.mutable_data();
    uint8_t* fp = flags.mutable_data();

    for (size_t i = 0; i < m; ++i) {
        const CompletedSample& s = mgr.completed_samples[i];
        std::memcpy(sp + i * state_bytes, s.state.data(), state_bytes);
        std::memcpy(pp + i * static_cast<size_t>(n2), s.policy.data(),
                    static_cast<size_t>(n2) * sizeof(float));
        vp[i] = s.value;
        std::memcpy(ap + i * static_cast<size_t>(n2), s.aux.data(),
                    static_cast<size_t>(n2));
        fp[i] = s.flags;
    }
    mgr.clear_completed_samples();

    py::dict d;
    d["states"] = states;
    d["policies"] = policies;
    d["values"] = values;
    d["aux"] = aux;
    d["flags"] = flags;
    return d;
}

int pool_collect_leaves(BatchedSearchPool& pool,
                        py::array_t<uint8_t, py::array::c_style | py::array::forcecast>& buf) {
    auto info = buf.request();
    const int P = pool.board_size + 2;
    if (info.ndim != 4 || info.shape[1] != 3 || info.shape[2] != P || info.shape[3] != P) {
        throw std::invalid_argument(
            "states buffer must be contiguous uint8 of shape [max_leaves, 3, N+2, N+2]");
    }
    const int max_leaves = static_cast<int>(info.shape[0]);
    uint8_t* ptr = static_cast<uint8_t*>(info.ptr);
    py::gil_scoped_release release;
    return pool.collect_leaves(ptr, max_leaves);
}

void pool_apply_evals(BatchedSearchPool& pool,
                      py::array_t<float, py::array::c_style | py::array::forcecast>& policies,
                      py::array_t<float, py::array::c_style | py::array::forcecast>& values) {
    auto pinfo = policies.request();
    auto vinfo = values.request();
    const int n2 = pool.board_size * pool.board_size;
    if (pinfo.ndim != 2 || pinfo.shape[1] != n2) {
        throw std::invalid_argument("policies must be float32 of shape [n_leaves, N*N]");
    }
    if (vinfo.ndim != 1 || vinfo.shape[0] != pinfo.shape[0]) {
        throw std::invalid_argument("values must be float32 of shape [n_leaves]");
    }
    const int n_leaves = static_cast<int>(pinfo.shape[0]);
    const float* pptr = static_cast<const float*>(pinfo.ptr);
    const float* vptr = static_cast<const float*>(vinfo.ptr);
    py::gil_scoped_release release;
    pool.apply_evals_and_backup(pptr, vptr, n_leaves);
}

}  // namespace

PYBIND11_MODULE(hexzero_cpp, m) {
    m.doc() = "HexZero C++17 engine: arbitrary-N HexBoard, arena MCTS, and batched wave self-play";

    m.attr("MAX_N") = MAX_N;
    m.attr("CELL_EMPTY") = CELL_EMPTY;
    m.attr("CELL_RED") = CELL_RED;
    m.attr("CELL_BLUE") = CELL_BLUE;
    m.attr("SAMPLE_FLAG_TRAIN_POLICY") = SAMPLE_FLAG_TRAIN_POLICY;
    m.attr("SAMPLE_FLAG_HAS_AUX") = SAMPLE_FLAG_HAS_AUX;

    m.def("real_to_canonical_move", &real_to_canonical_move,
          py::arg("real_move"), py::arg("player"), py::arg("n"));
    m.def("canonical_to_real_move", &canonical_to_real_move,
          py::arg("canon_move"), py::arg("player"), py::arg("n"));
    m.def("rotate180_move", &rotate180_move, py::arg("move"), py::arg("n"));
    m.def("mcts_node_size", []() { return sizeof(MCTSNode); });
    m.def("hex_board_size", []() { return sizeof(HexBoard); });

    py::class_<RandomBenchmarkResult>(m, "RandomBenchmarkResult")
        .def_readonly("board_size", &RandomBenchmarkResult::board_size)
        .def_readonly("num_games", &RandomBenchmarkResult::num_games)
        .def_readonly("elapsed_sec", &RandomBenchmarkResult::elapsed_sec)
        .def_readonly("games_per_sec", &RandomBenchmarkResult::games_per_sec)
        .def_readonly("red_wins", &RandomBenchmarkResult::red_wins)
        .def_readonly("blue_wins", &RandomBenchmarkResult::blue_wins)
        .def_readonly("total_moves", &RandomBenchmarkResult::total_moves);

    m.def(
        "benchmark_random_games",
        [](int board_size, int num_games, uint64_t seed) {
            py::gil_scoped_release release;
            return benchmark_random_games(board_size, num_games, seed);
        },
        py::arg("board_size") = 11, py::arg("num_games") = 50000, py::arg("seed") = 42);

    py::class_<HexBoard>(m, "HexBoard")
        .def(py::init<int>(), py::arg("board_size") = 11)
        .def("reset", &HexBoard::reset, py::arg("board_size"))
        .def("copy", [](const HexBoard& b) { return HexBoard(b); })
        .def("play", &HexBoard::play_rc, py::arg("r"), py::arg("c"))
        .def("play_move", &HexBoard::play_move, py::arg("idx"))
        .def("is_legal", &HexBoard::is_legal, py::arg("idx"))
        .def("is_legal_rc", &HexBoard::is_legal_rc, py::arg("r"), py::arg("c"))
        .def("is_terminal", &HexBoard::is_terminal)
        .def("num_legal_moves", &HexBoard::num_legal_moves)
        .def("legal_moves", [](const HexBoard& b) {
            std::vector<int> out;
            b.legal_moves(out);
            return out;
        })
        .def("encode_canonical", &board_encode_canonical)
        .def("cells_2d", &board_cells_2d)
        .def("winning_chain", &board_winning_chain, py::arg("perspective_player") = -1)
        .def("find_one_move_connection", &HexBoard::find_one_move_connection, py::arg("player"))
        .def("find_two_move_win", &HexBoard::find_two_move_win, py::arg("player"))
        .def("find_bridge_save", &HexBoard::find_bridge_save, py::arg("opp_move"), py::arg("player"))
        .def("canonical_hash", &HexBoard::canonical_hash)
        .def("rotated_180", &HexBoard::rotated_180)
        .def("transposed_color_swapped", &HexBoard::transposed_color_swapped)
        .def("to_ascii", &HexBoard::to_ascii)
        .def("__str__", &HexBoard::to_ascii)
        .def_readonly("n", &HexBoard::n)
        .def_readonly("n2", &HexBoard::n2)
        .def_readonly("ply", &HexBoard::ply)
        .def_readonly("current_player", &HexBoard::current_player)
        .def_readonly("winner", &HexBoard::winner);

    py::class_<MCTSConfig>(m, "MCTSConfig")
        .def(py::init<>())
        .def_readwrite("c_puct", &MCTSConfig::c_puct)
        .def_readwrite("fpu_reduction", &MCTSConfig::fpu_reduction)
        .def_readwrite("dirichlet_alpha_scale", &MCTSConfig::dirichlet_alpha_scale)
        .def_readwrite("dirichlet_eps", &MCTSConfig::dirichlet_eps)
        .def_readwrite("virtual_loss_weight", &MCTSConfig::virtual_loss_weight);

    py::class_<SelfPlayConfig>(m, "SelfPlayConfig")
        .def(py::init<>())
        .def_readwrite("board_size", &SelfPlayConfig::board_size)
        .def_readwrite("num_games", &SelfPlayConfig::num_games)
        .def_readwrite("leaves_per_tree", &SelfPlayConfig::leaves_per_tree)
        .def_readwrite("max_batch_leaves", &SelfPlayConfig::max_batch_leaves)
        .def_readwrite("sims_fast", &SelfPlayConfig::sims_fast)
        .def_readwrite("sims_full", &SelfPlayConfig::sims_full)
        .def_readwrite("p_full_search", &SelfPlayConfig::p_full_search)
        .def_readwrite("mcts", &SelfPlayConfig::mcts)
        .def_readwrite("temp_plies", &SelfPlayConfig::temp_plies)
        .def_readwrite("temp_opening", &SelfPlayConfig::temp_opening)
        .def_readwrite("reuse_subtree", &SelfPlayConfig::reuse_subtree)
        .def_readwrite("opening_seed_prob", &SelfPlayConfig::opening_seed_prob)
        .def_readwrite("opening_seed_moves", &SelfPlayConfig::opening_seed_moves)
        .def_readwrite("resign_enabled", &SelfPlayConfig::resign_enabled)
        .def_readwrite("resign_threshold", &SelfPlayConfig::resign_threshold)
        .def_readwrite("resign_consecutive", &SelfPlayConfig::resign_consecutive)
        .def_readwrite("no_resign_prob", &SelfPlayConfig::no_resign_prob)
        .def_readwrite("seed", &SelfPlayConfig::seed);

    py::class_<ResignStats>(m, "ResignStats")
        .def_readonly("total_games", &ResignStats::total_games)
        .def_readonly("resigned_games", &ResignStats::resigned_games)
        .def_readonly("calibration_games", &ResignStats::calibration_games)
        .def_readonly("calibration_would_resign", &ResignStats::calibration_would_resign)
        .def_readonly("calibration_false_resign", &ResignStats::calibration_false_resign);

    py::class_<SelfPlayManager>(m, "SelfPlayManager")
        .def(py::init<const SelfPlayConfig&>(), py::arg("config"))
        .def("collect_leaves", &manager_collect_leaves, py::arg("states_buf"))
        .def("apply_evals_and_backup", &manager_apply_evals,
             py::arg("policy_logits"), py::arg("values"))
        .def("drain_samples", &manager_drain_samples)
        .def("num_completed_samples", &SelfPlayManager::num_completed_samples)
        .def("set_resign_config", &SelfPlayManager::set_resign_config,
             py::arg("enabled"), py::arg("threshold") = -0.95f,
             py::arg("consecutive") = 3, py::arg("no_resign_prob") = 0.10f)
        .def_readonly("resign_stats", &SelfPlayManager::resign_stats)
        .def_readonly("total_evals", &SelfPlayManager::total_evals)
        .def_readonly("total_terminal_backups", &SelfPlayManager::total_terminal_backups);

    py::class_<BatchedSearchPool::RootStats>(m, "RootStats")
        .def_readonly("root_visits", &BatchedSearchPool::RootStats::root_visits)
        .def_readonly("root_value", &BatchedSearchPool::RootStats::root_value)
        .def_readonly("top1_visits", &BatchedSearchPool::RootStats::top1_visits)
        .def_readonly("top2_visits", &BatchedSearchPool::RootStats::top2_visits)
        .def_readonly("top1_prior", &BatchedSearchPool::RootStats::top1_prior)
        .def_readonly("top2_prior", &BatchedSearchPool::RootStats::top2_prior)
        .def_readonly("top1_move", &BatchedSearchPool::RootStats::top1_move)
        .def_readonly("is_expanded", &BatchedSearchPool::RootStats::is_expanded);

    py::class_<BatchedSearchPool>(m, "BatchedSearchPool")
        .def(py::init<int, int, const MCTSConfig&, int, uint64_t>(),
             py::arg("board_size"), py::arg("num_trees"),
             py::arg("mcts_config") = MCTSConfig{},
             py::arg("leaves_per_tree") = 4, py::arg("seed") = 101)
        .def("set_position", &BatchedSearchPool::set_position,
             py::arg("idx"), py::arg("board"), py::arg("sims"),
             py::arg("add_dirichlet") = false, py::arg("reset_tree") = true)
        .def("advance_position", &BatchedSearchPool::advance_position,
             py::arg("idx"), py::arg("real_move"), py::arg("sims"),
             py::arg("add_dirichlet") = false)
        .def("set_target_sims", &BatchedSearchPool::set_target_sims,
             py::arg("idx"), py::arg("sims"))
        .def("all_done", &BatchedSearchPool::all_done)
        .def("collect_leaves", &pool_collect_leaves, py::arg("states_buf"))
        .def("apply_evals_and_backup", &pool_apply_evals,
             py::arg("policy_logits"), py::arg("values"))
        .def("best_move", &BatchedSearchPool::best_move,
             py::arg("idx"), py::arg("temperature") = 0.0f)
        .def("root_value", &BatchedSearchPool::root_value, py::arg("idx"))
        .def("root_visits", &BatchedSearchPool::root_visits, py::arg("idx"))
        .def("is_root_expanded", &BatchedSearchPool::is_root_expanded, py::arg("idx"))
        .def("root_stats", &BatchedSearchPool::root_stats, py::arg("idx"))
        .def("root_policy_canonical", &BatchedSearchPool::root_policy_canonical, py::arg("idx"))
        .def("root_visits_real", &BatchedSearchPool::root_visits_real, py::arg("idx"))
        .def("get_board", [](const BatchedSearchPool& pool, int idx) {
            return pool.boards.at(static_cast<size_t>(idx));
        });

    py::class_<PureMCTS>(m, "PureMCTS")
        .def(py::init<float, uint64_t>(), py::arg("c_uct") = 1.41421356f, py::arg("seed") = 12345)
        .def(
            "search",
            [](PureMCTS& mcts, const HexBoard& b, int num_simulations) {
                py::gil_scoped_release release;
                return mcts.search(b, num_simulations);
            },
            py::arg("board"), py::arg("num_simulations") = 1000);
}
