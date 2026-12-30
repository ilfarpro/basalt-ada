// A promoted expert keeps its slot reusable when the requested replacement cannot take it.
#include "basalt/core/peer_experts.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/expert_layout.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace basalt::core;
constexpr int dim = 256, layers = 2, experts = 5;

void check(bool ok, const std::string& error) {
    if (!ok) throw std::runtime_error(error);
}

struct FixtureFile {
    std::filesystem::path path = std::filesystem::temp_directory_path() /
        ("basalt-peer-reassign-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    ~FixtureFile() { std::error_code e; std::filesystem::remove(path, e); }
};

void run(const FixtureFile& file, size_t bytes, bool exclusive) {
    std::string err;
    FileExpertSource src;
    check(src.open(FileRange(file.path.string()), layers, experts, err), err);
    ExpertCache primary;
    if (exclusive) {
        check(primary.open(1, layers, experts, (int64_t) bytes, err), err);
        src.set_spares(2);
        check(src.pin_cache_complement(primary, err, false, {{0, 0}, {0, 1}}, -1, 0), err);
    }
    PeerExperts peer;
    check(peer.prepare(1, src, layers, experts, dim, dim, err), err);
    check(peer.open_slots(std::vector<int64_t>(2, (int64_t) bytes), err), err);
    if (!exclusive) {
        check(peer.open_scratch(1, bytes, err), err);
        const int available = peer.scratch_free();
        // A nonempty copy from a null source is rejected at submission.
        check(!peer.fetch(2, nullptr, bytes), "published a rejected peer fetch");
        check(cudaGetLastError() == cudaSuccess, "peer fallback left a pending CUDA error");
        check(!peer.fetched(2) && peer.scratch_free() == available && peer.scratch_fits(bytes), "lost peer scratch");
        check(peer.run_fetched(err), err);
        check(peer.fetch(3, src.blob(0, 3), bytes) && peer.fetched(3), "could not reuse peer scratch");
    }
    check(peer.slot_stats().unaccounted == 2, "slots without an owner");
    for (int e = 0; e < 2; ++e) {
        peer.admit(0, e, e);
        peer.slot_in(e, src.blob(0, e), 0, bytes);
    }
    check(peer.read_wait(err), err);
    if (exclusive) peer.set_exclusive(&src);

    auto verify = [&](int a, int b) {
        const auto& r = peer.residency();
        const auto s = peer.slot_stats();
        check(s.allocated == 2 && s.mapped == 2 && s.in_flight == 0 && s.loaned == 0 && s.unaccounted == 0,
              "settled slot counts");
        check(r[a] >= 0 && r[b] >= 0 && r[a] != r[b] &&
              std::count_if(r.begin(), r.end(), [](int s) { return s >= 0; }) == 2, "lost or aliased peer slot");
        std::vector<uint8_t> read(bytes);
        for (int i : {a, b}) {
            peer.slot_out(r[i], read.data(), 0, bytes);
            check(peer.read_wait(err), err);
            check(std::all_of(read.begin(), read.end(), [i](uint8_t v) { return v == i + 1; }), "wrong slot bytes");
        }
    };
    auto move = [&](int in, int out, const uint8_t* blob) {
        check(peer.reassign(in / experts, in % experts, out / experts, out % experts, blob, err), err);
    };
    std::vector<int32_t> main(layers * experts, -1);
    std::vector<float> usage(layers * experts, 0);
    main[0] = 0;
    usage[0] = 100;
    usage[2] = 3;
    move(0, 1, src.blob(0, 1));         // already on the peer
    verify(0, 1);
    move(0, 2, nullptr);                // no source for the proposed handoff
    verify(0, 1);
    move(4, 2, src.blob(0, 2));          // the promotion source has no peer mapping
    check(peer.adapt(usage.data(), main.data(), 1, err), err);
    if (exclusive) {
        const auto eviction = peer.slot_stats();
        check(eviction.mapped == 2 && eviction.in_flight == 1 && eviction.unaccounted == 0,
              "an evicting slot is still mapped and should count once");
        check(!src.has_resident(0, 0), "victim already had a RAM home");
        move(1, 2, src.blob(0, 2));     // another slot wants the pending eviction's destination
        move(0, 3, src.blob(0, 3));     // eviction still owns this victim, its D2H must finish
    }
    peer.apply_pending(true);
    verify(2, 1);
    if (exclusive) {
        check(src.has_resident(0, 0) && !src.has_resident(0, 2), "exclusive RAM ownership");
        check(src.blob(0, 0)[0] == 1, "exclusive eviction lost the old bytes");
    }

    move(2, 3, src.blob(0, 3));        // a normal promotion queues its replacement
    const auto refilling = peer.slot_stats();
    check(refilling.allocated == 2 && refilling.mapped == 1 && refilling.in_flight == 1 && refilling.unaccounted == 0,
          "refill ownership counts");
    move(1, 3, src.blob(0, 3));        // the same destination cannot own two slots
    peer.apply_pending(true);
    verify(1, 3);
    const auto skips = peer.slot_stats().skipped_refills;
    check(skips.no_source_mapping == 1 && skips.destination_mapped == 1 && skips.missing_host_copy == 1 &&
          skips.destination_in_flight == (exclusive ? 2 : 1) && skips.source_in_flight == (exclusive ? 1 : 0),
          "promotion refill skip counts");
    if (!exclusive) {
        move(1, experts, src.blob(1, 0));   // equal-sized slots may move across layers
        peer.apply_pending(true);
        verify(experts, 3);
        std::vector<std::pair<int32_t, int32_t>> lent;
        check(peer.lend(0, lent, err), err);
        const auto borrowed = peer.slot_stats();
        check(borrowed.allocated == 2 && borrowed.mapped == 0 && borrowed.loaned == 2 && borrowed.unaccounted == 0,
              "loaned slot counts");
        check(peer.give_back(lent, err), err);
        check(peer.slot_stats().loaned == 2, "loan remains until refill lands");
        check(peer.give_back_wait(lent, err), err);
        verify(experts, 3);
    }
}
void run_mixed_slot_bounds() {
    using namespace basalt::kernels::cpu;
    NativeFmt small_fmt, big_fmt;
    std::string err;
    check(native_fmt(GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, dim, dim, small_fmt, err), err);
    check(native_fmt(GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, dim, dim, big_fmt, err), err);
    check(big_fmt.bytes > small_fmt.bytes, "mixed fixture needs distinct blob sizes");
    FixtureFile file;
    std::string layout;
    uint64_t off = 0;
    std::ofstream out(file.path, std::ios::binary);
    const std::pair<int, int> types[2] = {{GGML_TYPE_Q4_K, GGML_TYPE_Q4_K}, {GGML_TYPE_Q6_K, GGML_TYPE_Q8_0}};
    const uint64_t sz[2] = {small_fmt.bytes, big_fmt.bytes};
    for (int l = 0; l < 2; ++l) {
        layout += std::to_string(l) + " " + std::to_string(types[l].first) + " " + std::to_string(types[l].second) +
                  " " + std::to_string(off) + " " + std::to_string(sz[l]) + "\n";
        for (int e = 0; e < experts; ++e) {
            std::vector<char> data((size_t) sz[l], (char) (l * experts + e + 1));
            out.write(data.data(), (std::streamsize) data.size());
        }
        off += (uint64_t) experts * sz[l];
    }
    out.close();
    check((bool) out, "write mixed expert fixture");
    check(expert_layout_load_text(layout, 2, experts, err, dim, dim), err);

    FileExpertSource src;
    check(src.open(FileRange(file.path.string()), 2, experts, err), err);
    PeerExperts peer;
    check(peer.prepare(1, src, 2, experts, dim, dim, err), err);
    // Slots 0 and 1 are small (layer 0); slot 2 is large (layer 1).
    check(peer.open_slots({(int64_t) small_fmt.bytes, (int64_t) small_fmt.bytes, (int64_t) big_fmt.bytes}, err), err);
    peer.admit(0, 0, 0);
    peer.slot_in(0, src.blob(0, 0), 0, (size_t) small_fmt.bytes);
    peer.admit(0, 1, 1);
    peer.slot_in(1, src.blob(0, 1), 0, (size_t) small_fmt.bytes);
    peer.admit(1, 0, 2);
    peer.slot_in(2, src.blob(1, 0), 0, (size_t) big_fmt.bytes);
    check(peer.read_wait(err), err);

    // Oversized place into slot 0 must fail cleanly without touching residency or adjacent slot 1.
    int64_t moved = 0;
    check(!peer.place({{0, 1 * experts + 1}}, moved, err), "oversized place must be rejected");
    check(moved == 0 && peer.residency()[0] == 0 && peer.residency()[1] == 1 && peer.residency()[experts] == 2,
          "rejected place must preserve residency");

    // Oversized reassign into slot 0 must fail cleanly without corrupting slot 1.
    check(!peer.reassign(0, 0, 1, 1, src.blob(1, 1), err), "oversized reassign must be rejected");
    std::vector<uint8_t> read((size_t) small_fmt.bytes);
    peer.slot_out(1, read.data(), 0, read.size());
    check(peer.read_wait(err), err);
    check(std::all_of(read.begin(), read.end(), [](uint8_t v) { return v == 2; }),
          "adjacent slot 1 must remain intact after rejected oversized writes");

    // Same-size place into slot 2 must succeed and write exact bytes.
    check(peer.place({{2, 1 * experts + 2}}, moved, err), err);
    check(moved == 1 && peer.residency()[1 * experts + 2] == 2 && peer.residency()[1 * experts + 0] < 0,
          "same-size place must update residency");
    std::vector<uint8_t> read_big((size_t) big_fmt.bytes);
    peer.slot_out(2, read_big.data(), 0, read_big.size());
    check(peer.read_wait(err), err);
    check(std::all_of(read_big.begin(), read_big.end(), [](uint8_t v) { return v == 1 * experts + 2 + 1; }),
          "same-size place wrote wrong bytes");

    // Cross-class isolation in PeerExperts::adapt: hot expert on big layer 1 must NOT evict cold slot on small layer 0,
    // and hot expert on small layer 0 must NOT evict cold slot on big layer 1.
    std::vector<int32_t> main_res(2 * experts, -1);
    std::vector<float> usage(2 * experts, 0.0f);
    usage[1 * experts + 4] = 50.0f;   // hot missing expert in big layer 1 (only resident big slot is 1*experts+2 with u=0)
    // Put a cold expert on small layer 0 with u=0 and make big layer 1 resident warm with u=100 so big has no swap.
    usage[1 * experts + 2] = 100.0f;
    check(peer.adapt(usage.data(), main_res.data(), 4, err, nullptr, true), err);
    peer.apply_pending(true);
    check(peer.residency()[0] == 0 && peer.residency()[1] == 1 && peer.residency()[1 * experts + 2] == 2,
          "mixed-size big candidate must not evict small-layer slots");

    std::fill(usage.begin(), usage.end(), 0.0f);
    usage[0] = 100.0f;
    usage[1] = 100.0f;
    usage[0 * experts + 4] = 50.0f;   // hot missing expert in small layer 0; big layer 1 slot 2 has u=0
    check(peer.adapt(usage.data(), main_res.data(), 4, err, nullptr, true), err);
    peer.apply_pending(true);
    check(peer.residency()[1 * experts + 2] == 2 && peer.residency()[0 * experts + 4] < 0,
          "mixed-size small candidate must not evict big-layer slot");
}

void run_cross_layer_and_hysteresis(const FixtureFile& file, size_t bytes, bool exclusive) {
    std::string err;
    FileExpertSource src;
    check(src.open(FileRange(file.path.string()), layers, experts, err), err);
    ExpertCache primary;
    if (exclusive) {
        check(primary.open(1, layers, experts, (int64_t) bytes, err), err);
        src.set_spares(2);
        check(src.pin_cache_complement(primary, err, false, {{0, 0}, {0, 1}}, -1, 0), err);
    }
    PeerExperts peer;
    check(peer.prepare(1, src, layers, experts, dim, dim, err), err);
    check(peer.open_slots(std::vector<int64_t>(2, (int64_t) bytes), err), err);
    for (int e = 0; e < 2; ++e) {
        peer.admit(0, e, e);
        peer.slot_in(e, src.blob(0, e), 0, bytes);
    }
    check(peer.read_wait(err), err);
    if (exclusive) peer.set_exclusive(&src);

    std::vector<int32_t> main_res(layers * experts, -1);
    std::vector<float> usage(layers * experts, 0.0f);
    std::vector<int32_t> rank(layers * experts, 0);
    // Equal-usage (0.0f) victims on layer 0: give expert 0 worse rank (90) and expert 1 better rank (10).
    rank[0] = 90;
    rank[1] = 10;
    // Equal-usage candidates on layer 1: expert 2 rank 5 (best), expert 3 rank 50.
    rank[experts + 2] = 5;
    rank[experts + 3] = 50;

    // Hysteresis anti-thrash: vict.u = 4.0f, cand.u = 5.6f (< 4.0*1.25 + 1.5 = 6.5f) must NOT swap.
    usage[0] = 4.0f;
    usage[1] = 4.0f;
    usage[experts + 2] = 5.6f;
    check(peer.adapt(usage.data(), main_res.data(), 1, err, rank.data(), true), err);
    peer.apply_pending(true);
    check(peer.residency()[0] == 0 && peer.residency()[1] == 1 && peer.residency()[experts + 2] < 0,
          "hysteresis must block marginal swap (5.6 vs 4.0*1.25+1.5=6.5)");

    // Crossing the bar (6.6f >= 6.5f) with equal victims/candidates: evict worse-ranked (0) and admit better-ranked (1:2).
    usage[experts + 2] = 6.6f;
    usage[experts + 3] = 6.6f;
    check(peer.adapt(usage.data(), main_res.data(), 1, err, rank.data(), true), err);
    peer.apply_pending(true);
    check(peer.residency()[0] < 0 && peer.residency()[1] == 1 && peer.residency()[experts + 2] == 0,
          "cross-layer adapt must evict worse-ranked victim and admit better-ranked candidate");
    if (exclusive) {
        check(src.has_resident(0, 0) && !src.has_resident(1, 2), "exclusive cross-layer RAM ownership");
        check(src.blob(0, 0)[0] == 1, "exclusive cross-layer eviction preserved bytes");
    }
    std::vector<uint8_t> buf(bytes);
    peer.slot_out(peer.residency()[experts + 2], buf.data(), 0, bytes);
    check(peer.read_wait(err), err);
    check(std::all_of(buf.begin(), buf.end(), [](uint8_t v) { return v == experts + 2 + 1; }),
          "cross-layer slot holds exact incoming layer 1 bytes");

    // Duplicate victim (main_res[1] >= 0) swaps even at cand.u == 2.0f.
    usage[0] = 0.0f;
    main_res[1] = 0;
    usage[1] = 100.0f;
    usage[experts + 3] = 2.0f;
    check(peer.adapt(usage.data(), main_res.data(), 1, err, rank.data(), true), err);
    peer.apply_pending(true);
    check(peer.residency()[1] < 0 && peer.residency()[experts + 3] == 1,
          "duplicate victim swaps at cand.u == 2.0");
    check(peer.slot_stats().unaccounted == 0, "unaccounted slots == 0 after cross-layer swaps");
}
}

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 2) return 77;
    try {
        using namespace basalt::kernels::cpu;
        NativeFmt fmt;
        std::string err;
        check(native_fmt(GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, dim, dim, fmt, err), err);
        std::string layout;
        FixtureFile file;
        std::ofstream out(file.path, std::ios::binary);
        for (int l = 0; l < layers; ++l) {
            layout += std::to_string(l) + " " + std::to_string(GGML_TYPE_Q4_K) + " " + std::to_string(GGML_TYPE_Q4_K) +
                      " " + std::to_string(l * experts * fmt.bytes) + " " + std::to_string(fmt.bytes) + "\n";
            for (int e = 0; e < experts; ++e) {
                std::vector<char> data(fmt.bytes, (char) (l * experts + e + 1));
                out.write(data.data(), (std::streamsize) data.size());
            }
        }
        out.close();
        check((bool) out, "write expert fixture");
        check(expert_layout_load_text(layout, layers, experts, err, dim, dim), err);
        run(file, fmt.bytes, false);
        run(file, fmt.bytes, true);
        run_cross_layer_and_hysteresis(file, fmt.bytes, false);
        run_cross_layer_and_hysteresis(file, fmt.bytes, true);
        run_mixed_slot_bounds();
        std::puts("peer promotion, refill, slot bytes, mixed-slot bounds and exclusive RAM ownership passed");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "peer_reassign_test: %s\n", e.what());
        return 1;
    }
    return 0;
}
