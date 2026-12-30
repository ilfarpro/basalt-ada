// include/basalt/core/tier_policy.hpp - the admission and placement rules of the expert tiers, free of CUDA so a
// CPU test can drive them with synthetic id streams.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace basalt::core::policy {

constexpr int kPromoteWindow = 64;              // tokens within which a repeat miss earns a VRAM slot
constexpr uint64_t kPieceBytes = 1ull << 20;    // largest single promotion copy
constexpr int kPeerGapPieces = 3;               // second card exchange pieces per layer: about what one head leaves its bus
constexpr uint64_t kPeerMoveAge = 1280;         // lookups (~32 windows) the second card's victim must be older than the main card's
constexpr int kPromoteUses = 12;                // CPU uses that earn a VRAM slot when the RAM tier caches the file
constexpr int kUseHalfLife = 128;               // tokens after which those counts halve

/// One more CPU use of an expert: true, and the count starts over, when it reaches `threshold` (1: every use admits).
inline bool count_use(uint16_t& uses, int threshold = kPromoteUses) {
    if (++uses < threshold) return false;
    uses = 0;
    return true;
}

/// Whether the tokens from `token` to `token + n` cross a multiple of `period` (0: never).
inline bool crosses(uint64_t token, uint64_t n, uint64_t period) {
    return period > 0 && token / period != (token + n) / period;
}

/// Whether the tokens from `token` to `token + n` cross a kUseHalfLife boundary.
inline bool use_half_life(uint64_t token, uint64_t n) { return crosses(token, n, kUseHalfLife); }

/// The most lookups a tier that picks its main card victims by use counts for an expert: one that was hot long ago gives way
/// within a few halvings.
constexpr uint16_t kLookCap = 15;

/// One more lookup of an expert, for a tier that picks its main card victims by use; the count stops at kLookCap.
inline void count_look(uint16_t& looks) {
    if (looks < kLookCap) ++looks;
}

/// With victims picked by use: whether a slot whose expert has `looks_a` lookups and was last used at `stamp_a` gives way
/// before one with `looks_b` and `stamp_b`. Fewer lookups first; the one used longest ago among equals.
inline bool yields_before(uint16_t looks_a, uint64_t stamp_a, uint16_t looks_b, uint64_t stamp_b) {
    return looks_a != looks_b ? looks_a < looks_b : stamp_a < stamp_b;
}

/// `last` is the token + 1 of the previous miss of an expert (0 = never); true when it falls within `window` tokens.
inline bool repeat_miss(uint64_t last, uint64_t token, int window) {
    return last != 0 && token + 1 - last <= (uint64_t) window;
}

/// Which CPU lookup the SSD share counts: one whose blob has no RAM place (the CPU reads it from the mapped file), or whose
/// RAM place a file read is filling for this very lookup (`reading`). A lookup served from a place that an earlier lookup
/// already filled is a RAM lookup: that read was counted by the lookup that started it. The SSD lookups are a subset of
/// the CPU's, so VRAM, second card, bus copy and CPU still add up to the routed lookups.
inline bool file_lookup(bool in_ram_place, bool reading) { return !in_ram_place || reading; }

/// How many experts of every layer each place holds.
struct Homes {
    int main = 0;   ///< on the main card and nowhere else; 0 when its slots are only copies of the RAM tier
    int peer = 0;   ///< on the second card and nowhere else
    int ram = 0;    ///< pinned in RAM
    int file = 0;   ///< read from the pack
};

/// `main_slots`: what the main card can hold through a prompt at the full context; `peer_slots`: the room on the second
/// card (0 without one); `ram_slots`: the room in RAM above the floor right now; `ram_cap`: the places per layer the
/// machine has for the tier whatever else is running (its total RAM less the engine's own buffers and the floor, not
/// limited to one layer's experts), or -1 when the tier's size was given and `ram_slots` is all there is.
/// The main card keeps its homes unless copies-only fits twice over: `ram_cap` takes what the second card does not and as
/// many places again as the main card would have homed (copies-only decodes slower than homes, so it is picked only where
/// RAM leaves no doubt), and `ram_slots` takes everything the tier would then hold (`left`). `ram_cap` alone cannot decide
/// it: it counts the whole machine, so on a desktop whose other programs hold RAM it says roomy while the RAM free now
/// is short, and the missing places would go to the SSD where homes, which leave their experts off the RAM tier, keep
/// every expert in RAM. The page cache never moves the choice: the free RAM read counts clean cache as free.
/// What RAM cannot take stays in the file, so a shortfall of N places puts N experts there.
inline Homes plan_homes(int n_expert, int main_slots, int peer_slots, int ram_slots, int ram_cap) {
    Homes h;
    h.peer = peer_slots < n_expert ? peer_slots : n_expert;
    const int left = n_expert - h.peer;
    const int homed = main_slots < left ? main_slots : left;
    const bool roomy = ram_slots >= left && (ram_cap < 0 || ram_cap >= left + homed);
    if (!roomy) h.main = homed;
    const int rest = left - h.main;
    h.ram = ram_slots < rest ? ram_slots : rest;
    h.file = rest - h.ram;
    return h;
}

/// Host RAM room a tier covering `n_layers` of the model's `total_layers` MoE layers counts toward `plan_homes`'s
/// `ram_cap` (the whole machine's expert RAM room shared proportionally by layer count). When this tier owns every
/// layer (`total_layers <= n_layers`, including `total_layers == 0`), returns `whole_room` unchanged.
inline uint64_t split_ram_share(uint64_t whole_room, int n_layers, int total_layers) {
    if (n_layers <= 0 || total_layers <= n_layers) return whole_room;
    const uint64_t n = (uint64_t) n_layers, t = (uint64_t) total_layers;
    return (whole_room / t) * n + (whole_room % t) * n / t;
}

/// `cap_places` for a v8 per-expert tier whose whole RAM footprint is `compact_ram_total` and whose `main_homes`
/// tiered main-card homes occupy `main_homes_bytes` of VRAM (for `min(main_homes, n_expert - min(peer_slots, n_expert))`
/// homes). Comparing excess RAM (`slice_room - compact_ram_total`) against `main_homes_bytes` rather than
/// `one_each_ram` keeps `plan_homes`'s `ram_cap >= left + homed` bar in the same byte units as tiered `main_homes`, so
/// higher tiered slot counts never flip a roomy discrete-GPU host out of copies-only mode.
inline uint64_t v8_cap_places(int n_expert, int main_homes, int peer_slots, uint64_t slice_room,
                              uint64_t compact_ram_total, uint64_t one_each_ram, uint64_t main_homes_bytes) {
    if (slice_room < compact_ram_total) return one_each_ram > 0 ? slice_room / one_each_ram : 0;
    const uint64_t excess = slice_room - compact_ram_total;
    const int left = n_expert - (peer_slots < n_expert ? peer_slots : n_expert);
    const int homed = main_homes < left ? main_homes : left;
    uint64_t extra = 0;
    if (homed > 0 && main_homes_bytes > 0) {
        const uint64_t h = (uint64_t) homed;
        if (excess >= main_homes_bytes) {
            extra = h + (one_each_ram > 0 ? (excess - main_homes_bytes) / one_each_ram : 0);
        } else {
            extra = excess <= UINT64_MAX / h
                ? (excess * h) / main_homes_bytes
                : std::min<uint64_t>(h - 1, (uint64_t) ((double) excess * ((double) h / (double) main_homes_bytes)));
        }
    } else if (one_each_ram > 0) {
        extra = excess / one_each_ram;
    }
    return (uint64_t) n_expert + 1 + extra;
}

/// Free host RAM left for the RAM expert tier on a unified-memory GPU (where GPU VRAM and host RAM share one physical
/// pool), after subtracting the main card's planned expert homes (`homes_bytes`) and their full-context prompt reserve.
inline uint64_t unified_ram_available_bytes(uint64_t host_avail, uint64_t homes_bytes, uint64_t gpu_reserve) {
    const uint64_t commit = homes_bytes <= UINT64_MAX - gpu_reserve ? homes_bytes + gpu_reserve : UINT64_MAX;
    return host_avail > commit ? host_avail - commit : 0;
}

inline uint64_t unified_ram_available(uint64_t host_avail, int main_homes, uint64_t one_each_gpu, uint64_t gpu_reserve) {
    const uint64_t homes = main_homes > 0 ? (uint64_t) main_homes * one_each_gpu : 0;
    return unified_ram_available_bytes(host_avail, homes, gpu_reserve);
}

/// Minimum `unified_ram_available_bytes(...)` needed so `want_ram` pinned RAM slots (plus one swap spare and the
/// 1/37th pinned-page tracking overhead of `ram_tier_room`) fit above `tier_reserve`.
inline uint64_t unified_ram_need_avail(uint64_t tier_reserve, uint64_t one_each_ram, int want_ram) {
    if (want_ram <= 0 || one_each_ram == 0) return tier_reserve;
    const uint64_t need_room = (uint64_t) (want_ram + 1) * one_each_ram;
    const uint64_t need_above = need_room + (need_room + 35) / 36;
    return tier_reserve <= UINT64_MAX - need_above ? tier_reserve + need_above : UINT64_MAX;
}

/// Target pinned RAM LRU slots per layer to carve from `main_homes` on a unified-memory GPU when experts spill to the
/// file (`main_homes + peer_slots < n_expert`). Keeping a small pinned RAM cache lets the async file reader and VRAM
/// promotion stay active instead of leaving cold domain experts permanently unpromotable on synchronous mmap faults.
inline int unified_file_cache_slots(int n_expert, int main_homes, int peer_slots, int top_k) {
    const int left = n_expert - (peer_slots < n_expert ? peer_slots : n_expert);
    if (left <= 0 || main_homes >= left) return 0;
    const int min_main = top_k > 1 ? top_k : 1;
    if (main_homes <= min_main) return 0;
    const int rest = left - main_homes;
    const int target = 2 * top_k > 8 ? 2 * top_k : 8;
    const int cap_main = main_homes / 4;
    int want = rest < target ? rest : target;
    if (want > cap_main) want = cap_main;
    return want > 0 ? want : 0;
}

/// Main-card home slots to yield on a unified-memory GPU so `want_ram` pinned RAM slots (plus one swap spare and the
/// 1/37th pinned-page tracking overhead of `ram_tier_room`) fit above `tier_reserve` in `host_avail`. Never shrinks
/// `main_homes` below `min_main`.
inline int unified_carve_homes(uint64_t host_avail, int main_homes, uint64_t one_each_gpu, uint64_t one_each_ram,
                               uint64_t gpu_reserve, uint64_t tier_reserve, int want_ram, int min_main) {
    if (want_ram <= 0 || main_homes <= min_main || one_each_gpu == 0 || one_each_ram == 0) return 0;
    const uint64_t need_avail = unified_ram_need_avail(tier_reserve, one_each_ram, want_ram);
    const uint64_t cur_avail = unified_ram_available(host_avail, main_homes, one_each_gpu, gpu_reserve);
    if (cur_avail >= need_avail) return 0;
    const uint64_t short_bytes = need_avail - cur_avail;
    const uint64_t raw = (short_bytes + one_each_gpu - 1) / one_each_gpu;
    const int max_carve = main_homes - min_main;
    return raw >= (uint64_t) max_carve ? max_carve : (int) raw;
}

/// Main-card home slots to yield on a unified-memory GPU when `homes` slots occupy `homes_bytes_fn(homes)` bytes of
/// VRAM (non-uniform tiered v8 layouts), so `want_ram` pinned RAM slots fit above `tier_reserve`. Never shrinks
/// `main_homes` below `min_main`.
template <class HomesBytesFn>
inline int unified_carve_homes_by_bytes(uint64_t host_avail, int main_homes, HomesBytesFn&& homes_bytes_fn,
                                        uint64_t one_each_ram, uint64_t gpu_reserve, uint64_t tier_reserve,
                                        int want_ram, int min_main) {
    if (want_ram <= 0 || main_homes <= min_main || one_each_ram == 0) return 0;
    const uint64_t need_avail = unified_ram_need_avail(tier_reserve, one_each_ram, want_ram);
    int h = main_homes;
    while (h > min_main && unified_ram_available_bytes(host_avail, homes_bytes_fn(h), gpu_reserve) < need_avail) --h;
    return main_homes - h;
}

/// Where the expert at routing rank `r` lives: the main card's homes first, then the head of the RAM tier when the
/// main card's slots copy it (`copies` slots), the second card's homes, the rest of the RAM tier, the file.
enum class Place { Main, Peer, Ram, File };
inline Place place_of_rank(const Homes& h, int copies, int r) {
    if (r < h.main) return Place::Main;
    const int lead = h.main > 0 ? 0 : copies < h.ram ? copies : h.ram;
    if (r - h.main < lead) return Place::Ram;
    if (r - h.main - lead < h.peer) return Place::Peer;
    return r < h.main + h.peer + h.ram ? Place::Ram : Place::File;
}

/// Several second cards: card c holds the second-card homes of layers [lo[c], hi[c]) and of no other layer, so each layer
/// still has exactly one second card. Blocks are contiguous and differ by at most one layer, the larger ones first.
struct PeerBlocks {
    std::vector<int> lo, hi;
};
inline PeerBlocks split_layers(int n_layers, int n_cards) {
    PeerBlocks b;
    const int each = n_layers / n_cards, extra = n_layers % n_cards;
    for (int c = 0, at = 0; c < n_cards; ++c) {
        b.lo.push_back(at);
        at += each + (c < extra ? 1 : 0);
        b.hi.push_back(at);
    }
    return b;
}
inline int owner_of(const PeerBlocks& b, int layer) {
    for (size_t c = 0; c < b.lo.size(); ++c)
        if (layer >= b.lo[c] && layer < b.hi[c]) return (int) c;
    return -1;
}
/// The second-card homes every layer gets: the fewest any card holds for its own block. `block_bytes[c]`: one slot in
/// every layer of card c's block (256-rounded blobs, the per-layer term of the tier's `one_each`); `reserve`: what each
/// card leaves free. One card with every layer is the single second card's count.
inline int uniform_peer_slots(const std::vector<uint64_t>& room, const std::vector<uint64_t>& block_bytes, uint64_t reserve,
                              int n_expert) {
    uint64_t slots = (uint64_t) n_expert;
    for (size_t c = 0; c < room.size(); ++c)
        slots = std::min<uint64_t>(slots, room[c] > reserve && block_bytes[c] > 0 ? (room[c] - reserve) / block_bytes[c] : 0);
    return (int) slots;
}
/// Blocks sized to each card's room: the contiguous split, in card order and with every card holding at least one layer,
/// that gives every layer the most second-card homes `homes` such that each card's block fits:
/// homes * (one slot in every layer of the block) <= room - reserve. `layer_bytes[l]`: one slot of layer l (256-rounded,
/// as the tier's one_each). `homes` 0 (blocks by count, for the record) when even one home per layer does not fit or there
/// are more cards than layers. Feasibility only falls as homes rise, so a binary search finds the best count; each count
/// is checked exactly over every contiguous split (reach[c][i]: the first c cards can hold the first i layers). Filling
/// each card as far as it goes is NOT enough when the cards' rooms differ: a big early block can starve a small card.
/// Reserves are in bytes. Missing entries use zero and extra entries are ignored.
inline PeerBlocks split_by_bytes(const std::vector<uint64_t>& layer_bytes, const std::vector<uint64_t>& room,
                                 const std::vector<uint64_t>& reserves, int n_expert, int& homes) {
    const int L = (int) layer_bytes.size(), n = (int) room.size();
    auto fits_h = [&](uint64_t h) {
        std::vector<uint8_t> reach((size_t) (n + 1) * (size_t) (L + 1), 0);
        reach[0] = 1;
        for (int c = 0; c < n; ++c) {
            const uint64_t reserve = (size_t) c < reserves.size() ? reserves[(size_t) c] : 0;
            const uint64_t cap = room[(size_t) c] > reserve ? room[(size_t) c] - reserve : 0;
            for (int i = 0; i < L; ++i) {
                if (!reach[(size_t) c * (size_t) (L + 1) + (size_t) i]) continue;
                uint64_t sum = 0;
                for (int j = i; j < L; ++j) {   // card c takes layers [i, j]
                    const uint64_t lb = layer_bytes[(size_t) j];
                    if (sum > cap || lb > cap - sum) break;
                    sum += lb;
                    if (sum > 0 && h > cap / sum) break;
                    reach[(size_t) (c + 1) * (size_t) (L + 1) + (size_t) (j + 1)] = 1;
                }
            }
        }
        return reach[(size_t) n * (size_t) (L + 1) + (size_t) L] != 0;
    };
    homes = 0;
    PeerBlocks best = split_layers(L, n > 0 ? n : 1);
    if (n < 1 || n > L) return best;
    int lo = 1, hi = n_expert;
    while (lo <= hi) {
        const int mid = lo + (hi - lo) / 2;
        if (fits_h((uint64_t) mid)) {
            homes = mid;
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    if (homes <= 0) return best;
    // Among splits that achieve `homes`, minimize load-ratio variance across cards; ties favor earlier larger blocks.
    double total_w = 0.0, total_cap = 0.0;
    std::vector<uint64_t> caps((size_t) n, 0);
    for (int c = 0; c < n; ++c) {
        const uint64_t reserve = (size_t) c < reserves.size() ? reserves[(size_t) c] : 0;
        caps[(size_t) c] = room[(size_t) c] > reserve ? room[(size_t) c] - reserve : 0;
        total_cap += (double) caps[(size_t) c];
    }
    for (int l = 0; l < L; ++l) total_w += (double) layer_bytes[(size_t) l];
    const double target = total_cap > 0.0 ? total_w / total_cap : 0.0;
    std::vector<std::vector<int>> from((size_t) n + 1, std::vector<int>((size_t) L + 1, -1));
    std::vector<std::vector<double>> dp((size_t) n + 1, std::vector<double>((size_t) L + 1, 0.0));
    from[0][0] = 0;
    for (int c = 0; c < n; ++c) {
        const uint64_t cap = caps[(size_t) c];
        for (int i = 0; i < L; ++i) {
            if (from[(size_t) c][(size_t) i] < 0) continue;
            uint64_t sum = 0;
            for (int j = i; j < L; ++j) {
                const uint64_t lb = layer_bytes[(size_t) j];
                if (sum > cap || lb > cap - sum) break;
                sum += lb;
                if (sum > 0 && (uint64_t) homes > cap / sum) break;
                const double ratio = cap > 0 ? (double) sum / (double) cap : 0.0;
                const double diff = ratio - target;
                const double cost = dp[(size_t) c][(size_t) i] + diff * diff;
                int& prev = from[(size_t) c + 1][(size_t) j + 1];
                double& cur = dp[(size_t) c + 1][(size_t) j + 1];
                if (prev < 0 || cost < cur - 1e-12 || (std::abs(cost - cur) <= 1e-12 && i > prev)) {
                    cur = cost;
                    prev = i;
                }
            }
        }
    }
    best.lo.assign((size_t) n, 0);
    best.hi.assign((size_t) n, 0);
    for (int c = n, i = L; c > 0; --c) {
        best.hi[(size_t) c - 1] = i;
        i = from[(size_t) c][(size_t) i];
        best.lo[(size_t) c - 1] = i;
    }
    return best;
}
inline PeerBlocks split_by_bytes(const std::vector<uint64_t>& layer_bytes, const std::vector<uint64_t>& room, uint64_t reserve,
                                 int n_expert, int& homes) {
    return split_by_bytes(layer_bytes, room, std::vector<uint64_t>(room.size(), reserve), n_expert, homes);
}

/// Fills each peer card's layer block independently up to `room[c] - reserve[c] - read_past` using uniform `layer_bytes`.
/// Gives every layer in a block the same floor count first, then assigns remaining single-slot slack by `layer_weights`.
inline std::vector<int> fill_peer_block_slots(const PeerBlocks& blocks, const std::vector<uint64_t>& layer_bytes,
                                              const std::vector<uint64_t>& room, const std::vector<uint64_t>& reserve,
                                              int n_expert, const std::vector<int>& max_per_layer = {},
                                              const std::vector<float>& layer_weights = {},
                                              uint64_t read_past = 0) {
    const size_t L = layer_bytes.size();
    std::vector<int> out(L, 0);
    if (blocks.lo.empty() || blocks.lo.size() != blocks.hi.size() || blocks.lo.size() != room.size() ||
        blocks.lo.size() != reserve.size() || n_expert <= 0)
        return out;
    const bool has_max = max_per_layer.size() == L;
    const bool has_w = layer_weights.size() == L;
    std::vector<int> ord;
    for (size_t c = 0; c < blocks.lo.size(); ++c) {
        const int lo = blocks.lo[c], hi = blocks.hi[c];
        if (lo < 0 || hi <= lo || (size_t) hi > L) continue;
        const uint64_t cap = room[c] > reserve[c] + read_past ? room[c] - reserve[c] - read_past : 0;
        uint64_t step = 0;
        int min_cap = n_expert;
        for (int l = lo; l < hi; ++l) {
            const int lim = has_max ? std::clamp(max_per_layer[(size_t) l], 0, n_expert) : n_expert;
            min_cap = std::min(min_cap, lim);
            step += layer_bytes[(size_t) l];
        }
        const int h = (step > 0 && min_cap > 0) ? (int) std::min<uint64_t>(cap / step, (uint64_t) min_cap) : 0;
        uint64_t used = (uint64_t) h * step;
        for (int l = lo; l < hi; ++l) out[(size_t) l] = h;
        ord.clear();
        ord.reserve((size_t) (hi - lo));
        for (int l = lo; l < hi; ++l) ord.push_back(l);
        if (has_w) {
            std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) {
                const float wa = layer_weights[(size_t) a], wb = layer_weights[(size_t) b];
                return wa != wb ? wa > wb : a < b;
            });
        }
        while (true) {
            bool added = false;
            for (int l : ord) {
                const int lim = has_max ? std::clamp(max_per_layer[(size_t) l], 0, n_expert) : n_expert;
                const uint64_t b = layer_bytes[(size_t) l];
                if (out[(size_t) l] < lim && b > 0 && used <= cap && b <= cap - used) {
                    used += b;
                    ++out[(size_t) l];
                    added = true;
                }
            }
            if (!added) break;
        }
    }
    return out;
}

/// Fills each peer card independently using `fetch_reserve`, retrying a card with `base_reserve` if its block gets 0.
inline std::vector<int> uniform_peer_layer_slots(const PeerBlocks& blocks, const std::vector<uint64_t>& layer_bytes,
                                                 const std::vector<uint64_t>& room,
                                                 const std::vector<uint64_t>& fetch_reserve,
                                                 const std::vector<uint64_t>& base_reserve, int n_expert,
                                                 const std::vector<int>& max_per_layer = {},
                                                 const std::vector<float>& layer_weights = {},
                                                 uint64_t read_past = 64) {
    const size_t L = layer_bytes.size();
    std::vector<int> out(L, 0);
    if (blocks.lo.empty() || blocks.lo.size() != blocks.hi.size() || blocks.lo.size() != room.size() ||
        blocks.lo.size() != fetch_reserve.size() || blocks.lo.size() != base_reserve.size() || n_expert <= 0)
        return out;
    for (size_t c = 0; c < blocks.lo.size(); ++c) {
        const PeerBlocks one{{blocks.lo[c]}, {blocks.hi[c]}};
        std::vector<int> got = fill_peer_block_slots(one, layer_bytes, {room[c]}, {fetch_reserve[c]}, n_expert,
                                                     max_per_layer, layer_weights, read_past);
        int lo_h = n_expert;
        for (int l = blocks.lo[c]; l < blocks.hi[c] && l >= 0 && (size_t) l < L; ++l)
            lo_h = std::min(lo_h, got[(size_t) l]);
        if (lo_h == 0 && base_reserve[c] < fetch_reserve[c]) {
            got = fill_peer_block_slots(one, layer_bytes, {room[c]}, {base_reserve[c]}, n_expert, max_per_layer,
                                        layer_weights, read_past);
        }
        for (int l = blocks.lo[c]; l < blocks.hi[c] && l >= 0 && (size_t) l < L; ++l)
            out[(size_t) l] = got[(size_t) l];
    }
    return out;
}

/// A second-card slot in its own card's numbering: the card's first layer starts at 0. The tier's global slot of
/// (layer, n) is layer * homes_peer + n.
inline int32_t local_slot(const PeerBlocks& b, int homes_peer, int layer, int n) {
    return (int32_t) ((layer - b.lo[(size_t) owner_of(b, layer)]) * homes_peer + n);
}

/// Split homes: every second card holds a share of every layer's second-card homes, instead of a block of layers. The
/// layer's peer rank n (0 <= n < total) goes to card `card[n]` as that card's `at[n]`-th slot of the layer, the same in every
/// layer; card c numbers its own slots from 0, layer by layer, `per[c]` to a layer.
struct PeerSplit {
    std::vector<int> per;        ///< [card] its slots in each layer
    std::vector<uint8_t> card;   ///< [n] the card holding peer rank n of a layer
    std::vector<int> at;         ///< [n] which of that card's slots in the layer it takes
    bool on() const { return !card.empty(); }
    int total() const { return (int) card.size(); }
    int32_t local(int layer, int n) const { return (int32_t) ((int64_t) layer * per[card[(size_t) n]] + at[(size_t) n]); }
};

/// What each card holds of every layer when the block deal gave card c `homes` slots in each layer of its block
/// (`block_unit[c]`: the bytes of one slot in each of those layers) and `all_unit` is the bytes of one slot in every layer:
/// the most slots a layer that fit in those bytes, so no card holds more than the block deal gave it.
inline std::vector<int> split_counts(int homes, const std::vector<uint64_t>& block_unit, uint64_t all_unit) {
    std::vector<int> per(block_unit.size(), 0);
    if (homes <= 0 || all_unit == 0) return per;
    for (size_t c = 0; c < per.size(); ++c) per[c] = (int) std::min<uint64_t>((uint64_t) homes, (uint64_t) homes * block_unit[c] / all_unit);
    return per;
}

/// The hottest peer ranks go round the cards by smooth weighted round robin: each rank to the card with the most credit
/// among those with slots left, so a card's share of the hot ranks follows its weight and each card ends with exactly
/// `per[c]`. `weight[c]` <= 0 or a missing weight counts as `per[c]` (the cards' slot shares). Deterministic: the same
/// counts and weights give the same split, ties to the lower card.
inline PeerSplit split_homes(const std::vector<int>& per, const std::vector<double>& weight = {}) {
    PeerSplit s;
    s.per = per;
    const size_t n = per.size();
    int total = 0;
    for (int p : per) total += p;
    std::vector<double> w(n), credit(n, 0.0);
    for (size_t c = 0; c < n; ++c) w[c] = c < weight.size() && weight[c] > 0 ? weight[c] : (double) per[c];
    std::vector<int> used(n, 0);
    for (int r = 0; r < total; ++r) {
        double live = 0;
        for (size_t c = 0; c < n; ++c)
            if (used[c] < per[c]) {
                credit[c] += w[c];
                live += w[c];
            }
        size_t best = n;
        for (size_t c = 0; c < n; ++c)
            if (used[c] < per[c] && (best == n || credit[c] > credit[best])) best = c;
        credit[best] -= live;
        s.card.push_back((uint8_t) best);
        s.at.push_back(used[best]++);
    }
    return s;
}

/// The split of only the first `homes` peer ranks of a layer, when the plan keeps fewer second-card homes than were dealt;
/// each card keeps the slots of those ranks (the empty split when none).
inline PeerSplit split_trim(const PeerSplit& s, int homes) {
    PeerSplit t;
    t.per.assign(s.per.size(), 0);
    for (int n = 0; n < homes && n < s.total(); ++n) {
        t.card.push_back(s.card[(size_t) n]);
        t.at.push_back(s.at[(size_t) n]);
        ++t.per[s.card[(size_t) n]];
    }
    return t;
}

/// Exact uniform peer homes per layer when each peer slot is sized to its assigned expert's 256-byte-aligned blob
/// (`ranked_bytes[layer][rank_offset[layer] + s]`). Each peer card `c` owns `[blocks.lo[c], blocks.hi[c])` and must fit
/// all `h` slots across its block plus `read_past` within `room[c] - reserve[c]`. Caps at `n_expert - rank_offset[l]`.
inline int compact_peer_slots(const PeerBlocks& blocks, const std::vector<std::vector<uint64_t>>& ranked_bytes,
                              const std::vector<int>& rank_offset, const std::vector<uint64_t>& room,
                              const std::vector<uint64_t>& reserve, int n_expert, uint64_t read_past = 64) {
    if (blocks.lo.empty() || blocks.lo.size() != blocks.hi.size() || blocks.lo.size() != room.size() ||
        blocks.lo.size() != reserve.size() || n_expert <= 0)
        return 0;
    int best = n_expert;
    for (size_t c = 0; c < blocks.lo.size(); ++c) {
        const uint64_t cap = room[c] > reserve[c] + read_past ? room[c] - reserve[c] - read_past : 0;
        int max_c = n_expert;
        for (int l = blocks.lo[c]; l < blocks.hi[c]; ++l) {
            if (l < 0 || l >= (int) ranked_bytes.size()) return 0;
            const int off = l < (int) rank_offset.size() ? std::max(0, rank_offset[(size_t) l]) : 0;
            const int avail = std::min(n_expert, (int) ranked_bytes[(size_t) l].size()) - off;
            max_c = std::min(max_c, std::max(0, avail));
        }
        uint64_t used = 0;
        int h = 0;
        for (; h < max_c; ++h) {
            uint64_t step = 0;
            for (int l = blocks.lo[c]; l < blocks.hi[c]; ++l) {
                const int off = l < (int) rank_offset.size() ? std::max(0, rank_offset[(size_t) l]) : 0;
                const uint64_t b = ranked_bytes[(size_t) l][(size_t) (off + h)];
                step += (b + 255) / 256 * 256;
            }
            if (used + step > cap) break;
            used += step;
        }
        best = std::min(best, h);
    }
    return best;
}

/// Contiguous peer-card layer split using exact 256B-aligned per-expert sizes starting at `rank_offset[l]`.
/// Maximizes uniform feasible `homes`, then balances load-ratio variance across cards (ties favor earlier larger blocks).
inline PeerBlocks split_compact_peer_blocks(const std::vector<std::vector<uint64_t>>& ranked_bytes,
                                            const std::vector<int>& rank_offset, const std::vector<uint64_t>& room,
                                            const std::vector<uint64_t>& reserve, int n_expert, int& homes,
                                            uint64_t read_past = 64) {
    const int L = (int) ranked_bytes.size(), n = (int) room.size();
    homes = 0;
    PeerBlocks best = split_layers(std::max(L, 0), std::max(n, 1));
    if (L <= 0 || n < 1 || n > L || room.size() != reserve.size() || n_expert <= 0) return best;
    std::vector<uint64_t> caps((size_t) n, 0);
    for (int c = 0; c < n; ++c)
        caps[(size_t) c] = room[(size_t) c] > reserve[(size_t) c] + read_past ? room[(size_t) c] - reserve[(size_t) c] - read_past : 0;
    std::vector<std::vector<uint64_t>> pref((size_t) L);
    int max_avail = n_expert;
    for (int l = 0; l < L; ++l) {
        const int off = l < (int) rank_offset.size() ? std::max(0, rank_offset[(size_t) l]) : 0;
        const int avail = std::max(0, std::min(n_expert, (int) ranked_bytes[(size_t) l].size()) - off);
        max_avail = std::min(max_avail, avail);
        pref[(size_t) l].resize((size_t) avail + 1, 0);
        for (int k = 0; k < avail; ++k) {
            const uint64_t b = ranked_bytes[(size_t) l][(size_t) (off + k)];
            pref[(size_t) l][(size_t) k + 1] = pref[(size_t) l][(size_t) k] + (b + 255) / 256 * 256;
        }
    }
    if (max_avail <= 0) return best;
    auto fits_h = [&](int h) {
        std::vector<uint8_t> reach((size_t) (n + 1) * (size_t) (L + 1), 0);
        reach[0] = 1;
        for (int c = 0; c < n; ++c) {
            const uint64_t cap = caps[(size_t) c];
            for (int i = 0; i < L; ++i) {
                if (!reach[(size_t) c * (size_t) (L + 1) + (size_t) i]) continue;
                uint64_t sum = 0;
                for (int j = i; j < L; ++j) {
                    const uint64_t w = pref[(size_t) j][(size_t) h];
                    if (sum > cap || w > cap - sum) break;
                    sum += w;
                    reach[(size_t) (c + 1) * (size_t) (L + 1) + (size_t) (j + 1)] = 1;
                }
            }
        }
        return reach[(size_t) n * (size_t) (L + 1) + (size_t) L] != 0;
    };
    int lo = 1, hi = max_avail;
    while (lo <= hi) {
        const int mid = lo + (hi - lo) / 2;
        if (fits_h(mid)) {
            homes = mid;
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    if (homes <= 0) return best;
    double total_w = 0.0, total_cap = 0.0;
    for (int c = 0; c < n; ++c) total_cap += (double) caps[(size_t) c];
    for (int l = 0; l < L; ++l) total_w += (double) pref[(size_t) l][(size_t) homes];
    const double target = total_cap > 0.0 ? total_w / total_cap : 0.0;
    std::vector<std::vector<int>> from((size_t) n + 1, std::vector<int>((size_t) L + 1, -1));
    std::vector<std::vector<double>> dp((size_t) n + 1, std::vector<double>((size_t) L + 1, 0.0));
    from[0][0] = 0;
    for (int c = 0; c < n; ++c) {
        const uint64_t cap = caps[(size_t) c];
        for (int i = 0; i < L; ++i) {
            if (from[(size_t) c][(size_t) i] < 0) continue;
            uint64_t sum = 0;
            for (int j = i; j < L; ++j) {
                const uint64_t w = pref[(size_t) j][(size_t) homes];
                if (sum > cap || w > cap - sum) break;
                sum += w;
                const double ratio = cap > 0 ? (double) sum / (double) cap : 0.0;
                const double diff = ratio - target;
                const double cost = dp[(size_t) c][(size_t) i] + diff * diff;
                int& prev = from[(size_t) c + 1][(size_t) j + 1];
                double& cur = dp[(size_t) c + 1][(size_t) j + 1];
                if (prev < 0 || cost < cur - 1e-12 || (std::abs(cost - cur) <= 1e-12 && i > prev)) {
                    cur = cost;
                    prev = i;
                }
            }
        }
    }
    best.lo.assign((size_t) n, 0);
    best.hi.assign((size_t) n, 0);
    for (int c = n, i = L; c > 0; --c) {
        best.hi[(size_t) c - 1] = i;
        i = from[(size_t) c][(size_t) i];
        best.lo[(size_t) c - 1] = i;
    }
    return best;
}

/// Fills each peer card independently with exact 256B-aligned per-expert blobs starting at `rank_offset[l]`.
/// Uses `fetch_reserve` first and retries a card with `base_reserve` only if its uniform floor is 0.
inline std::vector<int> compact_peer_layer_slots(const PeerBlocks& blocks,
                                                 const std::vector<std::vector<uint64_t>>& ranked_bytes,
                                                 const std::vector<int>& rank_offset,
                                                 const std::vector<uint64_t>& room,
                                                 const std::vector<uint64_t>& fetch_reserve,
                                                 const std::vector<uint64_t>& base_reserve, int n_expert,
                                                 const std::vector<float>& layer_weights = {},
                                                 uint64_t read_past = 64) {
    const size_t L = ranked_bytes.size();
    std::vector<int> out(L, 0);
    if (blocks.lo.empty() || blocks.lo.size() != blocks.hi.size() || blocks.lo.size() != room.size() ||
        blocks.lo.size() != fetch_reserve.size() || blocks.lo.size() != base_reserve.size() || n_expert <= 0)
        return out;
    const bool has_w = layer_weights.size() == L;
    auto align256 = [](uint64_t b) { return (b + 255) / 256 * 256; };
    std::vector<int> counts, off, avail, ord;
    for (size_t c = 0; c < blocks.lo.size(); ++c) {
        const int lo = blocks.lo[c], hi = blocks.hi[c];
        if (lo < 0 || hi <= lo || (size_t) hi > L) continue;
        const int nl = hi - lo;
        off.resize((size_t) nl);
        avail.resize((size_t) nl);
        int min_avail = n_expert;
        for (int k = 0; k < nl; ++k) {
            const int l = lo + k;
            off[(size_t) k] = l < (int) rank_offset.size() ? std::max(0, rank_offset[(size_t) l]) : 0;
            avail[(size_t) k] = std::max(0, std::min(n_expert, (int) ranked_bytes[(size_t) l].size()) - off[(size_t) k]);
            min_avail = std::min(min_avail, avail[(size_t) k]);
        }
        ord.resize((size_t) nl);
        for (int k = 0; k < nl; ++k) ord[(size_t) k] = k;
        if (has_w) {
            std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) {
                const float wa = layer_weights[(size_t) (lo + a)], wb = layer_weights[(size_t) (lo + b)];
                return wa != wb ? wa > wb : a < b;
            });
        }
        auto fill_card = [&](uint64_t res) {
            counts.assign((size_t) nl, 0);
            const uint64_t cap = room[c] > res + read_past ? room[c] - res - read_past : 0;
            uint64_t used = 0;
            int h = 0;
            for (; h < min_avail; ++h) {
                uint64_t step = 0;
                bool overflow = false;
                for (int k = 0; k < nl; ++k) {
                    const uint64_t b = align256(ranked_bytes[(size_t) (lo + k)][(size_t) (off[(size_t) k] + h)]);
                    if (step > cap || b > cap - step) { overflow = true; break; }
                    step += b;
                }
                if (overflow || step > cap - used) break;
                used += step;
            }
            std::fill(counts.begin(), counts.end(), h);
            while (true) {
                bool added = false;
                for (int k : ord) {
                    if (counts[(size_t) k] >= avail[(size_t) k]) continue;
                    const uint64_t b = align256(
                        ranked_bytes[(size_t) (lo + k)][(size_t) (off[(size_t) k] + counts[(size_t) k])]);
                    if (b > 0 && used <= cap && b <= cap - used) {
                        used += b;
                        ++counts[(size_t) k];
                        added = true;
                    }
                }
                if (!added) break;
            }
            return h;
        };
        const int h = fill_card(fetch_reserve[c]);
        if (h == 0 && base_reserve[c] < fetch_reserve[c]) (void) fill_card(base_reserve[c]);
        for (int k = 0; k < nl; ++k) out[(size_t) (lo + k)] = counts[(size_t) k];
    }
    return out;
}

/// Slots per layer in proportion to `weights` (one per layer), `per_layer` a layer on average: the same total as every layer
/// holding `per_layer`, each layer within [lo, hi]. Shares are rounded down, then the slots left go one at a time to the
/// layers furthest below their exact share (the lower layer first on a tie), so the same weights always give the same
/// layout. When the bounds cannot hold the total, it holds as much of it as they allow.
inline std::vector<int64_t> layer_slots(int64_t per_layer, const std::vector<float>& weights, int64_t lo, int64_t hi) {
    const size_t n = weights.size();
    std::vector<int64_t> out(n, 0);
    if (n == 0) return out;
    const int64_t total = per_layer * (int64_t) n;
    double sum = 0;
    for (float w : weights) sum += w > 0 ? w : 0;
    std::vector<double> exact(n);
    for (size_t l = 0; l < n; ++l) exact[l] = sum > 0 ? (double) total * (weights[l] > 0 ? weights[l] : 0) / sum : (double) per_layer;
    int64_t have = 0;
    for (size_t l = 0; l < n; ++l) {
        out[l] = std::clamp<int64_t>((int64_t) exact[l], lo, hi);
        have += out[l];
    }
    while (have != total) {
        const bool up = have < total;
        size_t pick = n;
        double gap = 0;
        for (size_t l = 0; l < n; ++l) {
            if (up ? out[l] >= hi : out[l] <= lo) continue;
            const double g = up ? exact[l] - (double) out[l] : (double) out[l] - exact[l];
            if (pick == n || g > gap) {
                pick = l;
                gap = g;
            }
        }
        if (pick == n) break;
        out[pick] += up ? 1 : -1;
        have += up ? 1 : -1;
    }
    return out;
}

/// Misses of a layer go half to the CPU (rounded up) and the rest to the bus; the file-backed ones can only go to the
/// CPU. Returns how many of the `pinned` misses the bus fetches, given `file` file-backed misses.
inline int bus_count(int pinned, int file) {
    const int m = pinned + file;
    const int cpu = (m + 1) / 2 > file ? (m + 1) / 2 : file;
    const int n = m - cpu;
    return n < 0 ? 0 : n > pinned ? pinned : n;
}

/// Scratch slots on a second card for the misses its own link fetches: the most a layer sends it.
constexpr int kPeerFetchSlots = 8;

/// Splits `bus` PCIe-fetched misses between the main card's link (`link0`) and the peer card's link (`link1`),
/// weighted by their measured PCIe link rates. On symmetric links (`link0 == link1`), equals `bus / 2` for `bus >= 2`;
/// on asymmetric links (e.g., PCIe 5.0 x16 + PCIe 4.0 x4), keeps proportionally more misses on the faster link so the
/// slower link never becomes the straggler for the adaptive bus controller.
inline int adaptive_peer_bus_count(int bus, double link0 = 1.0, double link1 = 1.0) {
    if (bus < 2) return 0;
    if (link0 <= 0.0 || link1 <= 0.0) return bus / 2;
    const double share = link1 / (link0 + link1);
    const int n = (int) std::floor((double) bus * share + 1e-9);
    return std::clamp(n, 0, bus - 1);
}

/// Of the bus's misses (bus_count), how many a second card fetches over its own link and computes, the main card's link
/// taking the rest. Splits evenly across both links whenever the bus takes at least two misses (including odd miss counts
/// in speculative/batched windows where one link carrying 3+ blobs would bottleneck behind the CPU).
inline int peer_bus_count(int pinned, int file) { return adaptive_peer_bus_count(bus_count(pinned, file)); }

/// The bus's share of the misses an adaptive split hands to the PCIe bus instead of the CPU experts, per card and
/// decode-window regime (bus_regime): it starts at the even split, where adaptive_bus_count is bus_count, and walks
/// by kBusShareStep toward whatever the machine's bus and CPU finish first.
constexpr float kBusShareInit = 0.50f;
constexpr float kBusShareMin = 0.15f;
constexpr float kBusShareMax = 0.95f;
constexpr float kBusShareStep = 0.005f;
constexpr float kBusShareFastStep = 0.025f;
constexpr uint32_t kBusShareFastObs = 24;   // first N paired CPU+bus observations per regime
constexpr int kBusSmallMaxTokens = 2;   // a window of at most this many tokens is the small regime
constexpr int kBusRegimes = 2;

/// The regime a window of `n_tokens` decodes in: 0 the short windows, 1 the longer ones; their bus fetches and CPU
/// experts overlap differently, so each keeps its own share.
inline int bus_regime(int n_tokens) { return n_tokens <= kBusSmallMaxTokens ? 0 : 1; }

/// Like bus_count, at `share` instead of the even split: of `pinned + file` misses, `share` of them (rounded down)
/// would go to the bus, keeping at least 1 probe fetch whenever `pinned > 0` and `m >= 2` so small-K single-token
/// windows (e.g. K=6 at kBusShareMin=0.15) still observe fetch_ev_ and can recover from the floor; the CPU keeps every
/// file-backed miss and the bus never takes more than `pinned`. At share == kBusShareInit this is exactly bus_count.
inline int adaptive_bus_count(int pinned, int file, float share) {
    const float s = std::clamp(share, kBusShareMin, kBusShareMax);
    const int m = pinned + file;
    // A measured share above the even split means PCIe has proven faster than the CPU, so round to the nearest miss
    // instead of flooring: a single pinned miss (m == 1) then goes over the bus instead of blocking the CPU. At or
    // below the even split the floor keeps adaptive_bus_count(pinned, file, kBusShareInit) == bus_count(pinned, file).
    int want_bus = s > 0.55f ? (int) ((float) m * s + 0.5f) : (int) ((float) m * s);
    if (want_bus == 0 && pinned > 0 && m >= 2) want_bus = 1;
    const int cpu = std::max(file, m - want_bus);
    const int n = m - cpu;
    return n < 0 ? 0 : n > pinned ? pinned : n;
}

/// One fetch observation (the CPU share joined, the bus not awaited): the share shrinks when the bus was still busy,
/// grows when it was idle, and always stays in [kBusShareMin, kBusShareMax]. The first kBusShareFastObs observations of
/// a regime ramp by kBusShareFastStep so a short cold probe reaches the measured split quickly.
inline float update_bus_share(float share, bool bus_busy, uint32_t obs = kBusShareFastObs) {
    const float step = obs < kBusShareFastObs ? kBusShareFastStep : kBusShareStep;
    const float next = share + (bus_busy ? -step : step);
    return next < kBusShareMin ? kBusShareMin : next > kBusShareMax ? kBusShareMax : next;
}

/// The second card's share is queued before its plan, so its grouped kernels run this many groups side by side and stride
/// over the rest: about the experts a window of `n_tok` rows sends it.
inline int64_t peer_groups(int n_tok) { return 2 * (int64_t) n_tok + 1; }

/// Copies of at most kPieceBytes needed for `bytes`.
inline int pieces(uint64_t bytes) { return (int) ((bytes + kPieceBytes - 1) / kPieceBytes); }

/// Slots per layer that fit in `free_bytes` with `keep` left free; at most `most`.
inline int64_t slots_beside(uint64_t free_bytes, uint64_t keep, uint64_t one_each, int64_t most) {
    if (free_bytes <= keep || one_each == 0 || most <= 0) return 0;
    const uint64_t n = (free_bytes - keep) / one_each;
    return n < (uint64_t) most ? (int64_t) n : most;
}

/// Homes per layer that fit in `free_bytes` with `keep` left free and `per_off` more for each of the `most` experts a layer
/// leaves off the card (a prompt's staging of it): h one_each + (most - h) per_off + keep <= free_bytes. A home that
/// takes no more than the staging it spares fits none, as with no room.
inline int64_t homes_beside(uint64_t free_bytes, uint64_t keep, uint64_t one_each, uint64_t per_off, int64_t most) {
    if (most <= 0 || (per_off > 0 && per_off >= one_each)) return 0;
    return slots_beside(free_bytes, keep + (uint64_t) most * per_off, one_each - per_off, most);
}

/// Extra slots per layer beside `per_layer` open ones: what `free_bytes` holds above the tier's own room (`room`) and the
/// reserve (`floor`), within the expert count and the slot cap (`cap` < 0: none).
inline int64_t grow_slots(uint64_t free_bytes, uint64_t room, uint64_t floor, uint64_t one_each, int64_t per_layer, int n_expert, int64_t cap) {
    const int64_t limit = cap >= 0 && cap < n_expert ? cap : n_expert;
    return slots_beside(free_bytes, room + floor, one_each, limit - per_layer);
}

/// The bytes of a KV floor held before the tier opens that an arrangement counts free: the floor (`floor_bytes`), at most
/// one whole-context conversation (`one_conv`) and the caches' share of the room the arrangement leaves (`caches`), never
/// the kernel modules' part of that room (`beside` less `modules`). Prompt workspaces cannot live in a floor's pages, so
/// room that holds workspaces alone counts none of it.
inline uint64_t kv_floor_credit(uint64_t floor_bytes, uint64_t one_conv, uint64_t caches, uint64_t beside, uint64_t modules) {
    const uint64_t room = beside > modules ? beside - modules : 0;
    return std::min(std::min(floor_bytes, one_conv), std::min(caches, room));
}

/// Whether a tier of `base` + `ext` slots per layer honours an exact count of `asked` per layer (`asked` <= 0: auto,
/// anything goes). The plan caps its slots at the count, so fewer than it means the card could not hold it.
inline bool holds_exact(int64_t asked, int64_t base, int64_t ext) { return asked <= 0 || base + ext >= asked; }

/// The bytes of slot state a start keeps free beside the tier, `slot` bytes for each of `slots` slots. A tier that learns
/// lends its slots to the state of a slot that starts later, so it keeps one slot's; a frozen tier cannot give anything up
/// afterwards, so it keeps every slot's, or the slots past the first few that fit would all wait.
inline uint64_t slot_state_room(uint64_t slot, int slots, bool frozen) {
    return slot * (uint64_t) (frozen && slots > 1 ? slots : 1);
}

/// Copies-only beside a second card: how many of a layer's `base_n` copy slots take an expert the second card homes.
/// The RAM head (`homes_ram` experts) is held in RAM anyway; the slots past it fill from RAM too, up to `places` RAM
/// places a layer, and never past what the second card homes (`homes_peer`). The start's estimate and the load both
/// count with this, so they agree.
inline int lead_dup_in_layer(int base_n, int homes_ram, int homes_peer, int places) {
    const int upto = base_n < places ? base_n : places;
    const int n = upto - homes_ram;
    return n <= 0 ? 0 : n < homes_peer ? n : homes_peer;
}

/// The most RAM places a layer (from `homes_ram` up to `cap`) whose duplicates fit in `room_bytes`, where
/// `bytes_for(places)` is the bytes of every layer's duplicates at that many places (never less as places grow).
template <class BytesFn>
inline int lead_places_fit(int homes_ram, int cap, uint64_t room_bytes, BytesFn&& bytes_for) {
    int lo = homes_ram, hi = cap > homes_ram ? cap : homes_ram;
    while (lo < hi) {
        const int mid = lo + (hi - lo + 1) / 2;
        if (bytes_for(mid) <= room_bytes) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

/// The recency stamp of the `put`-th expert (from 0) a seed or a restore places in a layer, in routing order, out of a
/// block of stamps ending at `top`: the first is the newest, so a lend that keeps the newest keeps the hottest, and a
/// take-back that brings the newest first brings the hottest first, before any decode has stamped them.
inline uint64_t seed_stamp(uint64_t top, int64_t put) { return top > (uint64_t) put ? top - (uint64_t) put : 1; }

/// Whether a copy of one expert is kept (by a lend) or brought back (by a take-back) before a copy of another. In a lead
/// tier an expert only RAM homes comes first: without its copy the CPU serves it, while the second card serves a copy the
/// lend lost. Among the same kind the more recently used comes first. A tier with no lead copies has no such expert, and
/// this is only the recency.
inline bool copy_first(bool a_ram_homed, uint64_t a_stamp, bool b_ram_homed, uint64_t b_stamp) {
    return a_ram_homed != b_ram_homed ? a_ram_homed : a_stamp > b_stamp;
}

/// Slots per layer a lent arena opens again with: all `lent` when they fit above the reserve, else what fits above the
/// tier's own room and the reserve.
inline int64_t reclaim_slots(uint64_t free_bytes, uint64_t room, uint64_t floor, uint64_t one_each, int64_t lent) {
    const int64_t whole = slots_beside(free_bytes, floor, one_each, lent);
    return whole == lent ? lent : slots_beside(free_bytes, room + floor, one_each, lent);
}

/// Generic form of reclaim_slots for a non-linear per-slot byte curve `fit(free_bytes, room, floor, cap)`:
/// takes all `lent` slots back when they fit above `floor` alone, else what fits above `room + floor`.
template <class FitFn>
inline int64_t reclaim_slots_with(uint64_t free_bytes, uint64_t room, uint64_t floor, int64_t lent, FitFn&& fit) {
    if (lent <= 0) return 0;
    if (fit(free_bytes, 0, floor, lent) == lent) return lent;
    return fit(free_bytes, room, floor, lent);
}

/// The pinned expert of a layer to give up: the least recently used one not in `busy[0..n_busy)`; ties to the lowest id.
/// `idx[e] >= 0` marks pinned experts, `stamp[e]` the last use. Returns -1 when none qualifies.
inline int pick_victim(const int32_t* idx, const uint64_t* stamp, int n_expert, const int* busy, int n_busy) {
    int best = -1;
    for (int e = 0; e < n_expert; ++e) {
        if (idx[e] < 0) continue;
        bool skip = false;
        for (int i = 0; i < n_busy; ++i) skip = skip || busy[i] == e;
        if (skip) continue;
        if (best < 0 || stamp[e] < stamp[best]) best = e;
    }
    return best;
}

}  // namespace basalt::core::policy
