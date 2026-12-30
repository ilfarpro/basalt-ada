// src/models/deepseek41/prefill_plan_test.cpp - the prompt chunk choice and the cache give-back rule (host only).
#include "models/deepseek41/prefill_plan.hpp"

#include <cstdio>

using namespace basalt::models::deepseek41::prefillp;

static int g_fail = 0;
#define CHECK(c)                                                          \
    do {                                                                  \
        if (!(c)) {                                                       \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                     \
        }                                                                 \
    } while (0)

static void early_experts() {
    using Plan = EarlyExperts;
    constexpr int n = Plan::kSlots;
    CHECK(Plan::limit(-32, false) == 0 && Plan::limit(0, false) == 0 && Plan::limit(31, false) == 0);
    CHECK(Plan::limit(32, false) == 1 && Plan::limit(32 * n - 1, false) == n - 1);
    CHECK(Plan::limit(32 * n, false) == n && Plan::limit(kHomeChunk, false) == n);
    CHECK(Plan::limit(32, true) == 0 && Plan::limit(kHomeChunk, true) == 0);
    // A repeated prediction can claim only one destination, even with a partially filled buffer.
    uint8_t src[2 * n] = {}, dst[n] = {};
    Plan partial;
    for (int i = 0; i < n; ++i) partial.slots[i].dst = dst + i;
    partial.slots[0] = {7, src + 7, dst};
    partial.slots[1] = {7, src + 7, dst + 1};
    partial.slots[2] = {4, src + 4, dst + 2};
    partial.match({1, 7, 9}, 3);
    CHECK(partial.slots[1].ready(0, 7, src + 7));
    CHECK(partial.slots[1].dst == dst);
    for (int i = 0; i < n; ++i) {
        if (i != 1) CHECK(!partial.slots[i].src);
        for (int j = 0; j < i; ++j) CHECK(partial.slots[i].dst != partial.slots[j].dst);
    }
    // The row budget can end the first launch before the expert limit. The next launch uses the other buffer.
    for (int first : {1, 4, kStageExperts - 1, kStageExperts}) {
        Plan plan;
        std::vector<int> used;
        for (int i = 0; i < n; ++i) {
            used.push_back(i);
            plan.slots[i] = {n - i - 1, src + n - i - 1, dst + i};
        }
        plan.match(used, first);
        for (int i = 0; i < n; ++i) {
            const auto& slot = plan.slots[i];
            const int e = i < first ? i : i - kStageExperts + first;
            if (i < first || i >= kStageExperts) {
                CHECK(slot.ready(i / kStageExperts, e, src + e));
                CHECK(slot.dst == dst + n - 1 - e);
            } else {
                CHECK(!slot.src && slot.dst);
            }
            for (int j = 0; j < i; ++j) CHECK(slot.dst != plan.slots[j].dst);
        }
    }
    // Even IDs are predicted in reverse order. Odd IDs need their own free slots.
    for (int count : {0, 1, kStageExperts - 1, kStageExperts, kStageExperts + 1, n - 1, n, n + 1}) {
        std::vector<int> used;
        for (int e = 0; e < count; ++e) used.push_back(e);
        Plan plan;
        for (int i = 0; i < n; ++i) {
            const int e = 2 * (n - i - 1);
            plan.slots[i] = {e, src + e, dst + i};
        }
        plan.match(used, std::min(count, kStageExperts));
        bool taken[n] = {};
        for (int i = 0; i < n; ++i) {
            const auto& slot = plan.slots[i];
            CHECK(slot.dst != nullptr);
            if (!slot.dst) continue;
            const auto at = slot.dst - dst;
            CHECK(at >= 0 && at < n && !taken[at]);
            if (at >= 0 && at < n) taken[at] = true;
            const int group = i / kStageExperts;
            const bool hit = i < count && i % 2 == 0;
            CHECK(slot.ready(group, i, src + i) == hit);
            if (hit) CHECK(at == n - 1 - i / 2);
            CHECK(!slot.ready(group, i, src + i + 1));  // changed RAM backing
            CHECK(!slot.ready(group, i + 1, src + i));  // short first launch
            CHECK(!slot.ready(group + 2, i, src + i));  // reused stage
        }
    }
}

int main() {
    early_experts();
    constexpr uint64_t GiB = 1ull << 30;
    // Unaligned mixed-size experts must neither read outside the pack section nor
    // overwrite a neighbouring slot, even with both ends on different pages.
    {
        constexpr uint64_t page = 4096, section = 123, length = 32 * page, largest = 3 * page + 1;
        for (const uint64_t bytes : {page - 1, page, page + 1, largest}) {
            for (uint64_t left = 0; left < 2 * page; ++left) {
                for (uint64_t off : {section + left, section + length - bytes - left}) {
                    const auto s = file_span(section, length, off, bytes, page);
                    CHECK(s.offset >= section && s.offset + s.bytes <= section + length);
                    CHECK(s.offset + s.skip == off && s.skip + bytes <= s.bytes);
                    CHECK(s.bytes <= file_stride(largest, page));
                    if (left >= page) CHECK(s.offset % page == 0 && s.bytes % page == 0);
                }
            }
        }
        for (const uint64_t slot : {page, page + 1, largest, 3792 * page}) {
            const int pieces = file_pieces(slot, page);
            const uint64_t need = file_stride(slot, page) * kFileBanks * kFileBatch;
            CHECK(pieces <= kRingPieces && (uint64_t) pieces * slot >= need);
            CHECK((uint64_t) (pieces - 1) * slot < need);
        }
        CHECK(file_pieces(0, page) == kRingPieces);
        CHECK(file_pieces(UINT64_MAX, page) == kRingPieces);
    }
    // a read's rows left short: nothing from one window before its stop on reads one, at the last layer either
    {
        constexpr int kLayers = 40, kSkip = 20, kWin = 128;
        constexpr int64_t kStop = 100000;
        const int64_t cut = far_below(kStop, kLayers, kSkip, kWin);
        const int64_t whole = whole_from(kStop, kWin);
        CHECK(cut == kStop - 2668);
        // the last layer's input is wrong below this; a token at `whole` reads its window from whole - (kWin - 1)
        CHECK(whole - (kWin - 1) >= cut + (kLayers - 1 - kSkip) * (kWin - 1));
        CHECK(whole_from(50, kWin) == 0);
        // saves and resumes: at the stop and past it, not inside the part
        CHECK(may_save(kStop, whole) && may_save(kStop + 7, whole) && may_save(whole, whole));
        CHECK(!may_save(whole - 1, whole) && !may_save(cut, whole) && !may_save(cut - 1, whole));
        CHECK(may_resume(kStop, kStop, whole) && may_resume(whole, kStop, whole));
        CHECK(!may_resume(whole - 1, kStop, whole) && !may_resume(cut, kStop, whole) && !may_resume(1, kStop, whole));
        // forward through the part, and a new sequence, need nothing behind them
        CHECK(may_resume(cut, cut, whole) && may_resume(0, kStop, whole));
    }
    Dims d;
    d.n_embd = 5120; d.n_used = 6; d.n_expert = 256; d.n_ff_exp = 2304; d.engram_cols = 8 * 256;
    d.expert_blob_bytes = 6ull << 20;

    CHECK(per_token_bytes(d) > 0 && fixed_bytes(d, 1024) > 0);
    CHECK(workspace_bytes(d, 8192) - workspace_bytes(d, 4096) == per_token_bytes(d) * 4096);
    // a short chunk's launches hold its rows only; the long ones are capped
    CHECK(stage_rows(6, 256) == kShortChunk * 6 && stage_rows(6, 1024) == kShortChunk * 6);
    CHECK(stage_rows(6, 2048) == 2048 * 6 && stage_rows(6, 16384) == kStageRows);
    CHECK(fixed_bytes(d, 1024) < fixed_bytes(d, 4096));

    constexpr int kLong = 1 << 20;   // tokens of a prompt longer than any chunk
    // plenty of memory: the full chunk
    Fit f = plan_chunk(d, 24 * GiB, kMargin, kLong);
    CHECK(f.chunk == kMaxChunk && f.error.empty());
    // less memory: a smaller power-of-two fraction whose workspaces, staged groups and margin fit
    const uint64_t w4096 = chunk_bytes(d, 4096, kLong) + kMargin;
    f = plan_chunk(d, w4096, kMargin, kLong);
    CHECK(f.chunk == 4096);
    f = plan_chunk(d, w4096 - 1, kMargin, kLong);
    CHECK(f.chunk == 2048);
    // never below the least chunk, with a message naming the memory
    f = plan_chunk(d, 1 * GiB, kMargin, kLong);
    CHECK(f.chunk == 0 && f.error.find("not enough free device memory") != std::string::npos);
    f = plan_chunk(d, 0, 0, kLong);
    CHECK(f.chunk == 0 && !f.error.empty());
    // an explicit range
    f = plan_chunk(d, 24 * GiB, kMargin, kLong, 1024, 512);
    CHECK(f.chunk == 1024);
    // a prompt a smaller chunk holds takes that one
    CHECK(plan_chunk(d, 24 * GiB, kMargin, 33).chunk == kMinChunk);
    CHECK(plan_chunk(d, 24 * GiB, kMargin, 554).chunk == 1024);
    CHECK(plan_chunk(d, 24 * GiB, kMargin, kMaxChunk / 2).chunk == kMaxChunk / 2);
    CHECK(plan_chunk(d, 24 * GiB, kMargin, kMaxChunk / 2 + 1).chunk == kMaxChunk);
    // the staged groups count from the pairs a chunk of this prompt holds
    CHECK(chunk_bytes(d, 1024, 554) == workspace_bytes(d, 1024));
    CHECK(chunk_bytes(d, 1024, 5000) == workspace_bytes(d, 1024));
    CHECK(chunk_bytes(d, 16384, 20000) == workspace_bytes(d, 16384) + ahead_bytes(d));
    // a chunk that fits only without its staged groups does not fit
    const int64_t pairs_chunk = (kAheadPairs + d.n_used - 1) / d.n_used;
    CHECK(chunk_bytes(d, (int) pairs_chunk, kLong) == workspace_bytes(d, (int) pairs_chunk) + ahead_bytes(d));
    CHECK(plan_chunk(d, workspace_bytes(d, 16384) + kMargin, kMargin, kLong).chunk < 16384);
    // the batched attention is a prompt workspace: it counts in every chunk, so the room a tier leaves beside a short
    // read (the short chunk's workspaces and kShortMargin) holds it, and a chunk is never planned without it
    {
        Dims a = d;
        a.attn_fixed_bytes = 600ull << 20;
        a.attn_token_bytes = 10272;
        CHECK(workspace_bytes(a, kShortChunk) ==
              workspace_bytes(d, kShortChunk) + a.attn_fixed_bytes + a.attn_token_bytes * kShortChunk);
        CHECK(workspace_bytes(a, 8192) - workspace_bytes(a, 4096) == per_token_bytes(a) * 4096);
        CHECK(plan_chunk(a, workspace_bytes(a, kShortChunk) + kShortMargin, kShortMargin, kShortChunk).chunk == kShortChunk);
        CHECK(plan_chunk(a, workspace_bytes(d, kShortChunk) + kShortMargin, kShortMargin, kShortChunk).chunk < kShortChunk);
    }

    // give-back: a short context keeps what it has; a long one drops to the kept positions
    const std::vector<int> ratios = {2, 2, 2, 1};
    CHECK(keep_positions(1000, ratios, basalt::models::deepseek41::CacheFormat::Fp8) == 1000);
    CHECK(keep_positions(kKeepPositions, ratios, basalt::models::deepseek41::CacheFormat::Fp8) == kKeepPositions);
    CHECK(keep_positions(kKeepPositions + 4096, ratios, basalt::models::deepseek41::CacheFormat::Fp8) == kKeepPositions + 4096);   // too little to free
    CHECK(keep_positions(700000, ratios, basalt::models::deepseek41::CacheFormat::Fp8) == kKeepPositions);
    CHECK(keep_positions(1048576, ratios, basalt::models::deepseek41::CacheFormat::Fp8) == kKeepPositions);

    // Engram layer ordering: picture rows skip Engram completely (nothing staged or timed); text rows sort & filter by n_run
    {
        const std::vector<int> layers = {15, 1, -1, 25};
        CHECK(engram_layer_order(layers, 40, /*picture_rows=*/true).empty());
        CHECK(engram_layer_order(layers, 40, /*picture_rows=*/false) == (std::vector<size_t>{1, 0, 3}));
        CHECK(engram_layer_order(layers, 21, /*picture_rows=*/false) == (std::vector<size_t>{1, 0}));
        CHECK(engram_layer_order(layers, 10, /*picture_rows=*/false) == (std::vector<size_t>{1}));
        CHECK(engram_layer_order(layers, 1, /*picture_rows=*/false).empty());
        CHECK(engram_layer_order({}, 40, /*picture_rows=*/false).empty());
    }

    // Reopened chunk planning: cap at remaining tokens so short trailing chunks stay beside the warm VRAM tier
    {
        CHECK(plan_chunk_tokens(0, 10000, 4096, true) == 10000);
        CHECK(plan_chunk_tokens(10000, 5904, 4096, true) == 5904);
        CHECK(plan_chunk_tokens(10000, 1808, 1808, false) == 1808);
        CHECK(plan_chunk_tokens(4500, 404, 404, false) == 404);
        CHECK(plan_chunk_tokens(4500, 34, 34, false) == 34);
        CHECK(plan_chunk_tokens(10000, 0, 4096, true) == 10000);
        CHECK(plan_chunk_tokens(10000, 0, 404, false) == 404);
        CHECK(plan_chunk_tokens(596, 4904, 4096, true) == 4904);
        CHECK(plan_chunk_tokens(596, 4096, 4096, false) == 4096);
        CHECK(plan_chunk_tokens(4500, 100, 404, false) == 404);
        CHECK(plan_chunk_tokens(0, 0, 404, false) == 404);
        CHECK(plan_chunk_tokens(0, 0, 4096, true) == 4096);
        CHECK(plan_chunk_tokens(1000, 0, 4096, true) == 4096);
    }

    // STQ peer prefill load balancing: symmetric peer-heavy pulls largest-ne experts to main;
    // main-heavy hands smallest-ne RAM experts to peer; zero/invalid rates safely no-op.
    {
        const double link = 63.0e9, rows = 2.1e6;
        const uint64_t blob = 9500000ull;
        // 1) Peer holds 200 large experts, main has 0 VRAM / 80 RAM experts -> pulls largest-ne from peer
        std::vector<StqPeerItem> peer_heavy(200, {300, blob});
        for (size_t i = 0; i < 40; ++i) peer_heavy[i].rows = 800;
        std::vector<StqPeerItem> ram_light(80, {150, blob});
        const StqPeerSplit s1 =
            plan_stq_peer_split(link, link, rows, rows, 16384, 5120, 24, true, 0.0, 0.0, peer_heavy, ram_light);
        CHECK(s1.pull_from_peer > 0);
        CHECK(s1.give_from_ram == 0);
        // 2) Main holds 240 RAM experts, peer holds only 40 -> hands smallest-ne RAM experts to peer
        std::vector<StqPeerItem> peer_small(40, {180, blob});
        std::vector<StqPeerItem> ram_heavy(240, {220, blob});
        const StqPeerSplit s2 =
            plan_stq_peer_split(link, link, rows, rows, 16384, 5120, 24, true, 0.0, 0.0, peer_small, ram_heavy);
        CHECK(s2.pull_from_peer == 0);
        CHECK(s2.give_from_ram > 0 && s2.give_from_ram < ram_heavy.size());
        // 3) Asymmetric weak peer (1/4 compute) receives fewer RAM experts than symmetric peer
        const StqPeerSplit s3 = plan_stq_peer_split(link, link * 0.5, rows, rows * 0.25, 16384, 5120, 24, true, 0.0,
                                                    0.0, peer_small, ram_heavy);
        CHECK(s3.give_from_ram < s2.give_from_ram);
        // 4) Non-positive rates safely return 0 moves
        const StqPeerSplit s4 =
            plan_stq_peer_split(0.0, link, rows, rows, 16384, 5120, 24, true, 0.0, 0.0, peer_small, ram_heavy);
        CHECK(s4.pull_from_peer == 0 && s4.give_from_ram == 0);
        // 5) Asymmetric 4080S (26.3 GB/s) + 5060 Ti (14.1 GB/s) at T=4096 hands peer a balanced RAM share
        std::vector<StqPeerItem> peer_100(100, {100, blob});
        std::vector<StqPeerItem> ram_220(220, {100, blob});
        const StqPeerSplit s5 = plan_stq_peer_split(26.3e9, 14.1e9, 2.1e6, 1.5e6, 4096, 5120, 24, false, 0.0, 0.0,
                                                    peer_100, ram_220);
        CHECK(s5.pull_from_peer == 0);
        CHECK(s5.give_from_ram >= 65 && s5.give_from_ram <= 110);
        // 6) Peer-side reduction: with VRAM-resident main + peer-heavy experts, pulls fewer than unreduced (P2P capped at [T])
        const StqPeerSplit s6_unred = plan_stq_peer_split(link, link, rows, rows, 16384, 5120, 24, true, 180.0 * 550.0,
                                                          0.0, peer_heavy, {}, /*peer_reduce=*/false);
        const StqPeerSplit s6_red = plan_stq_peer_split(link, link, rows, rows, 16384, 5120, 24, true, 180.0 * 550.0,
                                                        0.0, peer_heavy, {}, /*peer_reduce=*/true);
        CHECK(s6_red.pull_from_peer < s6_unred.pull_from_peer);
        // 7) Split-mode offload (empty peer_items, main-VRAM items with from_ram=false): offloads ~35-50% to idle partner
        std::vector<StqPeerItem> split_vram(384, {340, blob, /*from_ram=*/false});
        const StqPeerSplit s7 = plan_stq_peer_split(link, link, rows, rows, 16384, 5120, 24, true, 0.0, 0.0, {},
                                                    split_vram, /*peer_reduce=*/true);
        CHECK(s7.pull_from_peer == 0);
        CHECK(s7.give_from_ram > 100 && s7.give_from_ram < 250);
        // 8) Split-mode with weaker partner offloads fewer experts than symmetric partner
        const StqPeerSplit s8 = plan_stq_peer_split(link, link * 0.5, rows, rows * 0.25, 16384, 5120, 24, true, 0.0,
                                                    0.0, {}, split_vram, /*peer_reduce=*/true);
        CHECK(s8.give_from_ram < s7.give_from_ram);
    }

    // STQ peer prefill reserve: covers at least the smallest chunk candidate's footprint + runtime slack + tier slack
    // across both uniform and mixed-rate v8 packs (issue #2622).
    {
        StqPeerDims sp;
        sp.n_embd = 5120;
        sp.n_ff = 1536;
        sp.max_tokens = kMaxChunk;
        sp.max_rows = (int64_t) kMaxChunk * 8;
        sp.max_blob_bytes = 10ull << 20;
        sp.fused_scratch_bytes = 2ull << 20;
        sp.fused_plan_bytes = 64;

        const uint64_t fp_min = stq_peer_footprint(sp, kStqPeerMinChunkRows);
        const uint64_t fp_max = stq_peer_footprint(sp, 2048);
        const uint64_t res = stq_peer_reserve_bytes(sp);
        CHECK(fp_min > (448ull << 20));   // the old flat 448 MiB constant was already smaller than footprint(512)
        CHECK(fp_max > fp_min);
        CHECK(res == fp_min + kStqPeerSlackBytes + kStqPeerTierSlackBytes);
        // After open_slots/allocator overhead up to kStqPeerTierSlackBytes, open()'s check still passes.
        CHECK(res - kStqPeerTierSlackBytes >= fp_min + kStqPeerSlackBytes);

        // Larger mixed-rate v8 blob grows the reserve by 2 * delta (double-buffered d_blob_[2]).
        StqPeerDims v8 = sp;
        v8.max_blob_bytes = 35ull << 20;
        CHECK(stq_peer_reserve_bytes(v8) - res == 2 * (v8.max_blob_bytes - sp.max_blob_bytes));

        // Optional peer-side reduction buffers grow footprint(with_acc=true) without changing the required reserve.
        const uint64_t fp_acc = stq_peer_footprint(sp, kStqPeerMinChunkRows, /*with_acc=*/true);
        const uint64_t acc_delta = (uint64_t) sp.max_tokens * (uint64_t) sp.n_embd * 4 + 2 * (uint64_t) sp.max_rows * 4;
        CHECK(fp_acc == fp_min + acc_delta);
        CHECK(stq_peer_reserve_bytes(sp) == res);

        // FP16-only activation mode halves d_x_ and omits the FP32-only fused scratch/plan buffers.
        const uint64_t fp_f16 = stq_peer_footprint(sp, kStqPeerMinChunkRows, /*with_acc=*/false, /*fp16_x=*/true);
        const uint64_t f16_save =
            (uint64_t) sp.max_tokens * (uint64_t) sp.n_embd * 2 + sp.fused_scratch_bytes + sp.fused_plan_bytes;
        CHECK(fp_min - fp_f16 == f16_save);

        // Tight peer VRAM geometry: 5120 x 2304, 16384-token chunk, 11 MiB max blob, with available peer VRAM slightly
        // below the FP32 512-row footprint + slack. Without fp16_x fallback open() declines; with allow_fp16_x=true it
        // opens at full 2048 chunk_rows without costing any peer decode slots.
        StqPeerDims ds = sp;
        ds.n_ff = 2304;
        ds.max_blob_bytes = 11ull << 20;
        const uint64_t avail_tight = 562ull << 20;
        const uint64_t ds_fp32_min = stq_peer_footprint(ds, kStqPeerMinChunkRows, false, false);
        CHECK(ds_fp32_min + kStqPeerSlackBytes > avail_tight);
        const StqPeerConfig no_fb = stq_peer_pick_config(ds, avail_tight, /*enable_reduce=*/false, /*allow_fp16_x=*/false);
        CHECK(no_fb.chunk_rows == 0);
        const StqPeerConfig with_fb = stq_peer_pick_config(ds, avail_tight, /*enable_reduce=*/false, /*allow_fp16_x=*/true);
        CHECK(with_fb.chunk_rows == 2048);
        CHECK(!with_fb.with_acc);
        CHECK(with_fb.fp16_x);

        // When ample VRAM is free, FP32 d_x_ is still chosen (unchanged behavior).
        const StqPeerConfig ample = stq_peer_pick_config(ds, 1024ull << 20, /*enable_reduce=*/false, /*allow_fp16_x=*/true);
        CHECK(ample.chunk_rows == 2048);
        CHECK(!ample.fp16_x);

        // With enable_reduce=true, keeps peer-side reduction via fp16_x when FP32+acc would spill over avail.
        const uint64_t fp_acc_f16 = stq_peer_footprint(ds, 512, /*with_acc=*/true, /*fp16_x=*/true);
        const uint64_t fp_acc_f32 = stq_peer_footprint(ds, 512, /*with_acc=*/true, /*fp16_x=*/false);
        CHECK(fp_acc_f16 < fp_acc_f32);
        const StqPeerConfig red_fb =
            stq_peer_pick_config(ds, fp_acc_f16 + kStqPeerSlackBytes, /*enable_reduce=*/true, /*allow_fp16_x=*/true);
        CHECK(red_fb.chunk_rows == 512);
        CHECK(red_fb.with_acc);
        CHECK(red_fb.fp16_x);

        // Truly insufficient VRAM still declines cleanly.
        const StqPeerConfig oom = stq_peer_pick_config(ds, 128ull << 20, /*enable_reduce=*/true, /*allow_fp16_x=*/true);
        CHECK(oom.chunk_rows == 0);

        // Invalid dimensions yield 0.
        StqPeerDims bad = sp;
        bad.max_tokens = 0;
        CHECK(stq_peer_footprint(bad, kStqPeerMinChunkRows) == 0);
        CHECK(stq_peer_reserve_bytes(bad) == 0);
        CHECK(stq_peer_pick_config(bad, 1024ull << 20, true, true).chunk_rows == 0);
    }

    // STQ workspace sizing avoids MMQ R-row over-allocation and keeps a 4096-token chunk inside 3200 MiB (with kStqMargin)
    // at DeepSeek V4.1 STQ geometry so 2-slot 262k context stays at 4096 instead of falling back to 2048.
    {
        Dims stq_d;
        stq_d.n_embd = 5120;
        stq_d.n_used = 8;
        stq_d.n_expert = 384;
        stq_d.n_ff_exp = 2304;
        stq_d.engram_cols = 8 * 256;
        stq_d.expert_blob_bytes = 11ull << 20;
        stq_d.stq_dq_bytes = 167ull << 20;
        stq_d.attn_fixed_bytes = 524ull << 20;

        Dims mmq_d = stq_d;
        mmq_d.stq_dq_bytes = 0;
        CHECK(fixed_bytes(stq_d, 4096) < fixed_bytes(mmq_d, 4096));
        CHECK(chunk_bytes(stq_d, 4096, kLong) + kStqMargin <= (3200ull << 20));
        // Eliminating rows_ (640 MiB @ 4096, 1280 MiB @ 8192) unlocks cap=8192 inside 3600 MiB (with kStqMargin).
        CHECK(chunk_bytes(stq_d, 8192, kLong) + kStqMargin <= (3600ull << 20));
    }

    // Multi-peer STQ load balancing: activates all 3 idle/owner 5060 Ti peers on long chunks with non-P2P host-staged x
    // broadcast and peer-side FP32 reduction.
    {
        const uint64_t blob = 10500000ull;
        const std::vector<StqPeerCard> cards = {
            {14.1e9, 1.5e6, false, true, true},   // owner peer (non-P2P)
            {14.1e9, 1.5e6, false, true, true},   // helper peer 1 (non-P2P)
            {14.2e9, 1.5e6, false, true, true},   // helper peer 2 (non-P2P)
        };
        std::vector<StqPeerItem> owner_homes(110, {160, blob});
        std::vector<StqPeerItem> ram_items(270, {160, blob});
        const StqMultiPeerSplit ms = plan_stq_multi_peer_split(26.3e9, 2.1e6, 8192, 5120, 24, 0.0, 0.0, cards, 0,
                                                               owner_homes, ram_items);
        CHECK(ms.pull_from_owner == 0);   // never pull across non-P2P owner
        int cnt[3] = {0, 0, 0}, on_main = 0;
        for (int o : ms.ram_owner) {
            if (o < 0) ++on_main;
            else ++cnt[o];
        }
        // All 3 peers receive RAM work (at high rows_rate they balance on H2D bytes; owner >= 0, helpers > 50).
        CHECK(on_main > 40);
        CHECK(cnt[0] > 40 && cnt[1] > 50 && cnt[2] > 50);

        // Helper peers with f16_ok skip fused (<= 24 row) RAM experts.
        std::vector<StqPeerItem> mixed_ram = {{4, blob}, {16, blob}, {120, blob}, {160, blob}, {200, blob}};
        const StqMultiPeerSplit ms_f16 = plan_stq_multi_peer_split(26.3e9, 2.1e6, 4096, 5120, 24, 0.0, 0.0, cards, -1,
                                                                   {}, mixed_ram);
        CHECK(ms_f16.ram_owner[0] == -1 && ms_f16.ram_owner[1] == -1);

        // P2P owner-heavy pulls largest-row home experts back to main.
        std::vector<StqPeerCard> p2p_cards = {{26.0e9, 1.5e6, true, true, true}};
        std::vector<StqPeerItem> heavy_homes(200, {300, blob});
        for (size_t i = 0; i < 40; ++i) heavy_homes[i].rows = 800;
        const StqMultiPeerSplit ms_p2p = plan_stq_multi_peer_split(26.0e9, 2.1e6, 8192, 5120, 24, 0.0, 0.0, p2p_cards,
                                                                   0, heavy_homes, {});
        CHECK(ms_p2p.pull_from_owner > 0);

        // Non-P2P heavy owner (real 4080S + 3x 5060 Ti MMQ-scaled rates): fixed owner home-only time > main time
        // must NEVER block distributing RAM experts onto idle helper peers 1 and 2.
        const std::vector<StqPeerCard> real_cards = {
            {14.1e9, 0.334e6, false, false, true},
            {14.1e9, 0.334e6, false, false, true},
            {14.2e9, 0.334e6, false, false, true},
        };
        std::vector<StqPeerItem> heavy_nonp2p(87, {250, blob});
        std::vector<StqPeerItem> ram_267(267, {150, blob});
        const StqMultiPeerSplit ms_real = plan_stq_multi_peer_split(26.3e9, 0.794e6, 8192, 5120, 24, 0.0, 0.0,
                                                                    real_cards, 0, heavy_nonp2p, ram_267);
        CHECK(ms_real.pull_from_owner == 0);
        int rcnt[3] = {0, 0, 0};
        for (int o : ms_real.ram_owner)
            if (o >= 0) ++rcnt[o];
        CHECK(rcnt[1] > 50 && rcnt[2] > 50);

        // Non-P2P reduction crossover: raw streaming beats serialized reduction below T * (1 + link0 / link_p).
        const std::vector<StqPeerCard> red_card = {{14.1e9, 0.334e6, false, true, true}};
        const std::vector<StqPeerCard> raw_card = {{14.1e9, 0.334e6, false, true, false}};
        std::vector<StqPeerItem> owner_below(10, {1000, blob});   // 10000 <= 4096 * (1 + 26.3/14.1) = 11736
        std::vector<StqPeerItem> ram_below(10, {100, blob});
        const StqMultiPeerSplit ms_red_below = plan_stq_multi_peer_split(26.3e9, 0.794e6, 4096, 5120, 24, 0.0, 0.0,
                                                                         red_card, 0, owner_below, ram_below);
        const StqMultiPeerSplit ms_raw_below = plan_stq_multi_peer_split(26.3e9, 0.794e6, 4096, 5120, 24, 0.0, 0.0,
                                                                         raw_card, 0, owner_below, ram_below);
        CHECK(ms_red_below.ram_owner == ms_raw_below.ram_owner);

        // Above crossover (15000 > 11736), reduction activates and changes peer return cost vs raw streaming.
        const std::vector<StqPeerCard> red_fast = {{14.1e9, 0.794e6, false, true, true}};
        const std::vector<StqPeerCard> raw_fast = {{14.1e9, 0.794e6, false, true, false}};
        std::vector<StqPeerItem> owner_above(15, {1000, blob});
        std::vector<StqPeerItem> ram_above(150, {150, blob});
        const StqMultiPeerSplit ms_red_above = plan_stq_multi_peer_split(26.3e9, 0.794e6, 4096, 5120, 24, 0.0, 0.0,
                                                                         red_fast, 0, owner_above, ram_above);
        const StqMultiPeerSplit ms_raw_above = plan_stq_multi_peer_split(26.3e9, 0.794e6, 4096, 5120, 24, 0.0, 0.0,
                                                                         raw_fast, 0, owner_above, ram_above);
        int red_cnt = 0, raw_cnt = 0;
        for (int o : ms_red_above.ram_owner)
            if (o == 0) ++red_cnt;
        for (int o : ms_raw_above.ram_owner)
            if (o == 0) ++raw_cnt;
        CHECK(red_cnt > 0 && raw_cnt > 0);
        CHECK(red_cnt != raw_cnt);
    }

    if (g_fail) return 1;
    std::printf("prefill_plan_test: ok\n");
    return 0;
}
