// src/models/qwen4exp/serve/qfn_solo.cpp - a start without slots (a KV format whose attention cannot run batch windows): the
// one conversation's windows run on the verifier's solo path, its kept rows commit at once, and the draft layer drafts from
// the window's rows, all behind the same session hooks as a slot.  The solo-path functions take the window's SoloWin and
// its verifier: instance 0 over `ver` everywhere today, a second window on `ver2` in a later stage.
#include "basalt/kernels/logprobs.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "qfn_session.hpp"

namespace basalt::models::qwen4exp::serve {

using basalt::model::Result;
using basalt::model::Status;

bool QfnEngine::solo_enter(SoloWin& sw, basalt::core::Verifier& v, int b, int64_t pos, bool lanes) {
    (void) pos;
    // `lanes`: the round runs one window per verifier (two windows in flight), so another slot running cannot refuse it
    if (solo_off_ || bslot_ss.empty() || !stages.empty() || ((slots_running_ > 1 || read_others_) && !turns && !lanes)) return false;
    std::string e;
    // the bound pair re-asserts its slot's drafter store and PLE window (as a bind would): a prompt read between its
    // windows leaves the drafter on the read's store, and the next window's drafts belong to the bound slot.  Lane
    // rounds need it (slot 1's windows re-admit while slot 0 keeps drafting); otherwise the paths keep their shape.
    if (sw.bound != nullptr && sw.b == b) {
        if (lane2_ok()) {
            // the parallel lane's second window drafts nothing, and both enters run beside each other: the drafter
            // stays where the serving thread's enter put it (this window's re-assert would race it)
            const bool lane1_par = &v == &ver2 && lane2_par_;
            if (mtp_on && !lane1_par) mtp.set_ple_session(sw.bound);
            if (mtp_on && batch_spec && !lane1_par && !mtp.use_store(b, e)) return false;
        }
        return true;
    }
    if (!commit_settle(e) || !v.wait_commit(e)) return false;
    // the slot's own state under the solo windows: a view carrying it, slot 0's too (bound to the solo session itself, a slot-0
    // window differs from the same window in a batch)
    if (sw.bound != nullptr) solo_leave(sw, v, e);
    make_view(rviews[(size_t) b], b);
    basalt::core::SessionState* view = &rviews[(size_t) b];
    // each slot that runs alone keeps its own set of solo graphs, up to kSoloSets of them (a slot past that takes the least
    // recently used slot's set, pointed at it); a set takes device memory: with the elastic KV it comes out of the expert
    // cache, as a batch window's does
    if (!v.has_solo_set(view)) {
        constexpr int kSoloSets = 4;
        constexpr uint64_t kSoloGraphBytes = 48ull << 20;
        const int sets = v.solo_set_count();
        bool fresh = sets < kSoloSets;
        if (fresh) {
            size_t fb = 0, tb = 0;
            basalt::core::gpu_mem_info(&fb, &tb);
            fresh = (kv_floor > 0 || (int64_t) fb >= ((int64_t) o.vram_reserve_mib << 20) + (int64_t) kSoloGraphBytes + (208ll << 20)) &&
                    graph_room(kSoloGraphBytes, e);
        }
        if ((!fresh && sets == 0) || !v.warm_session(view, e, fresh)) {
            if (!e.empty()) basalt::log::warn("basalt serve", "slot %d's solo windows: %s", b, e.c_str());
            return false;
        }
    }
    if (!v.bind_session(view, e) || (mtp_on && batch_spec && !mtp.use_store(b, e))) return false;
    if (mtp_on) mtp.set_ple_session(view);
    sw.bound = view;
    sw.b = b;
    return true;
}

// The first slot's solo windows' graphs captured at the start, the first conversation's room for them made
// then, so no prompt's first window waits on them: the same graphs the first window would capture.  Two windows in
// flight: the second verifier's set for slot 1 captured beside it, for the same reason.
void QfnEngine::warm_solo_graphs() {
    if (!solo_enter(solo_win[0], ver, 0, 0)) return;
    std::string e;
    solo_leave(solo_win[0], ver, e);
    if (lane2_ok() && solo_enter(solo_win[1], ver2, 1, 0, true)) solo_leave(solo_win[1], ver2, e);
}

// the batch windows run again: the verifier on the stage's own session, the PLE window the solo commits advanced back in the slot
void QfnEngine::solo_leave(SoloWin& sw, basalt::core::Verifier& v, std::string& e) {
    if (sw.bound == nullptr) {   // without slot sessions the windows ran on the main session: their commit lands now
        if (solo()) (void) v.wait_commit(e);
        return;
    }
    (void) v.wait_commit(e);
    if (sw.bound != &ss) {
        basalt::core::SessionState& t = slot_state(sw.b);
        t.ple_prev[0] = sw.bound->ple_prev[0];
        t.ple_prev[1] = sw.bound->ple_prev[1];
        t.ple_token = sw.bound->ple_token;
    }
    (void) v.bind_session(&ss, e);
    if (mtp_on) mtp.set_ple_session(&ss);
    sw.bound = nullptr;
    sw.b = -1;
}

Result QfnEngine::solo_window(SoloWin& sw, basalt::core::Verifier& v, int b, const basalt::model::DecodeRequest& r) {
    constexpr int MR = basalt::kernels::kVerifySegMaxT;
    std::string e;
    // the parallel lane's second window runs on the round's second thread: the engine's batch-commit flag is the
    // first verifier's path's (reading it here beside the serving thread would race it), and the drafter's rope
    // offset is one word both windows' enters would write - the second window drafts nothing, so it touches neither
    const bool lane1_par = &v == &ver2 && lane2_par_;
    if (r.n_tokens < 1 || r.n_tokens > MR) return {Status::Error, "a window of " + std::to_string(r.n_tokens) + " rows"};
    if (r.pos == 0 && ((!lane1_par && !commit_settle(e)) || !v.wait_commit(e) || !zero_slot(b, e))) return {Status::Error, e};
    if (r.pos == 0 && sw.bound != nullptr && sw.bound != &ss) make_view(*sw.bound, b);   // (zeroed: the view's PLE window too)
    if (bslot_ss.empty()) {   // a start without slots has no round to run these
        if (mtp_on && !mtp.use_main(e)) return {Status::Error, e};
        if (!round_begin(1, e)) return {Status::Error, e};
    } else if (sw.bound != &ss && sw.bound != &rviews[(size_t) b]) {
        return {Status::Error, "qwen4exp: a solo window of a slot that is not bound"};
    }
    basalt::kernels::SamplerParams sp;
    sp.greedy = true;
    if (r.sampling != nullptr) sp = *r.sampling;
    v.set_sampling(sp);
    // a list longer than the top_k kernels keep is sampled through sorted rows: their buffers before the window
    if (!sp.greedy && basalt::kernels::sampler_list_len(sp.top_k, (int) n_vocab) > basalt::kernels::kSamplerNarrowMax &&
        (!v.reserve_wide_sampler(e) || (pipe_on && !ver_b.reserve_wide_sampler(e))))
        return {Status::Error, e};
    // the penalty histories: one row of hist_n per window row, -1 in front
    const int hn = r.history != nullptr ? r.history_len : 0;
    if (hn > 0) {
        const int rows = r.n_tokens;
        for (int j = 0; j < rows; ++j) {
            int32_t* row = sw.hist_stage.data() + (size_t) j * (size_t) hn;
            std::copy(r.history + (size_t) j * hn, r.history + (size_t) (j + 1) * hn, row);
        }
        const basalt::core::OnDevice on_h(hist_dev);
        if (basalt::core::device_copy(sw.d_hist, sw.hist_stage.data(), (size_t) rows * (size_t) hn * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess)
            return {Status::Error, "the penalty histories could not be staged"};
    }
    v.set_history(hn > 0 ? sw.d_hist : nullptr, hn);
    if (turns && bias_any_ && sw.bias_bound != b) {   // the slots share the verifier: its bias is the window's slot's
        static const std::vector<float> none;
        const std::vector<float>& vb = (size_t) b < slot_bias_.size() ? slot_bias_[(size_t) b] : none;
        if (!v.set_logit_bias(vb, e)) return {Status::Error, e};
        sw.bias_bound = b;
    }
    {   // the slot's rows of the image position table, as its batch windows read them; a solo request drafts on the
        // main sequence, which takes the same rows
        const int32_t ro = vis_rope_offset(b);
        v.set_solo_rope_offset(ro);
        if (pipe_on) ver_b.set_solo_rope_offset(ro);
        if (mtp_on && !lane1_par) mtp.set_rope_offset(mtp.main_store(), ro);
    }
    // the window's pool adapter's counters and failure flag: drive2's for the second verifier (its plan sink and
    // buffers were wired at the start), drive's otherwise
    engine_local::Drive& dr = &v == &ver2 ? drive2 : drive;
    dr.d.layers = 0;
    dr.d.experts = 0;
    dr.d.failed = false;
    const bool ran = v.run(r.n_tokens, r.tokens, r.pos, sw.pool_fn, sw.pool_user, sw.out, e);
    const bool failed_run = !ran || dr.d.failed;
    if (&v == &ver2) engine_local::drive_release_first_batch(drive2);   // the stagger's last word: the lane's window is done
    if (failed_run) {
        if (dr.d.failed && dr.d.fail) e = dr.d.fail;
        return {Status::Error, e};
    }
    sw.T = r.n_tokens;
    sw.pos = r.pos;
    sw.own = r.drawn_drafts;
    if (r.row_tokens != nullptr) std::copy(sw.out, sw.out + r.n_tokens, r.row_tokens);
    if (r.next_token != nullptr) *r.next_token = sw.out[r.n_tokens - 1];
    if (r.logits != nullptr && !v.copy_logits(r.n_tokens - 1, r.logits)) return {Status::Error, "qwen4exp: the logits read failed"};
    return {};
}

// the rows the request keeps: the draft length rule learns from them, then they commit: the commit graph goes out once the
// drafts' kernels are launched (solo_draft), or before whatever needs it first, so the draft runs ahead of it
Result QfnEngine::solo_kept(SoloWin& sw, basalt::core::Verifier& v, int keep, bool drafts_lane) {
    std::string e;
    sw.kept = keep;
    if (sw.T > 1 && sw.own) solo_cum_.observe(sw.conf, sw.T - 1, keep - 1);
    if (solo_rule_on_) solo_rule_.observe(sw.own ? sw.T - 1 : 0, sw.own ? keep - 1 : 0);
    if (solo_rule_on_ && solo_rule_.use_top1 && sw.T == 1) {   // a window without drafts: the target's confidence
        float lp[basalt::kernels::kLogprobStride];
        if (v.row_logprobs(0, 1, sw.out, 1, lp, true)) solo_rule_.top1 = expf(lp[3]);
    }
    // the block drafter's context takes every window's kept rows, drafted after or not (one drafter lane: `ver`'s;
    // a window on the second verifier writes no taps for it, so it feeds the drafter nothing)
    if (drafts_lane && df_on && !dflash2.commit(0, sw.b >= 0 ? sw.b : 0, 0, keep, sw.pos, v.stream(), e)) return {Status::Error, e};
    if (!v.commit_defer(keep, e)) return {Status::Error, e};
    return {};
}

// the draft layer takes the window's rows and drafts on from the last row kept
Result QfnEngine::solo_draft(SoloWin& sw, basalt::core::Verifier& v, int32_t anchor, int64_t pos, int n) {
    (void) n;
    std::string e;
    sw.n = 0;
    if (df_on) return solo_draft_block(sw, v, anchor, pos);
    if (!mtp_on) return {Status::NotImplemented, "this model has no drafter"};
    const int a = sw.kept - 1;
    if (pos != sw.pos + sw.kept) return {Status::Error, "qwen4exp: drafts after a window the session did not keep"};
    sw.out[a] = anchor;
    mtp.set_cum_th(solo_cum_.th());
    mtp.set_host_th(solo_cum_.th());
    if (solo_rule_on_) {
        // a round runs from one draft's start to the next's: its chain and the window it drew, priced by that
        // window's rows (timed from window start to window start, a window's drafts would price the one before it)
        const auto now = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(now - solo_w0_).count();
        if (solo_dpos_ >= 0 && sw.pos == solo_dpos_ && sw.T > 0 && ms < 50.0)
            solo_rule_.observe_ms(solo_skipped_ ? 0 : sw.T, ms);
        solo_w0_ = now;
        solo_dpos_ = pos;
        solo_rule_.fill(solo_rule_now_);
        if (solo_skip_on_ && mtp.can_defer() && basalt::core::DraftRuleAdapt::skip_drafts(solo_rule_now_, S_mtp)) {
            // no drafts: the kept rows wait in the main sequence's store for the next round that drafts (NInfer's
            // bypass), and the commit goes out now
            solo_skipped_ = true;
            if (!mtp.defer_rows(mtp.main_store(), v.final_R_all(), sw.out, a + 1, sw.pos, e) || !mtp.idle(e))
                return {Status::Error, e};
            std::string fe;
            const bool flushed = v.commit_flush(fe);
            if (solo_hook_ != nullptr) (*solo_hook_)();
            if (!flushed) return {Status::Error, fe};
            return {};
        }
        solo_skipped_ = false;
        if (solo_skip_on_ && mtp.can_defer()) {   // the skipped rounds' rows, when they lead up to this window
            const int ms_id = mtp.main_store();
            if (mtp.kept_end(ms_id) != sw.pos) mtp.drop_rows(ms_id);
            else if (!mtp.flush(ms_id, e)) return {Status::Error, e};
        }
        mtp.set_rule(&solo_rule_now_);
    }
    if (const int32_t* top = v.top_ids()) mtp.note_candidates(top, (a + 1) * basalt::core::Verifier::kTopIds);
    std::string ce;
    bool flushed = true;
    mtp.set_launch_hook([this, &v, &ce, &flushed, hook = solo_hook_] {
        flushed = v.commit_flush(ce);
        if (hook != nullptr) (*hook)();
    });
    const bool drafted = mtp.draft_from(v.final_R_all(), sw.T, sw.out, sw.pos, a, sw.draft, e, sw.conf, &sw.chain);
    mtp.set_launch_hook(nullptr);
    mtp.set_rule(nullptr);   // (a batch window's chains keep the threshold)
    if (!drafted) return {Status::Error, e};
    if (!flushed || !v.commit_flush(ce)) return {Status::Error, ce};
    sw.n = sw.chain;
    return {};
}

// the block drafter: the window's kept rows join its context, then one block from the anchor
Result QfnEngine::solo_draft_block(SoloWin& sw, basalt::core::Verifier& v, int32_t anchor, int64_t pos) {
    std::string e, ce;
    if (pos != sw.pos + sw.kept) return {Status::Error, "qwen4exp: drafts after a window the session did not keep"};
    const int sess = sw.b >= 0 ? sw.b : 0;
    const cudaStream_t s = v.stream();
    if (!dflash2.draft(sess, anchor, pos, s, e))
        return {Status::Error, e};
    const bool flushed = v.commit_flush(ce);
    if (solo_hook_ != nullptr) (*solo_hook_)();
    if (!flushed) return {Status::Error, ce};
    sw.n = dflash2.take(s, sw.draft, sw.conf, basalt::core::kMtpChainMax);
    return {};
}

Result QfnEngine::solo_draft_end(const SoloWin& sw, int32_t* ids, float* conf, int max_n, int& n) {
    n = std::min(sw.n, max_n);
    std::copy(sw.draft, sw.draft + n, ids);
    std::copy(sw.conf, sw.conf + n, conf);
    return {};
}

Result QfnEngine::slot_bias(int b, const float* bias) {
    if ((size_t) b >= slot_bias_.size()) slot_bias_.resize((size_t) b + 1);
    std::vector<float>& v = slot_bias_[(size_t) b];
    v.clear();
    if (bias != nullptr) {
        v.resize((size_t) n_vocab);
        if (cudaMemcpy(v.data(), bias, v.size() * sizeof(float), cudaMemcpyDefault) != cudaSuccess) {
            v.clear();
            return {Status::Error, "the logit bias could not be read"};
        }
        bias_any_ = true;
    }
    for (SoloWin& sw : solo_win) sw.bias_bound = -2;   // each verifier's next window binds its slot's own
    return {};
}

Result QfnEngine::solo_bias(basalt::core::Verifier& v, const float* bias) {
    std::string e;
    std::vector<float> b;
    if (bias != nullptr) {
        b.resize((size_t) n_vocab);
        if (cudaMemcpy(b.data(), bias, b.size() * sizeof(float), cudaMemcpyDefault) != cudaSuccess)
            return {Status::Error, "the logit bias could not be read"};
    }
    if (!v.set_logit_bias(b, e)) return {Status::Error, e};
    return {};
}

// Slot 0's window of an armed lane round starts once slot 1's window has dispatched its first pool batch (its
// window's end at the latest): the promise the round armed, with a short timeout so a lane that never signals -
// no pool call and a hung window - cannot hold the serving thread longer than the timeout.
void QfnEngine::lane_stagger_wait() {
    if (!lane2_par_ || !lane_stagger_f_.valid()) return;
    (void) lane_stagger_f_.wait_for(std::chrono::microseconds(2000));
}

}  // namespace basalt::models::qwen4exp::serve
