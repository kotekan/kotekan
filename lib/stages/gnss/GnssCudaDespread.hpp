#ifndef GNSS_CUDA_DESPREAD_HPP
#define GNSS_CUDA_DESPREAD_HPP

#include "gnssChannelizedDespread.hpp" // for DespreadResult
#include "gnssChannelizedReplica.hpp"  // for ChannelizedReplicaBank

#include <array>
#include <complex>
#include <cstdint>
#include <memory>
#include <vector>

/**
 * Host-side driver for the GPU GNSS despread kernels (lib/cuda/cudaGnssDespreadKernel.cu and
 * lib/cuda/cudaGnssChordDespread.cu).
 *
 * Owns the device code table and the per-PRN, Doppler-bucketed Phi filter tables, and builds the
 * per-PRN jobs. Replicas follow ChannelizedReplicaBank::hoprate_stream. Phi tables cover every
 * local channel (a job selects its covering subset with a 64-bit mask) and are rebuilt on the CPU
 * only when a PRN's Doppler moves more than refresh_hz. @ref despread_batch synchronizes; the
 * enqueue_* calls are ordered on the caller's stream and do not. Under @ref set_psi_synth the
 * per-PRN tables are Psi code-phase tables instead (lib/cuda/cudaGnssPsiSynth.hpp), built on
 * a builder thread the engine owns and admitted per record through @ref psi_ready, and
 * @ref enqueue_psi_pack fuses the synthesis with the N^2 pack.
 *
 * Built only when USE_CUDA=ON.
 */
namespace guowang {
struct Gw1202NavPages;
}

class GnssCudaDespread {
public:
    /// @param bank the replica bank (code tables, filter builder, geometry), held by reference
    /// @param n_prn number of PRN slots
    /// @param chan_ids the global bin index of every local channel, in local order (at most 64,
    ///        unique, inside [0, spectrum_length)). No contiguity, ordering, spacing or comb
    ///        structure is assumed: each local channel's replica is built at its own bin's
    ///        centre frequency, because the PFB filter is per bin. There is no offset/count
    ///        form, because an offset of 0 for a strided comb would silently build every
    ///        replica near DC; a contiguous subband passes its ids (std::iota).
    /// @param n_hops hops per record window
    /// @param sample_rate samples per second
    /// @param refresh_hz rebuild a PRN's Phi bucket when its Doppler moves further than this
    GnssCudaDespread(gnss::ChannelizedReplicaBank& bank, int n_prn,
                     const std::vector<int>& chan_ids, int n_hops, double sample_rate,
                     double refresh_hz = 100.0);
    ~GnssCudaDespread();

    // ---- Slot membership (docs/CHORD_LIVE_PRN_RECONFIG.md) ----

    /// Repoint slot @c p at a different satellite: updates the bank's code table for the slot
    /// (unless another engine sharing the bank already has), re-uploads that slot's code to the
    /// device, and drops the per-slot state held here (Phi cache, last_ang0, last_phi_ddop).
    ///
    /// The code upload is ordered on @c stream because the previous frame's kernels may still
    /// be reading the code table; an unordered copy could hand them a mix of two satellites'
    /// codes. Pass the stream the despread is enqueued on, or nullptr for this engine's own
    /// stream (the one @ref despread_batch uses).
    ///
    /// This is only the GPU half of the swap. Seeds, trims, power averages, element cal and
    /// anything else the caller keys by slot still describe the old satellite; see
    /// gnss::TrackChain::apply_prn_swaps.
    ///
    /// Returns false, having changed nothing, if the slot is out of range, the PRN has no code
    /// for this signal, or the bank is FDMA (see ChannelizedReplicaBank::set_prn).
    bool set_prn(int p, int prn, void* stream /*cudaStream_t*/);

    /// Overwrite chips @p first ... @p first + n - 1 (indices mod the code length, so a span may
    /// wrap) of slot @p p's code table on the device, ordered on @p stream as @ref set_prn's
    /// upload is. For a signal whose code is not a fixed table (GPS_L2PW: P times the measured
    /// W, gnssPwCode.hpp): the caller writes each record's chips, with the filter span either
    /// side, before it enqueues that record's synthesis on the same stream. The bank's own copy
    /// is not changed, so a later @ref set_prn puts the bank's code back. Not for the Psi
    /// synthesis, whose tables are built from the bank's code. Returns false, having changed
    /// nothing, if the slot is out of range or @p n is not in [0, code length].
    bool write_code_span(int p, long first, const int8_t* chips, long n,
                         void* stream /*cudaStream_t*/);

    /// The device code table (int8 chips, every slot's code_length() entries), slot @p p's
    /// offset in it, and a slot's length. A kernel that writes a slot's chips itself
    /// (gnss_cuda::launch_pw_fill) must be enqueued on the stream the synthesis is.
    void* device_code() const;
    int code_offset(int p) const;
    long code_length() const;

    /// Upload one record window ([hop][chan] complex float) for @ref despread_batch.
    /// The data are taken as given: a second-zone channel's (second_zone_mask) must already be
    /// decoded in its own convention, without the F-engine conjugate (GnssChordDequantize).
    void upload_window(const std::complex<float>* window, long long window_start_sample);

    /// One PRN's E/P/L despread request.
    struct Spec {
        int p;                     ///< PRN slot
        double cp_seed;            ///< prompt code-phase argument, component chips
        double spacing_chips;      ///< Early/Late offset from the prompt, component chips
        double doppler_hz;         ///< replica Doppler, Hz: sets the carrier and the code rate
        std::vector<int> covering; ///< local channel indices in this PRN's covering set
        /// The broker's carrier trim, Hz, added to the replica carrier only, never to the code
        /// rate: carrier and code are separate control paths. The exported commanded phase
        /// (PrnCtl::f_nco, GnssGpuRecordAssemble) integrates the same trim, so it must be
        /// applied here. Last and defaulted so that brace-initialized Specs listing only the
        /// members before it carry no trim.
        double ctrim_hz = 0.0;
        /// GuoWang data-sign wipe (guowang1202Nav): the satellite's absolute 2 ms frame index
        /// at this record's reference sample and its message pages. nav_frame < 0 or no pages
        /// = no wipe. Defaulted and last, as ctrim_hz.
        long long nav_frame = -1;
        const guowang::Gw1202NavPages* nav_pages = nullptr;
        /// Streamed data signs (TrackChain's set_nav_symbols), used without nav_pages: nav[k]
        /// is the sign of the k-th data symbol from this record's first, or 0 to mask it (its
        /// hops are left out of the correlations and the replica energy). Under psi_synth a
        /// symbol is one code period (gnss_cuda::PsiJob::nav); on the waveform path it is
        /// nav_symbol_chips long (combined chips; 0 = one code period).
        static constexpr int NAV_N = 16;
        std::array<int8_t, NAV_N> nav{};
        bool nav_on = false;
        double nav_symbol_chips = 0.0;
        /// Code shift keyed symbols (QZSS L6), with nav_on: the replica of symbol k is the code
        /// shifted by csk[k] combined chips, or none where nav[k] is 0. Waveform path only.
        std::array<int16_t, NAV_N> csk{};
    };

    /// Despread every spec's E/P/L in one kernel launch, against the uploaded window, and wait
    /// for the result. At most @ref max_batch_specs specs. Results are parallel to @c specs,
    /// each {early, prompt, late}, summed over channels: amplitude, correlation and
    /// replica_energy as gnss::channelized_despread computes them.
    std::vector<std::array<gnss::DespreadResult, 3>> despread_batch(const std::vector<Spec>& specs);

    /// The prompt code phase of @p sp at absolute sample @p sample, combined chips reduced mod
    /// the code length as @ref build_jobs reduces it, and into @p cps (when given) its chips per
    /// sample. For a caller that prepares the chips a record's synthesis will read.
    double code_phase_at(const Spec& sp, long long sample, double* cps = nullptr) const;

    /// Cap the per-hop chip gather at @c n chips, a window centred on the PFB span (0 = the
    /// filter's full span, ~210 chips at CHORD: 65536 samples at 312.8 samples/chip). Synthesis
    /// cost is linear in the depth, but the span is the channel response, so a capped gather is
    /// a different replica. The prototype (a windowed sinc) peaks mid-span: a centred 105-chip
    /// window keeps 99.6% of the filter energy, where a cap starting at chip 0 would cut through
    /// the peak. Applies on top of any cap set on the bank. Every kernel this class launches
    /// honours the resulting d_first.
    void set_max_chips(int n);

    /// Store the per-PRN Phi tables as __half2 from now on, halving their device footprint
    /// (storage error ~3.3e-4 relative). Off until called; there is no way back to float2.
    /// Afterwards @ref despread_batch throws, because its kernel reads Phi as float2;
    /// @ref enqueue_waveform and @ref enqueue_batch_nm support it.
    void set_phi_fp16();

    /// Synthesise the prompt alone and take E and L as its per-channel rotations (the @c rot
    /// argument of gnss_cuda::launch_waveform), one chip walk per hop instead of three.
    /// @ref enqueue_waveform, @ref enqueue_batch_nm and @ref enqueue_psi_pack honour it;
    /// @ref despread_batch keeps its three trials. @ref enqueue_batch_nm also correlates the
    /// prompt alone and rotates its correlation into E and L.
    void set_epl_from_prompt();

    /// Arm the code-phase-table ("Psi") synthesis for @ref enqueue_psi_pack
    /// (lib/cuda/cudaGnssPsiSynth.hpp): per PRN slot a Doppler-bucketed table of the replica
    /// on a chip grid, rebuilt when the slot's Doppler moves more than @c refresh_hz and
    /// invalidated by @ref set_prn like the Phi cache. The tables are the full PFB span (the
    /// bank must not truncate it; build_psi_split_from refuses), so the cap set by
    /// @ref set_max_chips does not apply on this path. Does not touch the Phi path.
    ///
    /// The builds run on one builder thread per engine (started by the first @ref psi_ready,
    /// joined by the destructor), never on the caller's thread: a build is milliseconds of
    /// CPU per PRN (gnss_cuda::build_psi_split_from), and the first seeds of a chain ask for every
    /// slot's at once. Startup therefore fills in PRN by PRN: each slot is dark (left out of
    /// the record, as a slot without a seed) until its tables are built and uploaded, one
    /// upload per record, so full coverage of a chain's 12 slots takes about 12 records at
    /// best and in practice the builds' sum (tens of ms per chain by FFT) spread over a few
    /// frames; a swapped slot (set_prn) goes through the same. A table past the refresh band
    /// keeps serving while its replacement builds, up to twice the band, so a refresh never
    /// darkens a slot.
    ///
    /// Throws std::runtime_error if a slot's table would be over 64 MiB, or the engine's over
    /// 512 MiB: a table spans one primary period of the code, so a code with no short period
    /// (GLO_L2P) needs the Phi path. Throws too if the far carrier image of a channel is not
    /// negligible, since the table holds the near one only.
    void set_psi_synth(double refresh_hz = 30.0);

    /// Bit ci: local channel ci is a second-Nyquist-zone channel (an id above spectrum_length
    /// under gnss::Channelization::second_zone), whose data are the conjugate of the frame
    /// channel it reads (DespreadParams::conj_flip). The N x M correlation flips its data, the
    /// pack (launch_pack44) its replica; set_psi_synth refuses such a chain.
    unsigned long long second_zone_mask() const;

    /// Under @ref set_psi_synth: may PRN slot @p p be despread this record at this Doppler?
    /// True when its Psi tables are on the device and within twice the refresh band. Otherwise
    /// false, and a build at this Doppler is queued on the builder thread (once per slot: a
    /// request already queued, building or awaiting upload is not repeated); the caller leaves
    /// the slot out of the record. A build past the refresh band but within twice of it is
    /// queued too, with the slot still admitted. Finished builds are uploaded here, on
    /// @c stream (pinned, asynchronous), at most one per record between two
    /// @ref enqueue_psi_pack calls, so that the upload cost per record is bounded (one slot's
    /// tables: 0.6 MB fp32 / 0.3 MB fp16 at L5 geometry) and the staging ring is never waited
    /// on. A build that failed (a code with no primary period, a far carrier image on a
    /// channel, no memory) is logged and gives no table: the slot is dark, or goes dark once its
    /// last table is out of the band. It is tried again when the Doppler has moved by the
    /// refresh band, the slot has a new PRN, or 60 s have passed. Call it before building the
    /// slot's Spec; @ref enqueue_psi_pack refuses a spec whose slot has no tables.
    bool psi_ready(int p, double doppler_hz, void* stream /*cudaStream_t*/);

    /// Store the Psi tables as __half2 from now on (storage error ~1.8e-4 relative per sample)
    /// and take the __half2 table kernel. Off until called; no way back.
    /// Independent of @ref set_phi_fp16: the Psi path never reads Phi.
    void set_psi_fp16();

    /// For tests: @ref psi_ready waits on the caller's thread for each build it queues, and for
    /// a staging slot to upload through, so which tables a record uses depends on the calls
    /// alone, not on the builder's or the GPU's progress. Every build then stalls the caller,
    /// which a node cannot afford. Off until called; no way back.
    void set_psi_sync_build();

    /// Largest @c specs.size() for @ref despread_batch, @ref build_jobs and the Spec-taking
    /// enqueue_* calls: the host job staging, and despread_batch's device job arena, hold n_prn
    /// jobs (one per PRN slot). Nothing checks the bound. It is not gnss_gpu::max_specs(n_prn),
    /// which sizes a whole frame's device arena across records. A caller batching many specs
    /// against one PRN (the search refine) must chunk against this.
    int max_batch_specs() const;

    /// The ang0 (DespreadJob::ang0, radians) this engine last gave the kernel for PRN slot
    /// @p p, read back from the job rather than recomputed. NaN until the slot builds a job,
    /// and again after @ref set_prn repoints the slot. Exported as gnss::REC_ANG0 (see there
    /// for why).
    double last_ang0(int p) const;

    /// Doppler of slot @p p's last job minus the Doppler its Phi table was built at, Hz; NaN as
    /// for @ref last_ang0. Phi is rebuilt only past refresh_hz, so this is per-instance state
    /// (gnss::REC_PHI_DDOP). Under @ref set_psi_synth it is the Psi table's staleness, the
    /// same quantity for the table that path reads.
    double last_phi_ddop(int p) const;

    /// The per-channel rotation the last @ref enqueue_waveform handed the kernel for PRN slot
    /// @p p under @ref set_epl_from_prompt (the E trial's rotation, radians, one per channel in
    /// the bank's channel order), read back from what was uploaded. nullptr unless
    /// set_epl_from_prompt is on and the slot has built a job. Valid until the slot's next
    /// job.
    const float* last_rot(int p) const;

    /// Build the per-PRN jobs for @c specs and upload them to @c d_jobs_slot on @c stream. Every
    /// enqueue_* call that takes Specs builds its jobs here, so their replicas cannot differ.
    void build_jobs(const std::vector<Spec>& specs, void* d_jobs_slot,
                    long long window_start_sample, void* stream);

    /// CHORD N x M: generate the replicas once, then correlate them against @c n_elem antennas.
    /// With fp32 tables the replicas equal the fused despread's (launch_despread); only the
    /// consumer differs, accumulating in float (cuda_gnss_despread_test checks the two kernel
    /// paths agree to float rounding at N=1).
    ///
    /// @c d_frame is the 4+4b voltage in CHORD's native [hop][chan][elem] order, as
    /// GnssChordVoltageTap emits it, with strides @c frame_chan_stride and @c elem_stride;
    /// @c d_chan_scale is [n_chan] lsb-to-volts and @c d_chan_ids [n_chan] each local channel's
    /// index in the frame. @c d_wave is scratch for the replicas, [3*specs][n_chan][n_hops]
    /// float2. @c conjugate negates the imaginary part of every data sample
    /// (DespreadParams::conj_data).
    ///
    /// Correlations have an element axis, [4*specs][n_chan][n_elem]; energies do not,
    /// [4*specs][n_chan], because one replica serves every antenna. The record schema mirrors
    /// this: energies in the per-PRN header, correlations in the element blocks (gnssRecord.hpp).
    /// Returns 4 * specs.size().
    int enqueue_batch_nm(const void* d_frame, const void* d_chan_scale, const int* d_chan_ids,
                         void* d_wave, int n_elem, int elem_stride, int frame_chan_stride,
                         long long window_start_sample, const std::vector<Spec>& specs,
                         void* d_jobs_slot, void* d_corr_out /*double2 [4*specs][nchan][nelem]*/,
                         void* d_energy_out /*double [4*specs][nchan]*/, void* stream,
                         bool conjugate = false);

    /// @ref enqueue_batch_nm for this chain and @p data, a data component despread at this
    /// chain's seeds (cudaGnssTrack's @c data block), in one waveform launch: the data prompt is
    /// gathered in this chain's chip walk (gnss_cuda::launch_waveform_pair), then each chain is
    /// correlated into its own outputs. Both engines must have @ref set_epl_from_prompt, the
    /// same channels and record length, and @p data_specs must hold @p specs' slots in order;
    /// otherwise nothing is enqueued and false is returned, for the caller to enqueue the two
    /// chains separately.
    bool enqueue_batch_nm_pair(GnssCudaDespread& data, const void* d_frame,
                               const void* d_chan_scale, const int* d_chan_ids, int n_elem,
                               int elem_stride, int frame_chan_stride,
                               long long window_start_sample, const std::vector<Spec>& specs,
                               const std::vector<Spec>& data_specs, void* d_wave, void* d_jobs_slot,
                               void* d_corr_out, void* d_energy_out, void* d_wave_data,
                               void* d_jobs_data, void* d_corr_data, void* d_energy_data,
                               void* stream, bool conjugate = false);

    /// Replicas only: the first half of @ref enqueue_batch_nm (same build_jobs, same
    /// launch_waveform) with no correlation. cudaGnssInject uses it: the correlation happens
    /// later in the N^2 kernel, against these waveforms quantized into synthetic 4+4b inputs by
    /// launch_pack44. @c d_wave is [3*specs][n_chan][n_hops] float2, @c d_energy_out
    /// [4*specs][n_chan] double, rows E/P/L/P_HEAD (row 3 is the head-gated prompt energy).
    /// Returns specs.size(), the job count.
    int enqueue_waveform(long long window_start_sample, const std::vector<Spec>& specs,
                         void* d_jobs_slot, void* d_wave,
                         void* d_energy_out /*double [4*specs][n_chan]*/, void* stream);

    /// Psi path of cudaGnssInject: @ref enqueue_waveform's replicas written straight into the
    /// N^2 synthetic lanes by gnss_cuda::launch_psi_pack, which replaces launch_waveform +
    /// launch_pack44 and needs no wave buffer. Requires @ref set_psi_synth. The jobs are built
    /// by @ref build_jobs (same DespreadJob, same last_ang0 / last_rot records), with the
    /// slot's Psi tables in place of Phi; every spec's slot must have been admitted by
    /// @ref psi_ready this record (a slot without tables throws: nothing is built here).
    /// @c d_pjobs_slot ([specs] gnss_cuda::PsiJob) and @c d_theta_slot
    /// ([specs][n_chan] float) are this record's device slices, allocated by the caller like
    /// @c d_jobs_slot. @c slot2spec_dev, @c n_slot, @c lanes_per_slot, @c chan_map_dev,
    /// @c frame_chan_stride, @c n_lanes, @c lane_base, @c lane_pitch and @c d_synth_rec are
    /// launch_pack44's; @c energy_scale is launch_psi_pack's (cudaGnssInject's per-slot
    /// quantizer scale rows, set by each slot's first record of the frame). The E and L
    /// lanes are the rotated prompt under @ref set_epl_from_prompt (the ROT contract of
    /// launch_waveform). The launch is unconditional, as launch_pack44's is: with no spec the
    /// record's lanes are still refreshed (0x88). Returns specs.size().
    int enqueue_psi_pack(long long window_start_sample, const std::vector<Spec>& specs,
                         void* d_jobs_slot, void* d_pjobs_slot, void* d_theta_slot,
                         const int* slot2spec_dev, int n_slot, int lanes_per_slot,
                         const int* chan_map_dev, int frame_chan_stride, int n_lanes, int lane_base,
                         int lane_pitch, double* energy_scale,
                         void* d_energy_out /*double [4*specs][n_chan]*/,
                         unsigned char* d_synth_rec, void* stream);

private:
    struct Impl;
    std::unique_ptr<Impl> _impl;
};

#endif
