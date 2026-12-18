/**
 * @file
 * @brief Channelized GNSS replicas: a PRN's replica analysed through the F-engine's PFB.
 *  - gnss::ChannelizedReplicaBank
 *  - gnss::prn_secondary
 */

#ifndef GNSS_CHANNELIZED_REPLICA_HPP
#define GNSS_CHANNELIZED_REPLICA_HPP

#include "dspPfbPrototype.hpp" // for Window
#include "gnssSignal.hpp"      // for SignalDescriptor

#include <complex>    // for complex
#include <cstdint>    // for int8_t
#include <fftw3.h>    // for fftwf_plan, fftwf_complex
#include <functional> // for function
#include <string>     // for string
#include <vector>     // for vector

namespace gnss {

/**
 * @struct Channelization
 * @brief The channelizer whose output a replica has to match.
 *
 * The bank folds newest-first (dsp::pfb_fold), so its channel k is the conjugate of channel k
 * of a PFB that folds in time order, as the CHORD F-engine and @ref fftwEngine do. The stages
 * conjugate the data to match (their @c conjugate key).
 *
 * Real input has @c spectrum_length channels, but a signal above the Nyquist frequency is in
 * them too, folded: DFT bin k of a real input is the conjugate of bin fft_len - k. So a channel
 * id k with spectrum_length < k < fft_len names the second Nyquist zone's channel at
 * k * sample_rate / fft_len, whose data are channel fft_len - k's, conjugated (for the stages:
 * left unconjugated). With those ids a carrier above Nyquist is an ordinary carrier:
 * @ref chan_freq and the hop-rate replica take them as they are, and the covering channels
 * include them when @c second_zone is set. The replica rows of
 * ChannelizedReplicaBank::channels() stop at spectrum_length.
 */
struct Channelization {
    double sample_rate = 0.0;                  ///< input samples per second (I/Q pairs count once)
    int spectrum_length = 0;                   ///< channels per hop
    int num_taps = 4;                          ///< PFB taps per channel
    dsp::Window window = dsp::Window::Hamming; ///< PFB prototype window
    /// I/Q input: @c spectrum_length samples per hop rather than twice that, and one carrier
    /// image. Channel k is DFT bin k, so the upper half of the channels lies below the tuned
    /// frequency.
    bool complex_input = false;
    /// The channelizer folds in time order, as @ref fftwEngine does. Its DFT's phase origin is
    /// then one sample after the newest-first fold's, a phase of -2 pi k / fft_len on channel
    /// k of the conjugated data. Off, the replica leaves that phase out; a delay of one sample
    /// absorbs most of it.
    bool time_order_fold = false;
    /// The consumer holds second-Nyquist-zone channels (real input only): the covering channels
    /// then run over both zones.
    bool second_zone = false;

    /// Input samples per hop.
    int fft_len() const {
        return complex_input ? spectrum_length : 2 * spectrum_length;
    }
    /// Centre frequency of channel @p k at the channelizer's input, Hz.
    double chan_freq(int k) const {
        if (complex_input && 2 * k >= spectrum_length)
            k -= spectrum_length;
        return k * (sample_rate / fft_len());
    }
};

/**
 * @class ChannelizedReplicaBank
 * @brief Generates a GNSS replica and analyses it through the same PFB the F-engine uses,
 *        returning per-channel hop streams.
 *
 * By default the replica is a real passband @c code*cos(carrier) pushed through a real-input
 * r2c PFB (@c 2N real samples per hop, @c spectrum_length positive-frequency channels in
 * natural order); a @ref Channelization selects I/Q input or a time-order fold. It is anchored
 * to the absolute sample index, so its inter-channel phases match the channelized data's
 * exactly. Owns its FFTW plan and buffers and the expanded spreading codes; not thread-safe
 * (one bank per worker thread).
 *
 * @author Keith Vanderlinde
 */
class ChannelizedReplicaBank {
public:
    /// @param sig      signal descriptor (chip rate, code length/period).
    /// @param chz      the channelizer to match.
    /// @param f_offset carrier frequency at the channelizer's input, Hz: for I/Q input the
    ///                 carrier minus the tuned frequency, which may be negative.
    /// @param prns     PRN list; @c channels()/@c code_chip() index into it.
    /// @param bds3s_prns PRNs that take the BeiDou-3S code (beidou3sCode.hpp) on the signals that
    ///                 have one; the stages pass the inherited config key @c bds3s_prns.
    ChannelizedReplicaBank(const SignalDescriptor& sig, const Channelization& chz, double f_offset,
                           const std::vector<int>& prns, const std::vector<int>& bds3s_prns = {});
    /// As above for real input and a newest-first fold.
    /// @param sig            signal descriptor (chip rate, code length/period).
    /// @param sample_rate    full (pre-channelization) sample rate, Hz.
    /// @param f_offset       carrier offset from band centre, Hz.
    /// @param spectrum_length channels per hop (the F-engine N).
    /// @param num_taps       PFB taps (must match the F-engine).
    /// @param window         PFB prototype window (must match the F-engine).
    /// @param prns           PRN list; @c channels()/@c code_chip() index into it.
    /// @param bds3s_prns     as above.
    ChannelizedReplicaBank(const SignalDescriptor& sig, double sample_rate, double f_offset,
                           int spectrum_length, int num_taps, dsp::Window window,
                           const std::vector<int>& prns, const std::vector<int>& bds3s_prns = {});
    ~ChannelizedReplicaBank();
    ChannelizedReplicaBank(const ChannelizedReplicaBank&) = delete;
    ChannelizedReplicaBank& operator=(const ChannelizedReplicaBank&) = delete;

    /// Replica for PRN index @c p over @c n_hops hops from @c window_start_sample at the given
    /// code phase and Doppler; returns [spectrum_length][n_hops].
    /// @c nh_phase aligns the secondary (Neuman-Hofman) overlay: the +-1 overlay chip for
    /// absolute primary-period index @c k is @c secondary[(k + nh_phase) mod len]. A negative
    /// value (the default) leaves the overlay off, giving the raw despread. No effect for
    /// signals without a secondary code (L1 C/A, L2C).
    std::vector<std::vector<std::complex<float>>> channels(int p, long long window_start_sample,
                                                           double code_phase_chips,
                                                           double doppler_hz, int n_hops,
                                                           int nh_phase = -1);

    /// Hop-rate channelized replica for the channels in @c want: equal to @ref channels() to
    /// machine precision, but built per chip rather than per sample. The code is constant over
    /// a chip, so the polyphase filter collapses to a per-chip sum: a chip contributes the
    /// cumulative-filter difference @c Phi[k_hi+1]-Phi[k_lo] over its integer tap range, which
    /// is exact because chip boundaries fall between samples. The carrier is a per-hop phasor
    /// plus the channel-carrier offset built into the filter; both images are kept. Each hop
    /// costs O(n_chips) multiply-adds; the O(num_taps*fft_len) filter build amortizes over a
    /// stream.
    ///
    /// @c nav_bit (optional) gives the +-1 data bit for an absolute chip index. Data-bit edges
    /// fall on code-period boundaries, so applying it per chip gives the exact data-wiped
    /// replica; a per-hop multiply would smear the ~num_taps hops that straddle an edge.
    /// Returns [want.size()][n_hops].
    std::vector<std::vector<std::complex<float>>>
    channels_hoprate(int p, long long window_start_sample, double code_phase_chips,
                     double doppler_hz, int n_hops, const std::vector<int>& want,
                     const std::function<float(long long)>& nav_bit = {}, int nh_phase = -1) const;

    /// The slowly varying half of the hop-rate generator: the cumulative channel filters (both
    /// carrier images) for @c chans at @c doppler_hz. Doppler enters only through the carrier
    /// offset, so a filter stays usable for tens of Hz of drift. Built by @ref hoprate_filter,
    /// consumed by @ref hoprate_stream.
    struct HopRateFilter {
        int prn_index = -1; ///< PRN this filter's carrier was built for (FDMA); -1 = band-wide
        int n_chips = 0;
        /// First chip of the gather window; chips below it contribute zero. Non-zero only with
        /// centered truncation (@ref set_chips_centered). The prototype is a windowed sinc with
        /// its main lobe mid-span, so a one-sided cap [0, max_chips) cuts through the peak: at
        /// CHORD's 210-chip span a cap of 105 keeps 50.6% of the filter energy, while the
        /// centered window [d_first, n_chips) of the same length keeps 99.6%.
        int d_first = 0;
        std::vector<std::vector<std::complex<double>>> PhiA, PhiB; ///< [channel][Lf+1]
        /// The carrier this filter was built at, radians/sample: the PRN's carrier offset plus
        /// the Doppler.
        double wc_built = 0.0;
    };
    /// @c prn_index selects that PRN's carrier offset (FDMA); -1 = the band offset alone. Under
    /// FDMA a filter is valid only for the PRN it was built for; @ref hoprate_stream asserts it.
    HopRateFilter hoprate_filter(const std::vector<int>& want, double doppler_hz,
                                 int prn_index = -1) const;

    /// @ref hoprate_filter's PhiB alone (bit-identical), written into @c f, whose PhiB storage
    /// is reused; PhiA is left empty. For a caller that rebuilds the filter often and reads only
    /// the -carrier image (the Psi table builder). Under I/Q input or a time-order fold both
    /// images are built, as hoprate_filter builds them, and PhiB kept.
    void hoprate_filter_b(const std::vector<int>& want, double doppler_hz, int prn_index,
                          HopRateFilter& f) const;

    /// @ref hoprate_filter's Phi tables written into caller storage as float (re, im) pairs,
    /// laid out [channel][Lf+1] like the GPU tables. Each entry is the double-precision prefix
    /// sum rounded once, so no complex<double> tables are allocated. @c phiA and @c phiB each
    /// hold want.size() * (Lf+1) pairs. Returns the filter's chip span and carrier, with
    /// @c PhiA and @c PhiB left empty.
    HopRateFilter hoprate_filter_f32(const std::vector<int>& want, double doppler_hz, int prn_index,
                                     float* phiA, float* phiB) const;

    /// Stream @c n_hops from a prebuilt @ref HopRateFilter. The per-hop carrier phasor and code
    /// phase use the given @c code_phase_chips and @c doppler_hz exactly; the filter shape comes
    /// from @c f, built for a nearby Doppler. @c nav_bit is applied per chip, as in
    /// @ref channels_hoprate.
    std::vector<std::vector<std::complex<float>>>
    hoprate_stream(const HopRateFilter& f, int p, long long window_start_sample,
                   double code_phase_chips, double doppler_hz, int n_hops,
                   const std::function<float(long long)>& nav_bit = {}, int nh_phase = -1) const;

    /// @ref hoprate_stream into a caller-owned buffer, resized only when it does not fit, so a
    /// caller evaluating many trial phases in a parallel loop allocates once per thread rather
    /// than once per evaluation.
    void hoprate_stream_into(const HopRateFilter& f, int p, long long window_start_sample,
                             double code_phase_chips, double doppler_hz, int n_hops,
                             const std::function<float(long long)>& nav_bit, int nh_phase,
                             std::vector<std::vector<std::complex<float>>>& out) const;

    /// The adjoint of @ref hoprate_stream_into: each chip's matched-filter output. For channel
    /// streams @c data (one pointer per channel of @c f, @c n_hops hops from
    /// @c window_start_sample), adds to @c z[c - chip_lo], for every chip c in
    /// [chip_lo, chip_lo + z.size()), the sum over hops and channels of the data times the
    /// conjugate of chip c's contribution to the replica. The despread of any code on this chip
    /// grid is then sum_c code(c) * z[c - chip_lo], as gnss::channelized_despread gives it
    /// against that code's replica, so a bank of codes (GW_1202's 64 CSK shifts) costs one pass
    /// over the data.
    void hoprate_adjoint(const HopRateFilter& f, long long window_start_sample,
                         double code_phase_chips, double doppler_hz, int n_hops,
                         const std::vector<const std::complex<float>*>& data, long long chip_lo,
                         std::vector<std::complex<double>>& z) const;

    /// Global channel indices whose passband covers the carrier at @c doppler_hz.
    /// @c prn_index selects that PRN's carrier offset (FDMA); -1 = the band offset alone.
    std::vector<int> covering_bins(double doppler_hz, double doppler_margin_hz,
                                   int prn_index = -1) const;

    // ---- FDMA (GLONASS L1OF/L2OF) ----
    // CDMA signals share one carrier and identify the satellite by its code. GLONASS FDMA
    // satellites share one 511-chip code and are separated by carrier: satellite k sits at
    // 1246.0 + k*0.4375 MHz on L2, and the whole comb (k = -7..+6, 5.69 MHz) fits in one tuning.
    // These set a per-PRN carrier offset on top of @c f_offset; an unset PRN gets 0 Hz (CDMA).

    /// Extra carrier offset per PRN index (construction order), Hz, on top of @c f_offset
    /// (0 = CDMA default); an empty vector clears it (CDMA). Stages pass the config's
    /// `prn_freq_offset_hz` here.
    void set_prn_freq_offsets(const std::vector<double>& df_hz);

    /// Number of PRNs with a non-zero offset, for the stage's startup log: an all-zero table on
    /// an FDMA signal puts every satellite at band centre, which looks like a broken code.
    int prn_freq_offsets_set() const;

    /// Total carrier offset from band centre for PRN index @c p: @c f_offset + its FDMA
    /// offset. @c p < 0 (or unset) gives the band offset alone.
    double carrier_offset(int prn_index) const;

    /// Covering channels for the union of every PRN's carrier, for a caller that extracts one
    /// channel set for all PRNs (the search does). Equal to @ref covering_bins for CDMA.
    /// Over-covering is safe: each PRN's replica is ~0 outside its own lobe, so the matched
    /// filter, which normalises by |replica|, gives those channels no weight. The cost is
    /// compute, not SNR.
    std::vector<int> covering_bins_union(double doppler_hz, double doppler_margin_hz) const;

    /// Bipolar code chip for PRN index @c p at fractional chip phase (wraps period).
    int8_t code_chip(int p, double chip_phase) const;

    // ---- Slot membership (docs/CHORD_LIVE_PRN_RECONFIG.md) ----
    // The bank is the record of which PRN each slot holds; consumers ask it rather than keep
    // their own copy.

    /// The PRN in each slot, in construction order (@c code_chip / @c channels index into it).
    const std::vector<int>& prns() const {
        return _prns;
    }
    /// PRN in slot @c p; -1 if @c p is out of range.
    int prn_at(int p) const {
        return (p >= 0 && p < (int)_prns.size()) ? _prns[(size_t)p] : -1;
    }

    /// Repoint slot @c p at a different satellite in place, rebuilding only that slot's
    /// expanded code table. It has to be in place: @ref GnssCudaDespread holds the bank by
    /// reference, so the bank cannot be replaced under a live GPU command. Nothing else in the
    /// bank (signal, sample rate, PFB, comb_mult, code length) depends on which PRN a slot holds.
    ///
    /// This is not the whole swap. Everything keyed to slot @c p elsewhere (the GPU code table,
    /// Phi caches, seeds, trims, power averages, element cal, detections) still describes the
    /// old satellite, and the caller must reset it in the same step; see
    /// gnss::TrackChain::apply_prn_swaps.
    ///
    /// Returns false, changing nothing, if @c p is out of range, @c prn has no code for this
    /// signal, or the bank has FDMA offsets set. Costs one code expansion.
    bool set_prn(int p, int prn);

    /// Secondary (Neuman-Hofman) overlay length in primary periods (NH10=10 on L5 I5,
    /// NH20=20 on L5 Q5); 0 if the signal has no overlay. Also the number of @c nh_phase
    /// alignments to search.
    int secondary_length() const {
        return _secondary_length;
    }

    /// Bipolar (+-1) secondary-overlay chip for absolute primary-period index @c period at
    /// alignment @c nh_phase; +1 if the signal has no secondary code (so it composes as a no-op).
    int overlay_sign(long long period, int nh_phase) const;

    /// Code-Doppler feed-forward sign: +1 means an approaching satellite's code runs fast, like
    /// its carrier; 0 disables the feed-forward. The stages run +1; e2e's --code-doppler-sign
    /// and the boost tests change it.
    double code_doppler_sign = 1.0;

    /// Absolute code advance, in COMBINED chips mod @c eff_code_length, from sample 0 to the
    /// per-hop reference of the window starting at @c window_start_sample, at @c doppler_hz.
    /// This is the term every replica generator here adds internally (C(n) = CM*arg + n*cps).
    double window_advance_chips(long long window_start_sample, double doppler_hz) const;

    /// Convert between a physical code phase and a generator argument. Every code phase that
    /// crosses a stage boundary goes through these.
    ///
    /// Every generator here, and the GPU kernel that mirrors them, defines the code phase at
    /// absolute sample n as C(n) = comb_mult*code_phase_chips + n*cps(doppler). The
    /// @c code_phase_chips argument is therefore not a physical phase: it is referred back to
    /// sample 0 along a Doppler-scaled code rate, with a lever of
    ///
    ///     d(argument)/d(doppler) = -n * chip_rate/(sample_rate * carrier)
    ///
    /// which is ~5095 chips per Hz at n ~ 1.9e15 samples (6.8 days of F-engine uptime). An
    /// argument is meaningful only with the exact Doppler it was derived at: with a Doppler
    /// 0.002 Hz different, the despread lands 10 chips away, outside the DLL's capture.
    ///
    /// So never transport or extrapolate an argument. Convert it to a phase at its own epoch
    /// with its own Doppler (@c phase_from_arg; the lever cancels exactly), propagate in the
    /// phase domain, and convert back with the Doppler actually passed to the generator
    /// (@c arg_from_phase). A Doppler error then accrues only over the propagation interval.
    ///
    /// @c phase is in combined chips mod @c eff_code_length; @c arg is in the generator's own
    /// units mod @c code_length (the same unless comb_mult > 1).
    double phase_from_arg(double arg, long long window_start_sample, double doppler_hz) const;
    double arg_from_phase(double phase, long long window_start_sample, double doppler_hz) const;

    int spectrum_length() const {
        return _N;
    }
    const Channelization& channelization() const {
        return _chz;
    }
    /// Centre frequency of channel @p k at the channelizer's input, Hz.
    double chan_freq(int k) const {
        return _chz.chan_freq(k);
    }
    int fft_len() const {
        return _fft_len;
    }
    int num_taps() const {
        return _num_taps;
    }
    double f_offset() const {
        return _f_offset;
    }
    int repl_period_hops() const {
        return _repl_period_hops;
    }
    const char* signal_name() const {
        return _sig.name;
    }
    double chip_rate_hz() const {
        return _sig.chip_rate_hz;
    }
    double carrier_hz() const {
        return _sig.carrier_hz;
    } ///< sky carrier (for code-Doppler)
    long code_length() const {
        return _sig.code_length;
    }
    // Combined-stream (TDM/BOC expanded) quantities and the code table, which an external (GPU)
    // despread needs to reproduce hoprate_stream exactly (see GnssCudaDespread).
    double eff_chip_rate() const {
        return _eff_chip_rate;
    }
    /// Truncate the per-hop chip gather to at most this many chips (0 = the filter's full
    /// span). Synthesis cost is linear in the gather depth, but the PFB span is the channel
    /// response, so a shorter gather is a different replica. Set on the bank so the CPU
    /// despread and the search refine build the same replica as the GPU path.
    void set_max_chips(int n) {
        _max_chips = n;
    }
    /// Centre the max_chips window on the prototype peak instead of starting it at chip 0
    /// (see HopRateFilter::d_first).
    void set_chips_centered(bool c) {
        _chips_centered = c;
    }

    long eff_code_length() const {
        return _eff_code_length;
    }
    int comb_mult() const {
        return _comb_mult;
    }
    const std::vector<int8_t>& full_code(int p) const {
        return _full_code[(size_t)p];
    }

private:
    /// The taps of the hop whose newest sample is @p n_m that each chip covers: chip
    /// chip0 - d owns taps [k_lo[d], k_hi[d]] (empty when k_hi < k_lo). Returns chip0. Shared by
    /// @ref hoprate_stream_into and @ref hoprate_adjoint.
    long long hop_chip_taps(const HopRateFilter& f, double cp0, double cps, long long n_m,
                            std::vector<int>& k_lo, std::vector<int>& k_hi) const;
    /// The chip span, truncation and carrier shared by @ref hoprate_filter and
    /// @ref hoprate_filter_f32.
    HopRateFilter hoprate_header(double doppler_hz, int prn_index) const;
    /// The factors on channel @p chan's +carrier and -carrier images under a Channelization
    /// other than the default.
    void image_weights(int chan, std::complex<double>& wa, std::complex<double>& wb) const;
    /// Expand one PRN's component code into the combined stream this bank works in (TDM
    /// zero-stuffing, BOC half-cycles, or plain). Shared by the constructor and @ref set_prn so
    /// a slot swapped at runtime gets exactly the table it would have had at startup.
    std::vector<int8_t> build_full_code(int prn) const;

    int _max_chips = 0;           ///< 0 = the filter's true span (see set_max_chips)
    bool _chips_centered = false; ///< see set_chips_centered
    SignalDescriptor _sig;
    Channelization _chz;
    double _sample_rate;
    std::vector<double> _prn_df; ///< per-PRN FDMA carrier offset, Hz (empty/0 = CDMA)
    double _f_offset;
    int _N;
    int _fft_len; ///< input samples per hop: 2*N real (r2c), or N for I/Q input
    int _num_taps;
    int _repl_period_hops; ///< code_samples / gcd(fft_len, code_samples)
    // The bank works on the combined stream: a time-multiplexed component (L2C CM/CL) at its
    // tdm_phase parity with zeros at the sibling's, or a BOC(m,m) code expanded into 2m
    // half-cycles per chip. comb_mult = 1 (eff_* == _sig.*) for ordinary signals.
    int _comb_mult;        ///< 2 if time-multiplexed, 2m for BOC(m,m), else 1
    double _eff_chip_rate; ///< _sig.chip_rate_hz * _comb_mult (combined chipping rate)
    long _eff_code_length; ///< _sig.code_length * _comb_mult (combined-stream length)
    std::vector<float> _proto;
    std::vector<int> _prns;       ///< PRN per slot; mutable via @ref set_prn
    std::vector<int> _bds3s_prns; ///< PRNs on their BeiDou-3S code
    std::vector<std::vector<int8_t>> _full_code;
    std::vector<int8_t> _secondary; ///< +-1 Neuman-Hofman overlay (NH10/NH20); empty if none
    int _secondary_length = 0;      ///< overlay period in primary periods; 0 = no overlay

    /// channels()'s transform: _fold (real) to _spec, or _spec in place for I/Q input.
    float* _fold;
    fftwf_complex* _spec;
    fftwf_plan _p_fwd;
    std::vector<float> _replica_hist;
};

/// The per-PRN secondary code (+-1) that the @c *_CS signal tiles over primary-only signal
/// @p name (GAL_E5A_Q, GAL_E5B_Q, GAL_E6_C, BDS_B2A_P); empty for any other signal. A bank on
/// the primary does not hold it: its overlay slot carries only shared codes.
std::vector<int8_t> prn_secondary(const std::string& name, int prn);

/// The per-PRN overlay (+-1 per primary period) of a pilot whose 18 s overlay no descriptor
/// tiles into the code: GPS_L1C_P's L1CO and BDS_B1C_P's secondary, 1800 periods each, the
/// first on a multiple of 18 s of the system's time (GPST, BDT). Empty for any other signal
/// and for a PRN the signal does not define. A tracker applies it per code period
/// (TrackChain, by the seed's nav_frame_at_ref); the search does not use it.
std::vector<int8_t> prn_overlay(const std::string& name, int prn);

/// The signs of @p n consecutive code periods from absolute period index @p first (periods of
/// the system's time since its epoch) under overlay @p ov, into @p out. False, and nothing
/// written, for an empty overlay.
inline bool prn_overlay_signs(const std::vector<int8_t>& ov, long long first, int n, int8_t* out) {
    const long long len = (long long)ov.size();
    if (len == 0)
        return false;
    long long i = first % len;
    if (i < 0)
        i += len;
    for (int k = 0; k < n; ++k, i = (i + 1 == len) ? 0 : i + 1)
        out[k] = ov[(size_t)i];
    return true;
}

} // namespace gnss

#endif // GNSS_CHANNELIZED_REPLICA_HPP
