/**
 * @file
 * @brief The N^2 tiles and cudaGnssInject's control block to the epl frame (gnssGpuChain.hpp).
 *
 * GnssGpuRecordAssemble runs this transform per frame when it reads the tiles and the control
 * block itself (tiles_buf, ctl_buf). The epl frame lets the record assembler, combiner, record
 * schema and broker serve the N^2 path unchanged; the record count comes from the frame header,
 * never from hops_per_record.
 *
 * Inputs
 *  - the control block: cudaGnssInject's, the epl layout without corr: the frame's seq0/utc0,
 *    the per-(record, PRN) PrnCtl and the replica energies.
 *  - the tiles: cudaCorrelatorDual's gathered tiles, [Tc][n_gnss_chan][n_tile][16][16][2]
 *    int32, in cudaCorrelatorDual::build_tile_selection's order: per channel, the mixed tiles
 *    (synth tile rows x live tile columns, row-major, a column indexed by its position in the
 *    correlator's live_element_tiles).
 *
 * Scale. The pack quantises each replica lane to 4+4 bits with a per-lane scale s, so the
 * tile is V = s * corr. The quantiser holds M^2 nearly constant across lanes, so s scales as
 * 1/sqrt(E_R) and V/M^2 would weight the channel combine by the PFB response instead of by
 * SNR. cudaGnssInject has the pack take s for every record of the frame from the energy of
 * the slot's first running record, so assemble_epl recomputes s from those rows and emits
 * corr = V/s with the record's own E_R, the units the GPU despread reports. For the P_HEAD
 * lane the pack divides that energy by the record's m_head, not hops_per_record, so the s
 * recomputed here differs from the pack's.
 *
 * Cadence. cudaCorrelatorDual integrates sub_integration_ntime = hops_per_record, so Tc
 * equals the number of records and each tile slice maps 1:1 onto a record the injector
 * synthesised. Records then sit on the hops_per_record grid, which the combiner's per-record
 * derotation and the fleet DLL's exact-hop grouping rely on.
 *
 * Orientation. With the replica conjugated (`conjugate` on, the F-engine convention) the
 * mixed tile equals the despread's sum_t conj(D) conj(R) directly, not its
 * conjugate; the wrong orientation reads as noise at every code phase.
 *
 * Lanes. The injector packs lanes_per_slot lanes per PRN slot (FrameHdr::lanes_per_slot,
 * checked against the assembler's key every frame): four carry the E, P, L and P_HEAD replicas
 * and map 1:1 onto the record rows; two carry P and P_HEAD, and the E and L rows are the P row
 * rotated per channel by the kernel's own rotation (PrnCtl::rot): corr_E = corr_P e^{-i rot},
 * corr_L = corr_P e^{+i rot}, with the kernel's E and L energies (equal to P's on that path).
 * The epl frame has ROWS_PLAIN rows per PRN either way.
 */

#ifndef GNSS_EPL_ASSEMBLE_HPP
#define GNSS_EPL_ASSEMBLE_HPP

#include <cstddef> // for size_t
#include <cstdint> // for int32_t, uint8_t
#include <string>  // for string

namespace gnss_gpu {

/// cudaGnssInject's control block: the epl layout without corr.
struct CtlView {
    const uint8_t* ptr;
};

/// The gathered mixed tiles, [Tc][channel][n_tile][16][16][2] int32. The tiles are compacted:
/// tile k of channel c lives at slice(r, c) + k*512, not at its full-triangle offset.
struct TilesView {
    const int32_t* ptr;
    size_t rec_stride; ///< int32 values from one record's tiles to the next
    int fg_offset;     ///< position of channel 0 in the gather's channel axis
    int n_chan;
    int n_tile; ///< mixed tiles per channel
    const int32_t* slice(int r, int c) const {
        return ptr + (size_t)r * rec_stride + (size_t)(fg_offset + c) * n_tile * 512;
    }
};

/**
 * @brief Write the epl frame for one control block and its tiles.
 *
 * The caller checks the control block's shape first: n_prn and lanes_per_slot as configured,
 * n_chan equal to tiles.n_chan, and n_rec at most MAX_REC.
 *
 * @param out_bytes at least frame_bytes(n_prn, n_chan, ROWS_PLAIN, n_live).
 * @param n_live    live antennas the tiles cover.
 * @param conj_mask bit c: chain channel c is a second-Nyquist-zone channel, whose tiles are the
 *                  conjugate of the tracker's sum (launch_pack44's conj_flip); conjugated here.
 * @return the active (record, PRN) job groups written; the header's n_jobs is that times
 *         ROWS_PLAIN.
 */
int assemble_epl(const CtlView& ctl, const TilesView& tiles, uint8_t* out, size_t out_bytes,
                 int n_prn, int lanes_per_slot, int num_elements, int n_live, int hops_per_record,
                 uint64_t conj_mask = 0);

/// The shape of one chain's epl transform: the tiles its gather emits and the control blocks its
/// injector writes.
struct EplShape {
    int num_elements; ///< antenna stations in the correlator
    int num_synth;
    int n_live; ///< live antennas the tiles cover
    int n_chan;
    int n_prn;
    int lanes_per_slot;
    int hops_per_record;
    int n_rec; ///< records per frame
    /// The tiles' channel axis when it holds a GPU half's rows (gnssGpuRows.hpp), and this
    /// chain's first channel on it; 0 and 0 when the tiles are the chain's own.
    int fg_total = 0;
    int fg_offset = 0;
    /// Bit c: chain channel c is a second-Nyquist-zone channel (a channel id above fft_len / 2,
    /// real input): assemble_epl conjugates its tiles. Set by the owner from the channel ids.
    uint64_t conj_mask = 0;

    /// Mixed tiles per channel, as cudaCorrelatorDual::build_tile_selection gathers them.
    int n_tile() const;
    /// FATAL, naming @p who, unless the injector can pack this shape and @p tiles_frame_size is
    /// the size of a tiles frame of it (of fg_total channels when set).
    void check(const std::string& who, size_t tiles_frame_size) const;
    /// FATAL, naming @p who, unless the control block @p ctl has this shape; then assemble_epl()
    /// from it and @p tiles into @p out. Returns assemble_epl()'s job groups.
    int assemble(const std::string& who, const uint8_t* ctl, const int32_t* tiles, uint8_t* out,
                 size_t out_bytes) const;
};

} // namespace gnss_gpu

#endif // GNSS_EPL_ASSEMBLE_HPP
