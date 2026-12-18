#ifndef GNSS_GPU_RECORD_ASSEMBLE_HPP
#define GNSS_GPU_RECORD_ASSEMBLE_HPP

#include "Config.hpp"
#include "Stage.hpp"
#include "buffer.hpp"
#include "bufferContainer.hpp"
#include "gnssCombPlan.hpp"
#include "gnssEplAssemble.hpp"
#include "gnssGpuRows.hpp"
#include "gnssHostRows.hpp"
#include "gnssRecRows.hpp"
#include "gnssRecordChain.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

/**
 * @class GnssGpuRecordAssemble
 * @brief Host tail of the GPU tracking chain: gnssGpuChain frames -> tracker records.
 *
 * Consumes the cudaProcess output (a control block and raw per-channel E/P/L correlations,
 * laid out in gnssGpuChain.hpp). For each PRN it sums the correlations over the PRN's covering
 * channel mask, integrates and applies the carrier-NCO phase (the phase state lives here; the
 * slope f_nco comes in the control block), and writes the gnssRecord.hpp record that the
 * combiner, broker and viewer read. Emits one out_buf frame per record, with the record's
 * start sample (wstart) in GnssChanMetadata::sample_seq. The assembly itself is a
 * gnss::RecordChain; this stage moves its frames. With a @c chains block it hosts one chain per
 * row (see gnss::host_rows), each with its own buffers and thread, under the REST paths, buffer
 * client names, metric labels and board owners of the one-row stage `<key>_n2assemble` it
 * replaces, and serves the rows at `<unique_name>/chains` and, when it knows every row's broker
 * chain, their verbs by chain at `<unique_name>/<verb>` (gnss::rest_register_rows). With
 * @c workers its rows run on
 * pinned threads instead, each running its rows in order every frame and reading their inputs
 * as one consumer, `<unique_name>/w<k>`: a frame of tiles_buf and ctl_buf that several rows
 * read is released once every worker has assembled its rows' frames from it.
 *
 * With an out_buf on the host block every row writes its records into that one buffer, a GPU
 * half's record buffer: each frame holds one record of every row, its block at the row's
 * @c rec_row, after a directory of the rows and their records' wstart (gnss::RecDir), in place
 * of the frame metadata. Each worker is a producer of the buffer, and marks a frame full once
 * its last row has written its record there, so a frame is full once every row has. Every row
 * must write the same records per frame.
 *
 * A row reads its gnssGpuChain frames from @c in_buf, or, with @c tiles_buf and @c ctl_buf,
 * assembles each one itself from the tiles and the control block into its own frame
 * (gnssEplAssemble.hpp), and releases both before its first record.
 *
 * A row with @c band_freq_ids plans its channels from the first tiles frame's coarse_freq
 * (gnss::plan_real_comb): those of its band the comb carries, at most @c max_chan, in the order of
 * their frame channels, the
 * first channels of its slice of the tiles and of its control block. A later frame on other
 * channels is FATAL. A row whose band misses the comb reads no block and writes empty records
 * (gnss::RecDir) into a GPU half's record buffer, or nothing into its own out_buf. GET
 * <unique_name>/comb replies with each band row's channels (gnss::comb_reply).
 *
 * @conf in_buf   gnssGpuChain frames from the cudaProcess chain
 * @conf tiles_buf, ctl_buf  instead of in_buf: the N^2 tiles and cudaGnssInject's control
 *                blocks, with num_elements, num_synth, lanes_per_slot and hops_per_record, and
 *                fft_len, the hop length in samples. Each tiles frame must start on its control
 *                block's seq0.
 * @conf gnss_row, fg_total  with tiles_buf and ctl_buf, when they are a GPU half's shared
 *                arrays: the row's gnss_rows entry (gnssGpuRows.hpp) and the tiles' channel
 *                count. The row reads its channels at fg_offset and its control block at
 *                ctl_offset, and FATALs unless that block carries its row tag.
 * @conf out_buf  tracker records: n_prn * record_stride floats, plus the per-channel block
 *                with chan_export. On the host block: every row's, a GPU half's record buffer.
 * @conf rec_row  with an out_buf on the host block, each row's: its block in each frame,
 *                {chain_id, n_prn, n_chan, offset, bytes} (gnss::RecRow), n_chan its comb
 *                columns. chain_id is its gnss_row's when it has one.
 * @conf chain    String (optional, a row's). Its broker chain, for a row without gnss_row,
 *                whose chain it must otherwise be.
 * @conf channel_ids  Int list. The freq_id of each channel the frames carry, in their order.
 * @conf band_freq_ids  Int list, with tiles_buf: the chain's whole band. With it, channel_ids is
 *                ignored.
 * @conf max_chan Int (default gnss::comb_max_chan of the band). With band_freq_ids, the most
 *                channels a comb carries: the rows of the control block, tiles and record.
 * @conf prns     initial slot -> PRN map; its length must equal the frame's n_prn
 * @conf sample_rate  rate of the wstart sample counter, Hz
 * @conf record_cp_mod_chips  Float (default 0 = off). Reduce record slot 2 (the code-phase
 *                argument, float32) mod this many chips: the primary code length on a chain
 *                whose baked code is long enough to cost float32 precision (GLO_L2OC_P_OC).
 * @conf elem_proj_sys  String (default "G"). The constellation letter of the chain's PRNs
 *                (G, E, C or R), which names its satellites in the bright-satellite projection.
 * @conf chains   Map (optional). One row per entry; each sets ROW_KEYS itself, alone sets
 *                ROW_ONLY_KEYS, and reads every other key from this block.
 * @conf workers  List (optional, with chains). Worker k, `{rows: [row keys], cpu_affinity:
 *                [cores]}`, runs its rows in that order on one thread bound to its cores, named
 *                for its row if it has one. Every row is in exactly one worker. Rows of one
 *                worker share tiles_buf and ctl_buf both or neither, and never in_buf. They also
 *                share the thread: a row waiting on a full out_buf holds the next one, so they
 *                must not feed one consumer that reads them in lockstep, and on a busy core
 *                they get one thread's share of it. Rows of one worker writing a GPU half's
 *                record buffer hold each frame from the first row's record to the last row's,
 *                so they must write fewer records per frame than it has frames.
 */
class GnssGpuRecordAssemble : public kotekan::Stage {
public:
    /// @p clock_s is the chain's clock (gnss::RecordChain); tests pass their own.
    GnssGpuRecordAssemble(kotekan::Config& config, const std::string& unique_name,
                          kotekan::bufferContainer& buffer_container,
                          double (*clock_s)() = gnss::steady_now_s);
    ~GnssGpuRecordAssemble() override;
    void main_thread() override;

    /// Row @p row's own gnssGpuChain frame when it reads tiles_buf and ctl_buf, else null. Stable
    /// only while the row's worker waits for input.
    uint8_t* epl_frame(size_t row) {
        return _rows[row].epl.get();
    }
    /// Records row @p row has written into out_buf; a test reads it to wait for the row's frame.
    uint64_t records_done(size_t row) const {
        return _rows[row].records_done.load();
    }

    /// Keys each row of a @c chains block must set itself.
    static const std::vector<std::string> ROW_KEYS;
    /// Keys only a row of a @c chains block may set.
    static const std::vector<std::string> ROW_ONLY_KEYS;

private:
    struct Row {
        Row(kotekan::Config& config, const gnss::HostRow& row, double (*clock_s)());
        Buffer* in_buf = nullptr;
        int in_id = 0;
        /// With tiles_buf and ctl_buf: their shape, and the frame assembled from them.
        Buffer* tiles_buf = nullptr;
        Buffer* ctl_buf = nullptr;
        int tiles_id = 0, ctl_id = 0;
        /// Its frame holds the next tiles and control-block frames, assembled by its worker with
        /// an earlier row's, and its records are not yet run.
        bool assembled = false;
        /// With band_freq_ids: the frames' channels it planned from, and whether the comb
        /// carries none of its band, when it writes empty records.
        gnss::CombWatch watch;
        gnss::ChainComb comb;
        /// Its gnss_row; a band row's channels set when planned.
        gnss_gpu::GpuRow gpu;
        /// The chain's name in GET /comb.
        std::string chain_name;
        bool idle = false;
        /// An empty record's frame start (sample).
        int64_t idle_seq0 = 0;
        bool real_input = true;
        gnss_gpu::EplShape epl_shape{};
        /// With gnss_row: the block's offset in ctl_buf and the row tag it must carry; else
        /// 0, the tag of a chain's own control block.
        size_t ctl_offset = 0;
        int64_t tag = 0;
        int64_t fft_len = 0;
        std::unique_ptr<uint8_t[]> epl;
        size_t epl_bytes = 0;
        Buffer* out_buf = nullptr;
        int out_id = 0;
        /// Its name as a producer of out_buf: its own, or its worker's for a GPU half's record
        /// buffer, where only its worker's last row marks the frames full.
        std::string producer;
        bool marks = true;
        /// With a GPU half's record buffer: its block's offset, its row of the directory, and
        /// whether its worker runs other rows.
        size_t rec_offset = 0, rec_bytes = 0, dir_row = 0;
        bool shares_worker = false;
        std::atomic<uint64_t> records_done{0};
        /// Push leg: each completed window is pushed to cube_buf with its address (chain, window
        /// index, wstart). It never blocks the tracker: if the next frame is not empty (safe to
        /// test, as this row is the only producer) the window is dropped and counted in
        /// _cube_dropped, which every frame carries, so a gap in the window index without a rise
        /// in the count was not dropped here.
        Buffer* cube_out_buf = nullptr;
        int cube_out_id = 0;
        gnss::RecordChain chain;
    };
    const std::vector<gnss::HostRow> _host_rows;
    std::deque<Row> _rows;
    /// Its threads: each runs its rows in order every frame (gnss::host_workers).
    std::vector<gnss::HostWorker> _workers;
    /// The REST paths this host registered.
    std::vector<std::string> _rest_paths;
    /// With an out_buf on the host block: that buffer and its directory.
    Buffer* _rec_buf = nullptr;
    std::unique_ptr<gnss::RecDir> _rec_dir;
    /// With _rec_buf: the records per frame of the first row to run a frame, 0 before then.
    std::atomic<int> _rec_n_rec{0};

    /// The keys each row sets itself: ROW_KEYS, with rec_row for out_buf when the host block of
    /// @p unique_name sets it.
    static std::vector<std::string> row_keys(kotekan::Config& config,
                                             const std::string& unique_name);
    /// Register worker @p w as the consumer of its rows' input buffers, once each.
    void register_inputs(const gnss::HostWorker& w);
    void run_worker(size_t w);
    /// run_worker on a thread of its own, counted among the stage's threads.
    void run_pinned(size_t w);
    /// Run row @p row's records of its input frame @p in. Returns false when shutting down.
    bool run_records(size_t row, const uint8_t* in);
    /// As worker @p w, wait for the next tiles and control-block frames of its row at @p pos,
    /// assemble from them the frame of that row and of each later row of @p w that reads the
    /// same two buffers, and release both. Returns false when shutting down.
    bool assemble_frames(const gnss::HostWorker& w, size_t pos);
    /// Take @p row's slice of a GPU half's tiles and control block from its gnss_row.
    void read_gpu_row(kotekan::Config& config, const gnss::HostRow& hr, Row& row);
    /// Plan the channels of row @p row, which has a band, from the frames' @p coarse_freq, once.
    void plan_row(size_t row, const std::vector<int>& coarse_freq);
    /// GET <unique_name>/comb.
    void get_comb(kotekan::connectionInstance& conn);
    /// Guards each row's watch and comb, which GET /comb reads.
    std::mutex _comb_mtx;
    /// Pack row @p row's completed window into its cube_buf and mark it full, or count it
    /// dropped if the next frame is not empty.
    void emit_cube_window(size_t row);
};

#endif
