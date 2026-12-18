#include "chordMetadata.hpp"

#include "factory.hpp" // for REGISTER_TYPE_WITH_FACTORY

#include <algorithm>   // for copy_n, max
#include <array>       // for array
#include <cstring>     // for memset
#include <json.hpp>    // for operator==, json
#include <stdexcept>   // for runtime_error
#include <type_traits> // for is_pod_v

REGISTER_TYPE_WITH_FACTORY(metadataObject, chordMetadata);

chordMetadata::chordMetadata() {}

bool chordMetadata::operator==(const chordMetadata& other) const {
    if (this == &other)
        return true;

    std::scoped_lock<std::mutex, std::mutex> guard(this->lock, other.lock);

    return metadata == other.metadata;
}

void chordMetadata::deepCopy(std::shared_ptr<const metadataObject> other) {
    auto chord_other = std::dynamic_pointer_cast<const chordMetadata>(other);
    assert(chord_other);

    if (this == chord_other.get())
        return;

    // order locks so that there is no race condition if two chordMetadata a and
    // b are deepCopy'ed into each other a the same time
    std::scoped_lock<std::mutex, std::mutex> guard(this->lock, chord_other->lock);
    // This copies the base class too, so `this` adopts the other object's metadata
    // pool. That is load-bearing rather than accidental: parent_pool doubles as the
    // type tag that metadata_is_chord() reads, and cudaCopyFromRingbuffer,
    // cudaCopyToRingbuffer and cudaCopyNToRingbuffer deliberately create detached
    // copies with make_shared<chordMetadata>(). Those have no pool of their own, so
    // without inheriting one here they trip metadata_is_chord()'s assert(pool).
    *this = *chord_other;
}

struct chordMetadataFormat {
    int32_t max_freq;
    int32_t max_stream_ids;
    int32_t max_rfi_thresholds;

    int32_t frame_counter;
    // The beam of a frame that holds one, plus 1; 0 when unset.
    int32_t beam_id_plus_one;
    int64_t fpga_seq_num;

    // Time sampling -- the factor by which the time samples have been
    // downsampled relative to FPGA samples.
    int64_t time_downsampling_fpga;

    // Per-frequency arrays. Each array is either unset or has `nfreq` entries,
    // and `nfreq` is at least 1 whenever any of them is set. An array is unset
    // when its first element holds the invalid value noted below, which is
    // unambiguous exactly because a set array is never empty.
    int32_t nfreq;

    // frequencies -- integer (0-CHORD_META_MAX_FREQ-1) identifier for FPGA coarse frequencies;
    // unset when coarse_freq[0] == CHORD_META_COARSE_FREQ_UNSET, an invalid frequency index
    int32_t coarse_freq[CHORD_META_MAX_FREQ];

    // the upchannelization factor that each frequency has gone through (1 for =
    // FPGA); unset when freq_upchan_factor[0] == 0, an invalid factor
    int32_t freq_upchan_factor[CHORD_META_MAX_FREQ];

    // the upchannelization index for each frequency (0 ... freq_upchan_factor -
    // 1); unset when freq_upchan_index[0] == -1, an invalid index
    int32_t freq_upchan_index[CHORD_META_MAX_FREQ];

    // Stream IDs. `num_stream_ids` is -1 when unset.
    int32_t num_stream_ids;
    uint32_t stream_ids[CHORD_META_MAX_STREAM_IDS];

    // Second stage (whole GPU frame) RFI excision.
    // `rfi_frame_excision_enabled` is -1 when unset, 0 or 1 otherwise.
    // `num_rfi_frame_excision_thresholds` is -1 when unset.
    int32_t rfi_frame_excision_enabled;
    int32_t num_rfi_frame_excision_thresholds;
    float rfi_frame_excision_thresholds[MAX_NUM_RFI_THRESHOLDS][2];

    int32_t rfi_flagged_samples;
    int32_t lost_timesamples;

    int32_t have_beam_coord;
    chordMetadata::beamCoord beam_coord;
    static_assert(std::is_pod_v<chordMetadata::beamCoord> == true,
                  "beamCoord contains C++ only data");

    stream_t stream_id;
    static_assert(std::is_pod_v<stream_t> == true, "stream_t contains C++ only data");

    // cannot use dset_id_t here since Hash is not a pod (has a constructor)
    char dataset_id[32];

    timeval first_packet_recv_time;
};

size_t chordMetadata::get_serialized_size() {
    return sizeof(chordMetadataFormat);
}

// Note: The pointers to chordMetadataFormat below must not be called `fmt`. That
// would hide the `fmt` namespace used here and by the logging macros.
//
// These two functions validate data that is exchanged with other kotekan
// instances (see bufferSend/bufferRecv), so they throw instead of calling
// FATAL_ERROR; the caller decides how bad a malformed frame is. This also matches
// from_json below.

size_t chordMetadata::set_from_bytes(const char* bytes, size_t length) {
    if (length < sizeof(chordMetadataFormat))
        throw std::runtime_error(
            fmt::format("Cannot deserialize chordMetadata: got {:d} bytes, need at least {:d}",
                        length, sizeof(chordMetadataFormat)));

    const chordMetadataFormat* fmt_data = reinterpret_cast<const chordMetadataFormat*>(bytes);

    // These describe the layout of the byte array, so they must be checked
    // before anything else is read from it.
    if (fmt_data->max_freq != CHORD_META_MAX_FREQ
        || fmt_data->max_stream_ids != CHORD_META_MAX_STREAM_IDS
        || fmt_data->max_rfi_thresholds != MAX_NUM_RFI_THRESHOLDS)
        throw std::runtime_error(fmt::format(
            "Cannot deserialize chordMetadata: the sender uses incompatible limits "
            "(max_freq={:d}, max_stream_ids={:d}, max_rfi_thresholds={:d}; expected {:d}, {:d}, "
            "{:d})",
            fmt_data->max_freq, fmt_data->max_stream_ids, fmt_data->max_rfi_thresholds,
            CHORD_META_MAX_FREQ, CHORD_META_MAX_STREAM_IDS, MAX_NUM_RFI_THRESHOLDS));

    if (fmt_data->nfreq < 0 || fmt_data->nfreq > CHORD_META_MAX_FREQ)
        throw std::runtime_error(
            fmt::format("Cannot deserialize chordMetadata: nfreq={:d} is not in [0, {:d}]",
                        fmt_data->nfreq, CHORD_META_MAX_FREQ));
    if (fmt_data->num_stream_ids < -1 || fmt_data->num_stream_ids > CHORD_META_MAX_STREAM_IDS)
        throw std::runtime_error(fmt::format(
            "Cannot deserialize chordMetadata: num_stream_ids={:d} is not in [-1, {:d}]",
            fmt_data->num_stream_ids, CHORD_META_MAX_STREAM_IDS));
    if (fmt_data->num_rfi_frame_excision_thresholds < -1
        || fmt_data->num_rfi_frame_excision_thresholds > MAX_NUM_RFI_THRESHOLDS)
        throw std::runtime_error(fmt::format(
            "Cannot deserialize chordMetadata: num_rfi_frame_excision_thresholds={:d} is "
            "not in [-1, {:d}]",
            fmt_data->num_rfi_frame_excision_thresholds, MAX_NUM_RFI_THRESHOLDS));

    if (fmt_data->frame_counter != -1)
        this->set_frame_counter(fmt_data->frame_counter);
    if (fmt_data->beam_id_plus_one != 0)
        this->set_beam_id(fmt_data->beam_id_plus_one - 1);
    if (fmt_data->fpga_seq_num != -1)
        this->set_fpga_seq_num(fmt_data->fpga_seq_num);
    if (fmt_data->time_downsampling_fpga != -1)
        this->set_time_downsampling_fpga(fmt_data->time_downsampling_fpga);

    const int nfreq = fmt_data->nfreq;
    if (fmt_data->coarse_freq[0] != CHORD_META_COARSE_FREQ_UNSET)
        this->set_coarse_freq(
            std::vector<int>(fmt_data->coarse_freq, fmt_data->coarse_freq + nfreq));
    if (fmt_data->freq_upchan_factor[0] != 0)
        this->set_freq_upchan_factor(
            std::vector<int>(fmt_data->freq_upchan_factor, fmt_data->freq_upchan_factor + nfreq));
    if (fmt_data->freq_upchan_index[0] != -1)
        this->set_freq_upchan_index(
            std::vector<int>(fmt_data->freq_upchan_index, fmt_data->freq_upchan_index + nfreq));

    if (fmt_data->num_stream_ids >= 0)
        this->set_stream_ids(std::vector<uint32_t>(
            fmt_data->stream_ids, fmt_data->stream_ids + fmt_data->num_stream_ids));

    if (fmt_data->rfi_frame_excision_enabled >= 0)
        this->set_rfi_frame_excision_enabled(fmt_data->rfi_frame_excision_enabled != 0);
    if (fmt_data->num_rfi_frame_excision_thresholds >= 0) {
        std::vector<std::array<float, 2>> thresholds;
        thresholds.reserve(fmt_data->num_rfi_frame_excision_thresholds);
        for (int i = 0; i < fmt_data->num_rfi_frame_excision_thresholds; ++i)
            thresholds.push_back({fmt_data->rfi_frame_excision_thresholds[i][0],
                                  fmt_data->rfi_frame_excision_thresholds[i][1]});
        this->set_rfi_frame_excision_thresholds(thresholds);
    }

    if (fmt_data->rfi_flagged_samples != -1)
        this->set_rfi_flagged_samples(fmt_data->rfi_flagged_samples);
    if (fmt_data->lost_timesamples != -1)
        this->set_lost_timesamples(fmt_data->lost_timesamples);

    if (fmt_data->stream_id.id != uint64_t(-1))
        this->set_stream_id(fmt_data->stream_id);
    if (fmt_data->dataset_id[0] != '\0')
        this->set_dataset_id(dset_id_t::from_string(
            std::string(fmt_data->dataset_id, sizeof(fmt_data->dataset_id))));

    if (fmt_data->have_beam_coord)
        this->set_beam_coord(fmt_data->beam_coord);

    if (fmt_data->first_packet_recv_time.tv_sec != 0) // sometime in 1970
        this->set_first_packet_recv_time(fmt_data->first_packet_recv_time);

    // TODO: this misses dish_positions etc
    return sizeof(chordMetadataFormat);
}

size_t chordMetadata::serialize(char* bytes) {
    chordMetadataFormat* fmt_data = reinterpret_cast<chordMetadataFormat*>(bytes);
    memset(fmt_data, 0, sizeof(chordMetadataFormat));

    fmt_data->max_freq = CHORD_META_MAX_FREQ;
    fmt_data->max_stream_ids = CHORD_META_MAX_STREAM_IDS;
    fmt_data->max_rfi_thresholds = MAX_NUM_RFI_THRESHOLDS;

    if (this->has_frame_counter())
        fmt_data->frame_counter = this->get_frame_counter();
    else
        fmt_data->frame_counter = -1;
    if (this->has_beam_id())
        fmt_data->beam_id_plus_one = this->get_beam_id() + 1;
    if (this->has_fpga_seq_num())
        fmt_data->fpga_seq_num = this->get_fpga_seq_num();
    else
        fmt_data->fpga_seq_num = -1;
    if (this->has_time_downsampling_fpga())
        fmt_data->time_downsampling_fpga = this->get_time_downsampling_fpga();
    else
        fmt_data->time_downsampling_fpga = -1;

    // The per-frequency arrays are optional, but they are never empty, so their
    // first element can encode "unset" (the struct was zeroed above, which is
    // already the sentinel for freq_upchan_factor). The byte format stores a
    // single length, so the arrays that are set must agree on it.
    const std::vector<int> coarse_freq =
        this->has_coarse_freq() ? this->get_coarse_freq() : std::vector<int>();
    const std::vector<int> freq_upchan_factor =
        this->has_freq_upchan_factor() ? this->get_freq_upchan_factor() : std::vector<int>();
    const std::vector<int> freq_upchan_index =
        this->has_freq_upchan_index() ? this->get_freq_upchan_index() : std::vector<int>();

    const std::size_t nfreq =
        std::max({coarse_freq.size(), freq_upchan_factor.size(), freq_upchan_index.size()});
    for (const std::vector<int>* const array :
         {&coarse_freq, &freq_upchan_factor, &freq_upchan_index})
        if (!array->empty() && array->size() != nfreq)
            throw std::runtime_error(fmt::format(
                "Cannot serialize chordMetadata: the per-frequency arrays have different "
                "lengths (coarse_freq={:d}, freq_upchan_factor={:d}, freq_upchan_index={:d}; "
                "0 means unset)",
                coarse_freq.size(), freq_upchan_factor.size(), freq_upchan_index.size()));
    if (nfreq > std::size_t(CHORD_META_MAX_FREQ))
        throw std::runtime_error(fmt::format(
            "Cannot serialize chordMetadata: nfreq={:d} exceeds CHORD_META_MAX_FREQ={:d}", nfreq,
            CHORD_META_MAX_FREQ));

    fmt_data->nfreq = int32_t(nfreq);
    if (coarse_freq.empty())
        fmt_data->coarse_freq[0] = CHORD_META_COARSE_FREQ_UNSET;
    else
        std::copy_n(coarse_freq.data(), nfreq, fmt_data->coarse_freq);
    if (!freq_upchan_factor.empty())
        std::copy_n(freq_upchan_factor.data(), nfreq, fmt_data->freq_upchan_factor);
    if (freq_upchan_index.empty())
        fmt_data->freq_upchan_index[0] = -1;
    else
        std::copy_n(freq_upchan_index.data(), nfreq, fmt_data->freq_upchan_index);

    if (this->has_stream_ids()) {
        const std::vector<uint32_t> stream_ids = this->get_stream_ids();
        if (stream_ids.size() > std::size_t(CHORD_META_MAX_STREAM_IDS))
            throw std::runtime_error(
                fmt::format("Cannot serialize chordMetadata: {:d} stream IDs exceed "
                            "CHORD_META_MAX_STREAM_IDS={:d}",
                            stream_ids.size(), CHORD_META_MAX_STREAM_IDS));
        fmt_data->num_stream_ids = int32_t(stream_ids.size());
        std::copy_n(stream_ids.data(), stream_ids.size(), fmt_data->stream_ids);
    } else {
        fmt_data->num_stream_ids = -1;
    }

    if (this->has_rfi_frame_excision_enabled())
        fmt_data->rfi_frame_excision_enabled = this->get_rfi_frame_excision_enabled() ? 1 : 0;
    else
        fmt_data->rfi_frame_excision_enabled = -1;
    if (this->has_rfi_frame_excision_thresholds()) {
        const std::vector<std::array<float, 2>> thresholds =
            this->get_rfi_frame_excision_thresholds();
        if (thresholds.size() > std::size_t(MAX_NUM_RFI_THRESHOLDS))
            throw std::runtime_error(
                fmt::format("Cannot serialize chordMetadata: {:d} RFI frame excision thresholds "
                            "exceed MAX_NUM_RFI_THRESHOLDS={:d}",
                            thresholds.size(), MAX_NUM_RFI_THRESHOLDS));
        fmt_data->num_rfi_frame_excision_thresholds = int32_t(thresholds.size());
        for (std::size_t i = 0; i < thresholds.size(); ++i) {
            fmt_data->rfi_frame_excision_thresholds[i][0] = thresholds[i][0];
            fmt_data->rfi_frame_excision_thresholds[i][1] = thresholds[i][1];
        }
    } else {
        fmt_data->num_rfi_frame_excision_thresholds = -1;
    }

    if (this->has_rfi_flagged_samples())
        fmt_data->rfi_flagged_samples = this->get_rfi_flagged_samples();
    else
        fmt_data->rfi_flagged_samples = -1;
    if (this->has_lost_timesamples())
        fmt_data->lost_timesamples = this->get_lost_timesamples();
    else
        fmt_data->lost_timesamples = -1;

    if (this->has_stream_id())
        fmt_data->stream_id = this->get_stream_id();
    else
        fmt_data->stream_id = stream_t{uint64_t(-1)};
    if (this->has_dataset_id()) {
        const std::string dataset_id_str = this->get_dataset_id().to_string();
        if (dataset_id_str.size() != sizeof(fmt_data->dataset_id))
            throw std::runtime_error(
                fmt::format("Cannot serialize chordMetadata: the stringified dataset id has {:d} "
                            "characters, expected {:d}",
                            dataset_id_str.size(), sizeof(fmt_data->dataset_id)));
        std::copy_n(dataset_id_str.data(), sizeof(fmt_data->dataset_id), fmt_data->dataset_id);
    }

    if (this->has_beam_coord()) {
        fmt_data->have_beam_coord = 1;
        fmt_data->beam_coord = this->get_beam_coord();
    }

    if (this->has_first_packet_recv_time())
        fmt_data->first_packet_recv_time = this->get_first_packet_recv_time();
    else
        fmt_data->first_packet_recv_time = timeval{0, 0}; // unix epoch, 1970

    // TODO: this misses dish_positions etc
    return sizeof(chordMetadataFormat);
}

namespace {

// The json key that records the serialization limit. Everything else in the json
// is a json metadata entry; from_json copies those verbatim so that newly added
// entries do not have to be listed anywhere.
constexpr const char* KEY_MAX_FREQ = "max_freq";

} // namespace

nlohmann::json chordMetadata::to_json() {
    nlohmann::json rtn = {};
    ::to_json(rtn, *this);
    return rtn;
}

void to_json(nlohmann::json& j, const chordMetadata& m) {
    assert(j.empty());

    // The json metadata is shared mutable state, so hold the lock for the whole function.
    std::lock_guard<std::mutex> guard(m.lock);

    j = m.metadata;

    j.emplace(KEY_MAX_FREQ, CHORD_META_MAX_FREQ);
    // TODO: this misses dish_positions etc
}

void from_json(const nlohmann::json& j, chordMetadata& m) {
    if (!j.is_object())
        throw std::runtime_error("Cannot deserialize chordMetadata: the json is not an object");

    std::lock_guard<std::mutex> guard(m.lock);
    if (!m.metadata.empty())
        throw std::runtime_error("Cannot deserialize chordMetadata: the target is not empty");

    if (j.at(KEY_MAX_FREQ) != CHORD_META_MAX_FREQ)
        throw std::runtime_error(
            "Cannot deserialize chordMetadata: the json was written with incompatible limits");

    for (const auto& item : j.items())
        if (item.key() != KEY_MAX_FREQ)
            m.metadata[item.key()] = item.value();
    // TODO: this misses dish_positions etc
}


bool metadata_is_chord(Buffer* buf, int) {
    return buf && buf->metadata_pool && (buf->metadata_pool->type_name == "chordMetadata");
}

bool metadata_is_chord(const std::shared_ptr<metadataObject>& mc) {
    if (!mc)
        return false;
    std::shared_ptr<metadataPool> pool = mc->parent_pool.lock();
    assert(pool);
    return (pool->type_name == "chordMetadata");
}

bool metadata_is_chord(const std::shared_ptr<const metadataObject>& mc) {
    if (!mc)
        return false;
    std::shared_ptr<metadataPool> pool = mc->parent_pool.lock();
    assert(pool);
    return (pool->type_name == "chordMetadata");
}

std::shared_ptr<chordMetadata> get_chord_metadata(const std::shared_ptr<metadataObject>& mc) {
    if (!mc)
        return std::shared_ptr<chordMetadata>();
    if (!metadata_is_chord(mc)) {
        std::shared_ptr<metadataPool> pool = mc->parent_pool.lock();
        WARN_NON_OO("Expected metadata to be type \"chordMetadata\", got \"{:s}\".",
                    pool->type_name);
        return std::shared_ptr<chordMetadata>();
    }
    return std::static_pointer_cast<chordMetadata>(mc);
}

std::shared_ptr<const chordMetadata>
get_chord_metadata(const std::shared_ptr<const metadataObject>& mc) {
    if (!mc)
        return std::shared_ptr<const chordMetadata>();
    if (!metadata_is_chord(mc)) {
        std::shared_ptr<const metadataPool> pool = mc->parent_pool.lock();
        WARN_NON_OO("Expected metadata to be type \"chordMetadata\", got \"{:s}\".",
                    pool->type_name);
        return std::shared_ptr<const chordMetadata>();
    }
    return std::static_pointer_cast<const chordMetadata>(mc);
}

std::shared_ptr<chordMetadata> get_chord_metadata(Buffer* buf, int frame_id) {
    if (!buf || frame_id < 0 || frame_id >= (int)buf->metadata.size())
        return std::shared_ptr<chordMetadata>();
    std::shared_ptr<metadataObject> meta = buf->metadata.at(frame_id);
    return get_chord_metadata(meta);
}
