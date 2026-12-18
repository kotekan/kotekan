#include "GnssChanMetadata.hpp"

#include "factory.hpp" // for REGISTER_TYPE_WITH_FACTORY

#include <algorithm> // for min
#include <cstring>   // for memcpy

REGISTER_TYPE_WITH_FACTORY(metadataObject, GnssChanMetadata);

void GnssChanMetadata::deepCopy(std::shared_ptr<const metadataObject> other) {
    auto o = std::dynamic_pointer_cast<const GnssChanMetadata>(other);
    if (o) {
        sample_seq = o->sample_seq;
        freq_ids = o->freq_ids;
    }
}

namespace {
constexpr uint32_t NAMED = 1u << 31; ///< the word names the channels
constexpr int COMB_STEP = 16;        ///< freq_id step between one comb's channels
constexpr int MASK_BITS = 18;        ///< comb places the mask covers
constexpr int FIRST_MAX = 1 << 13;   ///< freq_ids below this fit (CHORD: < 8192)

/// The word naming @p f: bit 31 set, f[0] in bits 18-30, and bit k for f[0] + 16 k in f. 0 (the
/// channels are unnamed) when f does not fit.
uint32_t name_word(const std::vector<int>& f) {
    if (f.empty() || f[0] < 0 || f[0] >= FIRST_MAX)
        return 0;
    uint32_t mask = 0;
    int last = -1;
    for (int v : f) {
        const int k = (v - f[0]) / COMB_STEP;
        if (v <= last || (v - f[0]) % COMB_STEP || k >= MASK_BITS)
            return 0;
        mask |= 1u << k;
        last = v;
    }
    return NAMED | ((uint32_t)f[0] << MASK_BITS) | mask;
}
} // namespace

bool gnss_chan_nameable(const std::vector<int>& freq_ids) {
    return name_word(freq_ids) != 0;
}

// Wire format: [int64 sample_seq][uint32 names]. names is 0 when the channels are unnamed (the
// value older senders write), else name_word's. The 12-byte layout is what bufferSend/bufferRecv
// peers and the cube archive's raw files expect.
size_t GnssChanMetadata::get_serialized_size() {
    return sizeof(int64_t) + sizeof(uint32_t);
}

size_t GnssChanMetadata::serialize(char* bytes) {
    std::memcpy(bytes, &sample_seq, sizeof(int64_t));
    const uint32_t names = name_word(freq_ids);
    std::memcpy(bytes + sizeof(int64_t), &names, sizeof(uint32_t));
    return get_serialized_size();
}

size_t GnssChanMetadata::set_from_bytes(const char* bytes, size_t length) {
    std::memcpy(&sample_seq, bytes, sizeof(int64_t));
    freq_ids.clear();
    uint32_t names = 0;
    if (length >= get_serialized_size())
        std::memcpy(&names, bytes + sizeof(int64_t), sizeof(uint32_t));
    if (names & NAMED) {
        const int first = (int)((names & ~NAMED) >> MASK_BITS);
        for (int k = 0; k < MASK_BITS; ++k)
            if (names & (1u << k))
                freq_ids.push_back(first + COMB_STEP * k);
    }
    return std::min(get_serialized_size(), length);
}

nlohmann::json GnssChanMetadata::to_json() {
    return {{"sample_seq", sample_seq}, {"freq_ids", freq_ids}};
}
