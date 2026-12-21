#ifndef TEST_LOST_SAMPLES_TO_PL_MASK_HPP
#define TEST_LOST_SAMPLES_TO_PL_MASK_HPP

#include "Config.hpp"          // for Config
#include "Stage.hpp"           // for Stage
#include "buffer.hpp"          // for Buffer
#include "bufferContainer.hpp" // for bufferContainer

#include <stdint.h> // for int32_t, uint32_t, uint8_t
#include <string>   // for string
#include <vector>   // for vector

/**
 * @brief Produces test data for lostSampleToPLMask.
 *
 * @par Buffers
 * @buffer pl_mask_buf Kotekan buffer for package loss mask
 *     @buffer_format [time / 2 % 64][dish / 8][polr][freq / 4][time / 2 / 64]
 *     @buffer_metadata chordMetadata
 * @buffer lost_samples_buf Array of flags which indicate if a sample in a given location is lost.
 *     Each buffer covers the same multiple of 4 frequencies, taken from the size of pl_mask_buf.
 *     @buffer_format Array of flags uint8_t flags which are either 0 (unset) or 1 (set)
 *     @buffer_metadata chordMetadata
 * @conf  num_polarizations         Number of polarizations present in data set.
 * @conf  num_dishes                Number of dishes present in data set.
 *
 * @author Roland Haas
 */
class testLostSamplesToPLMask : public kotekan::Stage {
public:
    /// Standard constructor
    testLostSamplesToPLMask(kotekan::Config& config, const std::string& unique_name,
                            kotekan::bufferContainer& buffer_container);

    /// Destructor
    ~testLostSamplesToPLMask();

    /// Main thead which zeros the data from the lost_samples_buf
    void main_thread() override;

private:
    /// The number of polarizations in data set
    const int num_polarizations;

    /// The number of dishes in data set
    const int num_dishes;

    /// The buffer with the package loss data
    Buffer* pl_mask_buf;

    /// The buffer with the array of flags indicating lost data.
    std::vector<Buffer*> lost_samples_bufs;

    /// The number of frequency bins of the mask each lost samples buffer covers
    int num_freq_bins_per_buf;
};

#endif /* TEST_LOST_SAMPLES_TO_PL_MASK_HPP */
