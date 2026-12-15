/*****************************************
@file
@brief Rephase N2 visibilities.
- N2FringeStop : public kotekan::Stage
*****************************************/
#ifndef N2_FRINGE_STOP_HPP
#define N2_FRINGE_STOP_HPP

#include "Config.hpp"
#include "Stage.hpp" // for Stage
#include "buffer.hpp"
#include "bufferContainer.hpp"
#include "geoUtil.hpp" // for vec3d_t

#include <stddef.h> // for size_t
#include <string>   // for string
#include <vector>   // for vector

/**
 * @class N2FringeStop
 * @brief Rephase N2 visibilities to the target Earth orientation.
 *
 * @buffer in_buf   N2 frame with FullUpperTri or DishInputs layout.
 * @buffer out_buf  N2 frame with the same descriptor as the input.
 *
 * @conf fringestop_mode  Int. Pass through visibilities (0), apply phases (1, default),
 *                        or output the phases alone (2).
 * @conf input_order  String. Defaults to CHORDBeamformer, required for DishInputs.
 *
 * @author  Tristan Pinsonneault-Marotte
 *
 */
class N2FringeStop : public kotekan::Stage {

public:
    /// Default constructor, loads config params.
    N2FringeStop(kotekan::Config& config, const std::string& unique_name,
                 kotekan::bufferContainer& buffer_container);

    /// Main loop for the stage
    void main_thread() override;

private:
    // Frame parameters
    size_t num_elements;

    // Whether to apply fringestopping phases.
    int fringestop_mode;

    int num_rot_target;
    double era_target_deg;
    double xp_target_as;
    double yp_target_as;
    std::vector<vec3d_t> feed_positions_m;
    std::vector<bool> fringestop_mask;

    // Buffers
    Buffer* in_buf;
    Buffer* out_buf;
};

#endif
