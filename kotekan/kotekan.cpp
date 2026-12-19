#include "Config.hpp"             // for Config
#include "StageFactory.hpp"       // for StageFactoryRegistry, StageMaker
#include "backtrace.hpp"          // for request_backtraces
#include "basebandApiManager.hpp" // for basebandApiManager
#include "errors.h"               // for ReturnCode, __enable_syslog, exit_kotekan, get_exit_...
#include "interfaceRegistry.hpp"  // for build_interfaces, canonical_json
#include "kotekanLogging.hpp"     // for logLevel, ERROR_NON_OO, INFO_NON_OO, FATAL_ERROR_NON_OO
#include "kotekanMode.hpp"        // for kotekanMode
#include "kotekanTrackers.hpp"    // for KotekanTrackers
#include "logBuffer.h"            // for get_log_buffer, log_buffer_on, set_log_buffer
#include "prometheusMetrics.hpp"  // for Metrics, Gauge
#include "restServer.hpp"         // for HTTP_RESPONSE, connectionInstance, restServer
#include "util.h"                 // for EVER
#include "version.h"              // for get_kotekan_version, get_cmake_build_options, get_git_...
#include "visUtil.hpp"            // for regex_split

#include "fmt.hpp"  // for compile_string_to_view, format, fmt
#include "json.hpp" // for basic_json, input_adapter, json

#include <algorithm>   // for max
#include <array>       // for array
#include <atomic>      // for atomic
#include <cassert>     // for assert
#include <chrono>      // for milliseconds
#include <csignal>     // for signal, size_t, SIGINT, SIGTERM, sig_atomic_t
#include <exception>   // for exception
#include <functional>  // for function
#include <getopt.h>    // for no_argument, required_argument, getopt_long, option
#include <iostream>    // for basic_ostream, operator<<, endl, cerr, cout
#include <iterator>    // for reverse_iterator
#include <locale>      // for locale
#include <map>         // for map, operator!=, _Rb_tree_iterator
#include <mutex>       // for mutex, lock_guard, unique_lock
#include <set>         // for set
#include <stdexcept>   // for runtime_error, out_of_range
#include <stdio.h>     // for printf, fprintf, fclose, stderr, fdopen, feof, fgets
#include <stdlib.h>    // for exit, free, WEXITSTATUS, WIFEXITED
#include <string.h>    // for strdup
#include <string>      // for basic_string, allocator, string, operator!=, char_traits
#include <strings.h>   // for strcasecmp
#include <sys/wait.h>  // for waitpid
#include <syslog.h>    // for closelog, openlog, LOG_CONS, LOG_LOCAL1, LOG_NDELAY
#include <thread>      // for sleep_for, thread
#include <type_traits> // for underlying_type_t
#include <unistd.h>    // for close, optarg, dup2, execvp, fork, pipe, sleep, STDOUT...
#include <utility>     // for pair
#include <vector>      // for vector
#ifdef WITH_HDF5
#include "hdf5.h" // IWYU pragma: keep, export
// IWYU pragma: no_include <H5PLpublic.h>
// IWYU pragma: no_include <H5public.h>
#endif


using std::string;
using json = nlohmann::json;
using namespace kotekan;

// Ensure HDF5 plugin path is available at runtime if we know a default.
#if defined(WITH_HDF5) && defined(DEFAULT_HDF5_PLUGIN_PATH)
static inline int ensure_hdf5_plugin() {
    if (sizeof(DEFAULT_HDF5_PLUGIN_PATH) > 1) {
        herr_t err = H5PLprepend(DEFAULT_HDF5_PLUGIN_PATH);
        if (err < 0)
            return -1;
    }
    return 0;
}
#else
static inline int ensure_hdf5_plugin() {
    return 0;
}
#endif

// Embedded script for converting the YAML config to json
// Copied from python/scripts/config_to_json.py
// TODO copy this in automatically at compile time.
const std::string yaml_to_json = R"(
import argparse
import errno
import json
import os
import subprocess
import sys

try:
    import yaml
except ImportError as err:
    sys.stderr.write(
        "Missing pyyaml, run: pip3 install -r python/requirements.txt\n"
        + "Error message: "
        + str(err)
        + "\n"
    )
    exit(-1)

# Setup arg parser
parser = argparse.ArgumentParser(description="Convert YAML or Jinja files into JSON")
parser.add_argument("name", help="Config file name", type=str)
parser.add_argument(
    "-d", "--dump", help="Dump the yaml, useful with .j2 files", action="store_true"
)
parser.add_argument(
    "-e", "--variables", help="Add extra jinja variables, JSON format", type=str
)
args = parser.parse_args()

options = args.variables

# Split the file name into the name, directory path, and extension
file_name_full = args.name
file_ext = os.path.splitext(file_name_full)[1]
directory, file_name = os.path.split(file_name_full)

# Treat all files as pure YAML, unless it is a ".j2" file, then run jinja.
if file_ext != ".j2":
    # Lint the YAML file, helpful for finding errors
    try:
        output = subprocess.Popen(
            [
                "yamllint",
                "-d",
                "{extends: relaxed, \
                                     rules: {line-length: disable, \
                                            commas: disable, \
                                            brackets: disable, \
                                            trailing-spaces: {level: warning}}}",
                file_name_full,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        response, stderr = output.communicate()
        if response != "":
            sys.stderr.write("yamllint warnings/errors for: ")
            sys.stderr.write(str(response))
    # TODO: change to checking for OSError subtypes when Python 2 support is removed
    except OSError as e:
        if e.errno == errno.ENOENT:
            sys.stderr.write("yamllint not installed, skipping pre-validation\n")
        else:
            sys.stderr.write("error with yamllint, skipping pre-validation\n")

    try:
        with open(file_name_full, "r") as stream:
            config_yaml = yaml.safe_load(stream)
    except IOError as err:
        sys.stderr.write("Error reading file " + file_name_full + ": " + str(err))
        sys.exit(-1)
    except yaml.YAMLError as err:
        sys.stderr.write("Error parsing yaml: \n" + str(err) + "\n")
        sys.exit(-1)

    if args.dump:
        sys.stderr.write(yaml.dump(config_yaml) + "\n")

    sys.stdout.write(json.dumps(config_yaml))

else:
    try:
        from jinja2 import FileSystemLoader, Environment, select_autoescape
        from jinja2 import TemplateNotFound
    except ImportError as err:
        sys.stderr.write(
            "Jinja2 required for '.j2' files, run pip3 install -r python/requirements.txt"
            + "\nError message: "
            + str(err)
            + "\n"
        )
        exit(-1)

    # Load the template
    env = Environment(
        loader=FileSystemLoader(directory), autoescape=select_autoescape()
    )
    try:
        template = env.get_template(file_name)
    except TemplateNotFound as err:
        sys.stderr.write("Could not open the file: " + file_name_full + "\n")
        exit(-1)

    # Parse the optional variables (if any)
    options_dict = {}
    if options:
        options_dict = json.loads(str(options))

    # Convert to yaml
    config_yaml_raw = template.render(options_dict)

    # Dump the rendered yaml file if requested
    if args.dump:
        sys.stderr.write(config_yaml_raw + "\n")

    # TODO Should we also lint the output of the template?
    try:
        config_yaml = yaml.safe_load(config_yaml_raw)
    except yaml.YAMLError as err:
        sys.stderr.write("Error parsing yaml: \n" + str(err) + "\n")
        sys.exit(-1)

    sys.stdout.write(json.dumps(config_yaml))
)";

// Long-only option values, past the range of any short option character.
enum : int {
    OPT_CHECK = 1000,
    OPT_DRY_RUN,
    OPT_IFACE,
};

kotekanMode* kotekan_mode = nullptr;
bool running = false;
// A start in progress on main's start_thread (from /start or -c): the stages
// are being built. /status reports it; /start and /stop are refused meanwhile.
bool starting = false;
std::mutex kotekan_state_lock;
std::atomic<std::sig_atomic_t> sig_value{0};
static_assert(decltype(sig_value)::is_always_lock_free, "signal handler requires lock-free stores");

void signal_handler(int signal) {
    sig_value = signal;
}

void print_help() {
    printf("usage: kotekan [opts]\n\n");
    printf("Options:\n");
    printf("    --config (-c) [file]           The local JSON config file to use.\n");
    printf("    --bind-address (-b) [ip[,ip...]:port]  The IPv4 address(es) and port to bind"
           " (default 0.0.0.0:12048)\n");
    printf("    --syslog (-s)                  Send a copy of the output to syslog.\n");
    printf("    --no-stderr (-n)               Disables output to std error if syslog (-s) is "
           "enabled.\n");
    printf("    --variables (-e) [json]        Add Jinja config variables in JSON format\n");
    printf("    --version (-v)                 Prints the kotekan version and build details.\n");
    printf("    --interfaces-json              Prints the interface documents and digests.\n");

    printf("    --print-json (-p)              Prints the json version of the config.\n");
    printf("    --print-yaml (-y)              Prints the yaml version of the config.\n\n");
    printf("Validation modes (require --config; neither binds the REST port nor runs\n");
    printf("the pipeline, and both exit non-zero if the config does not pass):\n");
    printf("    --check-config                 Static checks only: unknown stage types,\n");
    printf("                                   duplicate names, dangling metadata pools.\n");
    printf("                                   Constructs nothing -- safe to run next to a\n");
    printf("                                   live pipeline.\n");
    printf("    --dry-run                      Builds the full pipeline (every constructor,\n");
    printf("                                   every config key), fails on any buffer with\n");
    printf("                                   consumers but no producer, then tears down\n");
    printf("                                   without starting. Authoritative, but stage\n");
    printf("                                   constructors open devices (DPDK/CUDA) and\n");
    printf("                                   buffers claim hugepages -- only run this where\n");
    printf("                                   the node is free.\n\n");
    printf("If no options are given then kotekan runs in daemon mode and\n");
    printf("expects to get it configuration via the REST endpoint '/start'.\n");
    printf("In daemon mode output is only sent to syslog.\n\n");
}

void print_version() {
    printf("Kotekan version %s\n", get_kotekan_version());
    printf("Build branch: %s\n", get_git_branch());
    printf("Git commit hash: %s\n\n", get_git_commit_hash());
    printf("CMake build settings: \n%s\n", get_cmake_build_options());

    printf("Available kotekan stages:\n");
    std::map<std::string, StageMaker*> known_stages = StageFactoryRegistry::get_registered_stages();
    for (auto& stage_maker : known_stages) {
        if (stage_maker.first != known_stages.rbegin()->first) {
            printf("%s, ", stage_maker.first.c_str());
        } else {
            printf("%s\n\n", stage_maker.first.c_str());
        }
    }
}


std::vector<std::string> split_string(const std::string& s, const std::string& delimiter) {

    std::vector<std::string> tokens;

    size_t start = 0;

    while (start <= s.size()) {
        size_t end = s.find(delimiter, start);

        // If no match was found, then we should select to the end of the string
        if (end == std::string::npos)
            end = s.size();

        // If a match was found at the start then we shouldn't add anything
        if (end != start)
            tokens.push_back(s.substr(start, end - start));

        start = end + delimiter.size();
    }

    return tokens;
}

std::string trim(std::string& s) {
    s.erase(0, s.find_first_not_of(' '));
    s.erase(s.find_last_not_of(' ') + 1);
    return s;
}

json parse_cmake_options() {
    auto options = split_string(get_cmake_build_options(), "\n");

    json j;

    for (auto opt : options) {

        // Trim off the indent from any nested options
        if (opt[1] == '-') {
            opt = opt.substr(2, opt.size() - 2);
        }

        auto t = split_string(opt, ":");
        auto key = trim(t[0]);
        auto val = trim(t[1]);

        j[key] = val;
    }
    return j;
}

json get_json_version_info(const json& interfaces) {
    // Create version information
    json version_json;
    version_json["kotekan_version"] = get_kotekan_version();
    version_json["branch"] = get_git_branch();
    version_json["git_commit_hash"] = get_git_commit_hash();
    version_json["cmake_build_settings"] = parse_cmake_options();
    std::vector<std::string> available_stages;
    std::map<std::string, StageMaker*> known_stages = StageFactoryRegistry::get_registered_stages();
    for (auto& stage_maker : known_stages)
        available_stages.push_back(stage_maker.first);
    version_json["available_stages"] = available_stages;
    // Digests only: the documents are served at /interfaces/<name>.
    version_json["interfaces"] = interfaces;
    for (auto& entry : version_json["interfaces"])
        entry.erase("doc");
    return version_json;
}

void print_json_version() {
    std::cout << get_json_version_info(build_interfaces()).dump(2) << std::endl;
}

std::string exec(std::vector<std::string>& cmd) {
    // create a pipe for interprocess communication
    int pipefds[2];
    if (pipe(pipefds))
        throw std::runtime_error("Could not create a pipe");

    // fork
    pid_t pid = fork();
    if (pid < 0)
        throw std::runtime_error("Unable to fork!");

    if (pid == 0) {
        // In child process

        // close the output side of the pipe and redirect
        // stdout to the input side
        close(pipefds[0]);
        dup2(pipefds[1], STDOUT_FILENO);

        // Convert cmd to a C string array.  The C array has to be writeable,
        // so we need to strdup.
        char** args = new char*[cmd.size() + 1];
        size_t i;
        for (i = 0; i < cmd.size(); ++i) {
            args[i] = strdup(cmd[i].c_str());
        }
        args[i] = nullptr;

        // exec to subprocess.  On success, this does not return.
        execvp(args[0], args);

        // exec-ing failed
        ERROR_NON_OO("exec to {:s} failed!", cmd[0]);
        exit(1);

        // Child can't get here
    }
    // In parent process

    // close the input side of the pipe and open a stream for the
    // output side
    close(pipefds[1]);
    FILE* pipe = fdopen(pipefds[0], "r");
    if (!pipe)
        throw std::runtime_error("Could not create stream for exec pipe");

    // Read from the child until it exits
    std::array<char, 256> buffer;
    std::string result;
    try {
        while (!feof(pipe)) {
            if (fgets(buffer.data(), 256, pipe) != nullptr)
                result += buffer.data();
        }
    } catch (...) {
        fclose(pipe);
        throw std::runtime_error("Could not read from the exec pipe");
    }
    fclose(pipe);

    // Reap the child
    int exitcode;
    waitpid(pid, &exitcode, 0);

    if (!WIFEXITED(exitcode) || WEXITSTATUS(exitcode) != 0)
        return "";
    return result;
}

/**
 * @brief Maps a `log_level` string to its level, throwing on anything else.
 *
 * Split out so the static config check tests exactly what the runtime accepts: a second copy
 * of this list would be free to drift, and a validator that passes a config the runtime then
 * rejects is worse than no validator.
 */
logLevel parse_log_level(const std::string& s_log_level) {
    logLevel log_level;

    if (strcasecmp(s_log_level.c_str(), "off") == 0) {
        log_level = logLevel::OFF;
    } else if (strcasecmp(s_log_level.c_str(), "error") == 0) {
        log_level = logLevel::ERROR;
    } else if (strcasecmp(s_log_level.c_str(), "warn") == 0) {
        log_level = logLevel::WARN;
    } else if (strcasecmp(s_log_level.c_str(), "info") == 0) {
        log_level = logLevel::INFO;
    } else if (strcasecmp(s_log_level.c_str(), "debug") == 0) {
        log_level = logLevel::DEBUG;
    } else if (strcasecmp(s_log_level.c_str(), "debug2") == 0) {
        log_level = logLevel::DEBUG2;
    } else {
        throw std::runtime_error(
            fmt::format(fmt("The value given for log_level: '{:s}' is not valid! (It should be one "
                            "of 'off', 'error', 'warn', 'info', 'debug', 'debug2')"),
                        s_log_level));
    }

    return log_level;
}

void update_log_levels(Config& config) {
    // Adjust the log level
    const logLevel log_level = parse_log_level(config.get<std::string>("/", "log_level"));
    set_global_log_level(static_cast<std::underlying_type_t<logLevel>>(log_level));
}

/**
 * @brief Starts a new kotekan mode (config instance)
 *
 * @param config The config to generate the instance from
 * @param dump_config If set to true, then the config file is printed to stdout.
 */
void start_new_kotekan_mode(Config& config, bool dump_config) {

    if (dump_config)
        config.dump_config();

    // When enabled, record which config leaf items get read (and by which
    // path) so a usage summary can be logged at shutdown (see ~kotekanMode).
    // The level (bool or "info"/"warn"/"error"/"fatal_error") sets the report
    // severity; "fatal_error" fails kotekan if anything went unused. Turned on
    // here, before any values are read, so the summary is complete.
    if (config.exists("/", "log_config_usage"))
        config.set_usage_report_level(
            Config::parse_usage_report_level(config.get_value("/", "log_config_usage")));

    update_log_levels(config);
    set_log_buffer(config.get_default<bool>("/", "log_buffer", false));

    request_backtraces(config.get_default<std::vector<std::string>>("/", "trap_signals", {}));

    kotekan_mode = new kotekanMode(config);

    kotekan_mode->initalize_stages();
    kotekan_mode->start_stages();
}

/**
 * @brief Body of the start thread: builds and starts the pipeline from @c config.
 *
 * A config that fails to start is fatal, as it was when /start ran the start
 * itself: some stages cannot clean up after a failed build (ticket #464).
 * FATAL_ERROR throws, and the throw is caught here so that it cannot leave the
 * thread; main shuts down on the SIGTERM it raised, and stops and deletes the
 * half-built mode.
 */
void run_start(Config* config, bool dump_config) {
    try {
        start_new_kotekan_mode(*config, dump_config);
    } catch (const std::exception& ex) {
        try {
            FATAL_ERROR_NON_OO("Failed to start kotekan: {:s}", ex.what());
        } catch (const FatalError&) {
        }
        // Only after the raise, which sets sig_value: a /start that sees
        // starting cleared must also see sig_value, or it starts a second build.
        std::lock_guard<std::mutex> lock(kotekan_state_lock);
        starting = false;
        return;
    }
    std::lock_guard<std::mutex> lock(kotekan_state_lock);
    restServer::instance().release_new_endpoints();
    running = true;
    starting = false;
}

/**
 * @brief Starts the pipeline from @c config on @c start_thread and returns at once.
 *
 * The REST server has one thread. A start run on it, which takes seconds to a
 * minute for the DPDK, GPU and buffer setup, answered no other request
 * meanwhile. The endpoints the start registers answer 503 until it is done.
 * The caller holds kotekan_state_lock and has checked that nothing is running
 * or starting.
 */
void start_in_thread(std::thread& start_thread, Config& config, bool dump_config) {
    if (start_thread.joinable())
        start_thread.join();
    restServer::instance().hold_new_endpoints();
    try {
        start_thread = std::thread(run_start, &config, dump_config);
    } catch (...) {
        restServer::instance().release_new_endpoints();
        throw;
    }
    starting = true;
}

/// A stage/buffer/metadata-pool block found in the config tree.
struct config_block {
    std::string name; ///< The key the factories use to identify it.
    std::string type; ///< The `kotekan_stage`/`kotekan_buffer`/... type string.
    std::string path; ///< Full config path, for hierarchical lookups.
};

/**
 * @brief Recursively collects the stage, buffer and metadata-pool blocks.
 *
 * Mirrors the traversal in StageFactory/bufferFactory/metadataFactory: a block
 * is identified by its `kotekan_stage`, `kotekan_buffer` or
 * `kotekan_metadata_pool` key; any other object is a scope to descend into.
 * Note the factories key buffers and pools by their bare name but stages by
 * their full path, and that is reproduced here so duplicate detection matches
 * what the factories themselves would reject.
 */
void collect_config_blocks(const json& tree, const std::string& path,
                           std::vector<config_block>& stages, std::vector<config_block>& buffers,
                           std::vector<config_block>& pools) {
    for (json::const_iterator it = tree.begin(); it != tree.end(); ++it) {
        if (!it.value().is_object())
            continue;

        const std::string block_path = fmt::format(fmt("{:s}/{:s}"), path, it.key());

        const std::string stage_type = it.value().value("kotekan_stage", "none");
        if (stage_type != "none") {
            stages.push_back({block_path, stage_type, block_path});
            continue;
        }
        const std::string buffer_type = it.value().value("kotekan_buffer", "none");
        if (buffer_type != "none") {
            buffers.push_back({it.key(), buffer_type, block_path});
            continue;
        }
        const std::string pool_type = it.value().value("kotekan_metadata_pool", "none");
        if (pool_type != "none") {
            pools.push_back({it.key(), pool_type, block_path});
            continue;
        }

        collect_config_blocks(it.value(), block_path, stages, buffers, pools);
    }
}

/**
 * @brief Static config checks that construct nothing and touch no hardware.
 *
 * Safe to run alongside a live pipeline: nothing is allocated, no device is
 * opened, and the REST port is never bound. Catches the errors that are cheap
 * to catch statically -- unknown stage types, duplicate names, and dangling
 * metadata-pool references. Everything else (buffer wiring, per-stage required
 * config keys) is left to `--dry-run`, which finds them authoritatively by
 * actually building the pipeline.
 *
 * @param config The parsed config to check.
 * @return The number of problems found; 0 means the config passed.
 */
int validate_config_static(Config& config) {
    std::vector<config_block> stages, buffers, pools;
    collect_config_blocks(config.get_full_config_json(), "", stages, buffers, pools);

    int problems = 0;
    auto report = [&problems](const std::string& msg) {
        ERROR_NON_OO("config check: {:s}", msg);
        problems++;
    };

    // Every stage type must be one the binary actually knows how to build.
    const std::map<std::string, StageMaker*> known_stages =
        StageFactoryRegistry::get_registered_stages();
    for (const auto& stage : stages) {
        if (known_stages.find(stage.type) == known_stages.end())
            report(fmt::format(fmt("stage {:s} has unknown type '{:s}'"), stage.path, stage.type));
    }

    // Duplicate names are fatal in the factories; find them before they are. Buffers and
    // pools are keyed by bare name, so the same name in two scopes collides; stages are
    // keyed by full path, which a JSON tree cannot duplicate, so they are not checked.
    auto find_duplicates = [&report](const std::vector<config_block>& blocks, const char* what) {
        std::map<std::string, int> counts;
        for (const auto& block : blocks)
            counts[block.name]++;
        for (const auto& count : counts) {
            if (count.second > 1)
                report(fmt::format(fmt("{:s} '{:s}' is defined {:d} times"), what, count.first,
                                   count.second));
        }
    };
    find_duplicates(buffers, "buffer");
    find_duplicates(pools, "metadata pool");

    // A buffer's metadata_pool may be inherited from an enclosing scope, so ask
    // the config for it by path rather than reading the block's own json.
    std::set<std::string> pool_names;
    for (const auto& pool : pools)
        pool_names.insert(pool.name);
    for (const auto& buffer : buffers) {
        const std::string pool =
            config.get_default<std::string>(buffer.path, "metadata_pool", "none");
        if (pool != "none" && pool_names.count(pool) == 0)
            report(fmt::format(fmt("buffer '{:s}' requests metadata pool '{:s}', which is not "
                                   "defined"),
                               buffer.name, pool));
    }

    // The runtime and --dry-run both call update_log_levels() before anything else, so a
    // config without a usable root `log_level` fails there however well-formed the rest is.
    // Checked through the same parser rather than a second copy of the accepted values.
    try {
        parse_log_level(config.get<std::string>("/", "log_level"));
    } catch (const std::exception& ex) {
        report(fmt::format(fmt("root 'log_level': {:s}"), ex.what()));
    }
    if (config.exists("/", "log_buffer") && !config.get_value("/", "log_buffer").is_boolean())
        report("root 'log_buffer' must be a boolean");

    INFO_NON_OO("config check: {:d} stages, {:d} buffers, {:d} metadata pools", stages.size(),
                buffers.size(), pools.size());
    return problems;
}

/**
 * @brief Builds the whole pipeline, then tears it down without running it.
 *
 * This is the authoritative check -- it exercises every stage constructor and
 * allocates every buffer -- and that is exactly why it is NOT safe alongside a
 * live pipeline: stage constructors open devices (DPDK, CUDA) and buffers claim
 * hugepages. Run it only where the node is free.
 *
 * @param config The parsed config to build from.
 * @return 0 if the pipeline built and tore down cleanly, 1 otherwise.
 */
int run_dry_run(Config& config) {
    kotekanMode* mode = nullptr;
    try {
        // Inside the try: a config with no root `log_level` throws here, and a
        // validator must report that rather than terminate on it.
        update_log_levels(config);
        mode = new kotekanMode(config);
        mode->initalize_stages();
    } catch (const std::exception& ex) {
        ERROR_NON_OO("dry run: pipeline construction FAILED: {:s}", ex.what());
        delete mode;
        return 1;
    }

    // A stage blocks until its inputs arrive, so a buffer with consumers and no producer is
    // not an error at construction -- it is a pipeline that starts, looks healthy, and wedges
    // silently (e.g. a config that pruned the only producer of a mask another stage needs).
    // The graph is fully known here, so check it. The reverse case (a producer with no
    // consumer) is NOT an error: it is the normal way to disable an output leg.
    int stalled = 0;
    const json bufs = mode->get_buffer_json();
    for (auto it = bufs.begin(); it != bufs.end(); ++it) {
        const json& b = it.value();
        if (!b.is_object())
            continue;
        const bool has_prod =
            b.contains("producers") && b["producers"].is_object() && !b["producers"].empty();
        const bool has_cons =
            b.contains("consumers") && b["consumers"].is_object() && !b["consumers"].empty();
        if (has_prod || !has_cons)
            continue;
        std::string who;
        for (auto c = b["consumers"].begin(); c != b["consumers"].end(); ++c)
            who += (who.empty() ? "" : ", ") + c.key();
        ERROR_NON_OO("dry run: buffer '{:s}' has consumers ({:s}) but NO producer -- those "
                     "stages would block forever.",
                     it.key(), who);
        stalled++;
    }
    if (stalled > 0) {
        ERROR_NON_OO("dry run: {:d} buffer(s) would stall the pipeline.", stalled);
        delete mode;
        return 1;
    }

    INFO_NON_OO("dry run: pipeline constructed; tearing down without starting stages.");
    delete mode;
    INFO_NON_OO("dry run: teardown complete.");
    return 0;
}

int main(int argc, char** argv) {

    std::signal(SIGINT, signal_handler);
    std::signal(SIGTERM, signal_handler);

    // Set HDF5_PLUGIN_PATH if a default was detected at configure time.
    if (ensure_hdf5_plugin()) {
        std::cerr << "ERROR: Could not set HDF5 plugin path." << std::endl;
        return FATAL_ERROR;
    }

    try {
        std::locale::global(std::locale::classic());
    } catch (const std::exception& ex) {
        std::cerr << "Exception setting locale: " << ex.what() << std::endl;
    }

    char* config_file_name = (char*)"none";
    int log_options = LOG_CONS | LOG_PID | LOG_NDELAY;
    bool enable_stderr = true;
    bool dump_config = false;
    bool dump_yaml = false;
    bool check_config = false;
    bool dry_run = false;
    std::string bind_address = "0.0.0.0:12048";
    std::string jinja_variables = "";
    // We disable syslog to start.
    // If only --config is provided, then we only send messages to stderr
    // If --syslog is added, then output is to both syslog and stderr
    // If no options are given then stderr is disabled, and syslog is enabled.
    // The no options mode is the default daemon mode where it expects a remote config
    __enable_syslog = 0;

    for (;;) {
        static struct option long_options[] = {{"config", required_argument, nullptr, 'c'},
                                               {"bind-address", required_argument, nullptr, 'b'},
                                               {"help", no_argument, nullptr, 'h'},
                                               {"syslog", no_argument, nullptr, 's'},
                                               {"no-stderr", no_argument, nullptr, 'n'},
                                               {"variables", required_argument, nullptr, 'e'},
                                               {"version", no_argument, nullptr, 'v'},
                                               {"version-json", no_argument, nullptr, 'j'},
                                               {"print-json", no_argument, nullptr, 'p'},
                                               {"print-yaml", no_argument, nullptr, 'y'},
                                               {"check-config", no_argument, nullptr, OPT_CHECK},
                                               {"dry-run", no_argument, nullptr, OPT_DRY_RUN},
                                               {"interfaces-json", no_argument, nullptr, OPT_IFACE},
                                               {nullptr, 0, nullptr, 0}};

        int option_index = 0;

        int opt_val = getopt_long(argc, argv, "hc:b:sne:vjpy", long_options, &option_index);

        // End of args
        if (opt_val == -1) {
            break;
        }

        switch (opt_val) {
            case 'h':
                print_help();
                return 0;
                break;
            case 'c':
                config_file_name = strdup(optarg);
                break;
            case 'b':
                bind_address = string(optarg);
                break;
            case 's':
                __enable_syslog = 1;
                break;
            case 'n':
                enable_stderr = false;
                break;
            case 'e':
                jinja_variables = string(optarg);
                break;
            case 'v':
                print_version();
                return 0;
                break;
            case 'j':
                print_json_version();
                return 0;
                break;
            case 'y':
                dump_yaml = true;
                break;
            case 'p':
                dump_config = true;
                break;
            case OPT_CHECK:
                check_config = true;
                break;
            case OPT_DRY_RUN:
                dry_run = true;
                break;
            case OPT_IFACE:
                std::cout << canonical_json(build_interfaces()) << std::endl;
                return 0;
            default:
                printf("Invalid option, run with -h to see options");
                return -1;
                break;
        }
    }

    // The validation modes need a config file, and they have to say so on
    // stderr: the daemon-mode block right below switches logging to syslog
    // only, which would swallow the message and leave a bare exit status.
    if ((check_config || dry_run) && string(config_file_name) == "none") {
        fprintf(stderr, "--check-config/--dry-run require a config file (-c/--config).\n");
        return 1;
    }

    if (string(config_file_name) == "none") {
        __enable_syslog = 1;
        fprintf(stderr, "Kotekan running in daemon mode, output is to syslog only.\n");
        fprintf(stderr, "Configuration should be provided via the `/start` REST endpoint.\n");
    }

    if (string(config_file_name) != "none" && enable_stderr) {
        log_options |= LOG_PERROR;
    }

    if (__enable_syslog == 1) {
        openlog("kotekan", log_options, LOG_LOCAL1);
        if (!enable_stderr)
            fprintf(stderr, "Kotekan logging to syslog only!");
    }

    // Load configuration file.
    INFO_NON_OO("Kotekan version {:s} starting...", get_kotekan_version());

    Config config;
    // Local to main, not static: exit() from any thread runs the static
    // destructors, and destroying a joinable std::thread calls std::terminate.
    std::thread start_thread;

    restServer& rest_server = restServer::instance();
    // ipv4[,ipv4...]:port, e.g. 127.0.0.1,10.1.2.3:12048 to serve localhost and one interface
    const std::size_t colon = bind_address.rfind(':');
    if (colon == std::string::npos || colon == 0 || colon + 1 == bind_address.size()) {
        ERROR_NON_OO("The bind address {:s} is not valid, it should be in the form "
                     "ipv4[,ipv4...]:port",
                     bind_address.c_str());
        exit(-1);
    }
    const std::vector<std::string> bind_addresses = regex_split(bind_address.substr(0, colon), ",");
    // The port must be a whole number in 0..65535: stoi would accept "12048x" and wrap 70000.
    const std::string port_str = bind_address.substr(colon + 1);
    std::size_t parsed = 0;
    unsigned long port = 0;
    try {
        port = std::stoul(port_str, &parsed);
    } catch (const std::exception&) {
        parsed = 0;
    }
    if (parsed != port_str.size() || port > 65535) {
        ERROR_NON_OO("The bind port {:s} is not valid, it should be a number from 0 to 65535",
                     port_str.c_str());
        exit(-1);
    }
    const int bind_port = int(port);
    // The validation modes must never bind the REST port: the whole point is to
    // be runnable on a node that already has a kotekan instance on it.
    const bool validate_only = check_config || dry_run;
    if (!validate_only)
        rest_server.start(bind_addresses, bind_port);

    const bool start_from_file = string(config_file_name) != "none";
    if (start_from_file) {
        std::lock_guard<std::mutex> lock(kotekan_state_lock);
        INFO_NON_OO("Opening config file {:s}", config_file_name);

        // Create the command line, adding the yaml dump, and extra vars if needed
        std::vector<std::string> exec_command;
        exec_command.push_back("python3");
        exec_command.push_back("-c");
        exec_command.push_back(yaml_to_json);

        if (dump_yaml) {
            exec_command.push_back("-d");
        }
        if (jinja_variables != "") {
            exec_command.push_back("-e");
            exec_command.push_back(jinja_variables);
        }
        exec_command.push_back(config_file_name);

        std::string json_string = exec(exec_command);
        if (json_string == "") {
            ERROR_NON_OO("Unable to load config from {:s}", config_file_name);
            exit(-1);
        }
        json config_json = {};
        try {
            config_json = json::parse(json_string);
        } catch (const json::exception& exp) {
            ERROR_NON_OO("Unable to parse JSON");
            ERROR_NON_OO("Error {:s}", exp.what());
            exit(-1);
        }
        config.update_config(config_json);

        if (validate_only) {
            if (dump_config)
                config.dump_config();

            const char* what = dry_run ? "dry run" : "config check";
            int problems = 0;
            // A malformed config throws out of the checks themselves -- a
            // non-string `kotekan_stage`, a missing root `log_level`. A
            // validator has to report that as a failed config, not abort: the
            // half-written config is exactly the case it exists for.
            try {
                problems = validate_config_static(config);
                // Only attempt the build if the static checks passed -- building
                // on a config with an unknown stage type just reports the same
                // fault again, more expensively and with hardware side effects.
                if (dry_run && problems == 0)
                    problems += run_dry_run(config);
            } catch (const std::exception& ex) {
                fprintf(stderr, "%s: %s FAILED: %s\n", what, config_file_name, ex.what());
                free(config_file_name);
                return 1;
            }

            // The verdict goes to stdout/stderr directly, not through the log
            // level: `log_level: off` in the config under test must not be able
            // to suppress the answer the caller asked for.
            if (problems == 0)
                fprintf(stdout, "%s: %s PASSED.\n", what, config_file_name);
            else
                fprintf(stderr, "%s: %s FAILED with %d problem(s).\n", what, config_file_name,
                        problems);
            free(config_file_name);
            return problems == 0 ? 0 : 1;
        }

        free(config_file_name);
        config_file_name = nullptr;
    }

    // Keep /start from replacing the file config or holding the remaining
    // main endpoints while we register them.
    std::unique_lock<std::mutex> startup_lock(kotekan_state_lock);
    rest_server.register_post_callback("/start", [&](connectionInstance& conn, json& json_config) {
        std::lock_guard<std::mutex> lock(kotekan_state_lock);
        // sig_value: a failed start raised SIGTERM and main has not torn down
        // yet; a start now would outlive it.
        if (running || starting || sig_value != 0) {
            const char* state = running ? "running" : starting ? "starting" : "shutting down";
            WARN_NON_OO(
                "/start was called, but the system is already {:s}, ignoring start request.",
                state);
            conn.send_error(std::string("Already ") + state, HTTP_RESPONSE::REQUEST_FAILED);
            return;
        }

        config.update_config(json_config);
        // The start itself replies before the stages are built, so refuse here
        // what the static checks can find.
        int problems;
        try {
            problems = validate_config_static(config);
        } catch (const std::exception& ex) {
            conn.send_error(std::string("Config check failed: ") + ex.what(),
                            HTTP_RESPONSE::BAD_REQUEST);
            return;
        }
        if (problems != 0) {
            conn.send_error(
                fmt::format(fmt("Config check found {:d} problem(s); see the log"), problems),
                HTTP_RESPONSE::BAD_REQUEST);
            return;
        }
        INFO_NON_OO("Starting new kotekan mode using POSTed config.");
        start_in_thread(start_thread, config, dump_config);
        conn.send_empty_reply(HTTP_RESPONSE::OK);
    });

    rest_server.register_get_callback("/stop", [&](connectionInstance& conn) {
        std::lock_guard<std::mutex> lock(kotekan_state_lock);
        if (starting) {
            WARN_NON_OO("/stop called while a start is in progress, ignoring stop request.");
            conn.send_error("kotekan is starting; wait for it, or use /kill",
                            HTTP_RESPONSE::REQUEST_FAILED);
            return;
        }
        if (!running) {
            WARN_NON_OO("/stop called, but the system is already stopped, ignoring stop request.");
            conn.send_error("kotekan is already stopped", HTTP_RESPONSE::REQUEST_FAILED);
            return;
        }
        INFO_NON_OO("/stop endpoint called, shutting down current config.");
        assert(kotekan_mode != nullptr);
        kotekan_mode->stop_stages();
        // TODO should we have three states (running, shutting down, and stopped)?
        // This would prevent this function from blocking on join.
        kotekan_mode->join();
        delete kotekan_mode;
        kotekan_mode = nullptr;
        running = false;
        conn.send_empty_reply(HTTP_RESPONSE::OK);
    });

    rest_server.register_get_callback("/kill", [&](connectionInstance& conn) {
        ERROR_NON_OO(
            "/kill endpoint called, raising SIGTERM to shutdown the kotekan system process.");
        kotekan::kotekanLogging::set_error_message("/kill endpoint called.");
        exit_kotekan(ReturnCode::CLEAN_EXIT);
        conn.send_empty_reply(HTTP_RESPONSE::OK);
    });

    rest_server.register_get_callback("/status", [&](connectionInstance& conn) {
        std::lock_guard<std::mutex> lock(kotekan_state_lock);
        json reply;
        reply["running"] = running;
        reply["starting"] = starting;
        conn.send_json_reply(reply);
    });

    json interfaces = build_interfaces();
    json version_json = get_json_version_info(interfaces);

    rest_server.register_get_callback(
        "/version", [&](connectionInstance& conn) { conn.send_json_reply(version_json); });

    // The canonical bytes go out as they are; send_json_reply would dump them again.
    for (auto& it : interfaces.items()) {
        const json& entry = it.value();
        if (entry.contains("error"))
            WARN_NON_OO("interface {:s}: {:s}", it.key(), entry.at("error").get<std::string>());
        std::string body = canonical_json(entry.contains("doc") ? entry.at("doc") : entry);
        rest_server.register_get_callback(
            "/interfaces/" + it.key(),
            [body](connectionInstance& conn) { conn.send_text_reply(body, "application/json"); });
    }

    rest_server.register_get_callback("/logs", [&](connectionInstance& conn) {
        if (!log_buffer_on()) {
            conn.send_error("Log buffer is off; set log_buffer: true in the config",
                            HTTP_RESPONSE::NOT_FOUND);
            return;
        }
        // Replace bytes that are not UTF-8, rather than throw: a log line may hold any bytes.
        conn.send_text_reply(get_log_buffer().dump(0, ' ', false, json::error_handler_t::replace),
                             "application/json");
    });

    auto& metrics = prometheus::Metrics::instance();
    metrics.register_with_server(&rest_server);
    auto& kotekan_running_metric = metrics.add_gauge("kotekan_running", "main");
    kotekan_running_metric.set(running);

    basebandApiManager& baseband = basebandApiManager::instance();
    baseband.register_with_server(&rest_server, [] {
        // The REST thread also handles /start and /stop, so the telescope
        // cannot be replaced during a trigger once we see running.
        std::lock_guard<std::mutex> lock(kotekan_state_lock);
        return running;
    });

    if (start_from_file)
        start_in_thread(start_thread, config, dump_config);
    startup_lock.unlock();

    for (EVER) {
        // A stage stops kotekan by raising SIGTERM on its own thread, which does not wake
        // this thread, so check often.
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        // Update running state
        {
            std::lock_guard<std::mutex> lock(kotekan_state_lock);
            kotekan_running_metric.set(running);
        }

        if (sig_value == SIGINT || sig_value == SIGTERM) {
            INFO_NON_OO("Got SIGINT or SIGTERM, shutting down kotekan...");
            // Quiesce the REST server before destructing the stages: this
            // teardown runs on the main thread while the server thread may
            // still be handling a request that captured a stage's `this`
            // (e.g. a monitor polling a stage's get_status endpoint), which
            // would use-after-free once the stage is deleted below. Must
            // happen before kotekan_state_lock is taken: the /start, /stop
            // and /status handlers block on that lock, so draining while
            // holding it would deadlock against any such handler in flight.
            rest_server.stop_processing();
            // A start still building the stages finishes, or fails, first:
            // stop_stages would run on a half-built mode otherwise. Not under
            // the lock, which run_start takes when it is done.
            if (start_thread.joinable())
                start_thread.join();
            std::lock_guard<std::mutex> lock(kotekan_state_lock);
            if (kotekan_mode != nullptr) {
                INFO_NON_OO("Attempting to stop and join kotekan_stages...");
                kotekan_mode->stop_stages();
                kotekan_mode->join();
                if (kotekanLogging::get_error_message() != "not set") {
                    KotekanTrackers::instance().dump_trackers();
                }
                delete kotekan_mode;
            }
            break;
        }
    }

    enum ReturnCode exit_code = get_exit_code();

    INFO_NON_OO("kotekan shutdown with status: {:s}", get_exit_code_string(exit_code));

    // Print error message if there is one.
    const string error_message = kotekanLogging::get_error_message();
    if (error_message != "not set") {
        INFO_NON_OO("Fatal error message was: {:s}", error_message);
    }

    closelog();

    // If a test was run and passed, we have already printed the status message,
    // exit with a CLEAN_EXIT signal.
    if (exit_code == TEST_PASSED)
        exit_code = CLEAN_EXIT;

    return exit_code;
}
