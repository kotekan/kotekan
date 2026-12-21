#ifndef CONFIGUPDATER_H
#define CONFIGUPDATER_H

#include "Config.hpp"     // for Config
#include "Stage.hpp"      // for Stage
#include "restServer.hpp" // for connectionInstance

#include "json.hpp" // for json

#include <any>
#include <functional> // for function
#include <map>        // for map, multimap
#include <memory>
#include <stdexcept>
#include <string> // for string
#include <utility>
#include <vector> // for vector

namespace kotekan {

/**
 * @class configUpdater
 * @brief Kotekan core component that creates endpoints defined in the config
 * that stages can subscribe to to receive updates.
 *
 * An endpoint will be created for every updatable config block defined in the
 * configuration file. updatable blocks can be anywhere in the configuration
 * tree, but may not be inside another updatable block. They need to contain a
 * key `kotekan_update_endpoint` with the value `"json"`. They also need to
 * contain initial values for all fields that subscribing stages will expect
 * on an update.
 *
 * Example:
 * ```
 * foo:
 *     bar:
 *         kotekan_update_endpoint: "json"
 *         some_value: 0
 *         some_other_value: 1
 * ```
 *
 * In the config block of a stage that wants to get updates of a specific
 * updatable block, either a key "updatable_config" with the full path to the updatable
 * block as a value has to exist, or an object called "updatable_config" with
 * a list of all updatable config blocks.
 *
 * Example:
 * ```
 * my_stage:
 *     updatable_config: "/foo/bar"
 * ```
 * or
 * ```
 * my_stage:
 *     updatable_config:
 *         bar: "/foo/bar"
 *         fu: "/foo/fu"
 * ```
 *
 * Every stage that subscribes to this update endpoint by calling
 * ```
 * configUpdater config_updater = configUpdater::instance();
 * config_updater.subscribe(this, std::bind(&my_stage::my_callback, this, _1));
 * ```
 * or
 * ```
 * std::map<std::string, std::function<bool(nlohmann::json &)> callbacks;
 *
 * callbacks["bar"] = std::bind(&my_stage::my_bar_callback, this, _1);
 *
 * callbacks["fu"] = std::bind(&my_stage::my_fu_callback, this, _1);
 *
 * configUpdater::instance().subscribe(this, callbacks);
 * ```
 * will receive an initial update on each callback function with the initial
 * values defined in the config file (in the first example
 * `{"some_value": 0, some_other_value: 1}`).
 * That's why the stage must be ready to receive updates **before** it
 * subscribes.
 *
 * All and only the variables defined in the updatable config block in the
 * config file are guaranteed to be in the json block passed to the stage
 * callback function.
 * It is up to the stage, though, to check the data types, sizes and
 * the actual values in the callback function and return `false` if anything
 * is wrong.
 *
 * The subscribers of an endpoint get one copy of a POST in turn, so a change one
 * makes reaches the later ones. The config keeps the values as posted.
 *
 * The stage must be ready to receive updates **before** it subscribes and it
 * has to apply save threading principles.
 *
 * @author Rick Nitsche
 */

class configUpdater {
public:
    /**
     * @brief Get the global configUpdater.
     *
     * @returns A reference to the global configUpdater instance.
     **/
    static configUpdater& instance();

    // Remove the implicit copy/assignments to prevent copying
    configUpdater(const configUpdater&) = delete;
    void operator=(const configUpdater&) = delete;

    /**
     * @brief Set and apply the static config to configUpdater
     * @param config         The config.
     */
    void apply_config(Config& config);

    /**
     * @brief Reset the configUpdater
     *
     * Removes all REST endpoints and clears all memory of subscribers and
     * endpoints. This should be called **before destruction of the
     * subscribers**, to prevent the callbacks being called afterwards.
     */
    void reset();

    /**
     * @brief Subscribe to the updatable blocks of a Kotekan Stage.
     *
     * The callback function has to return True on success and False
     * otherwise.
     * The block of the calling stage in the configuration file should have
     * a key named "updatable_config" that defines the full path to the
     * updatable block. As usual if not found at that level, it will search up
     * the tree.
     *
     * @param subscriber Reference to the subscribing stage.
     * @param callback   Callback function for attribute updates.
     */
    void subscribe(const kotekan::Stage* subscriber, std::function<bool(nlohmann::json&)> callback);

    /**
     * @brief Subscribe to all updatable blocks of a Kotekan Stage.
     *
     * The callback functions have to return True on success and False
     * otherwise.
     * The block of the calling stage in the configuration file should have an
     * object named "updatable_config" with values that define the full path to
     * an updatable block, each. The names in the callbacks map refer to the
     * names of these values. If an "updatable_config" block is not found in
     * the current stage it will search up the config tree, but all callback
     * keys must be contained within this single block.
     *
     * @param subscriber Reference to the subscribing stage.
     * @param callbacks  Map of value names and callback functions.
     */
    void subscribe(const kotekan::Stage* subscriber,
                   std::map<std::string, std::function<bool(nlohmann::json&)>> callbacks);

    /**
     * @brief Subscribe to an updatable block.
     *
     * This function does not enforce the config structure and should
     * only be used in special cases (Like when called from somewhere else
     * than a Kotekan Stage).
     * The callback function has to return True on success and False
     * otherwise.
     *
     * @param name       Name of the dynamic attribute.
     * @param callback   Callback function for attribute updates.
     */
    void subscribe(const std::string& name, std::function<bool(nlohmann::json&)> callback);

    /// One decoder and schedule per endpoint. Attach the readers during stage construction.
    /// New endpoint types handle a POST once and supply the accepted block for /config.
    template<class T, class... Args>
    std::shared_ptr<T> subscribe_shared(const std::string& path, const std::string& stage,
                                        Args&&... args) {
        if (_callbacks.count(path) || !_init_values.count(path))
            throw std::runtime_error("Missing or incompatible shared endpoint " + path);
        auto it = shared.find(path);
        if (it == shared.end()) {
            auto group = std::make_shared<T>(_init_values.at(path), std::forward<Args>(args)...);
            sharedEndpoint endpoint{group,
                                    [group](connectionInstance& con, const nlohmann::json& data) {
                                        group->post(con, data);
                                    },
                                    [group]() { return group->snapshot(); }};
            it = shared.emplace(path, std::move(endpoint)).first;
            restServer::instance().register_get_callback(
                path + "/status",
                [group](connectionInstance& con) { con.send_json_reply(group->status()); });
        }
        auto group = std::any_cast<std::shared_ptr<T>>(&it->second.owner);
        if (!group)
            throw std::runtime_error("Conflicting subscribers for " + path);
        if (!producers.emplace(stage, path).second)
            throw std::runtime_error("Duplicate shared update producer " + stage);
        return *group;
    }

    /// Called by a buffer reader after all stages have registered. A replay buffer
    /// may have no live update producer.
    template<class T>
    std::shared_ptr<T> subscription(const std::string& producer) const {
        auto it = producers.find(producer);
        if (it == producers.end())
            return {};
        return std::any_cast<std::shared_ptr<T>>(shared.at(it->second).owner);
    }

    /// Snapshot accepted shared blocks over the config, including legacy updates.
    nlohmann::json snapshot(const Config& config) const;

private:
    /// Constructor, we don't want anyone to call this
    configUpdater() : _config(nullptr) {}

    /// Creates a new endpoint with a given name
    void create_endpoint(const std::string& name);

    /// Parses the config tree and calls create_endpoint when it encounters
    /// kotekan_update_endpoint in a block
    void parse_tree(const nlohmann::json& config_tree, const std::string& path);

    /// unique names of endpoints that the configUpdater controlls
    std::vector<std::string> _endpoints;

    /// mmap of all subscriber callback functions for the registered dynamic
    /// attributes
    std::multimap<std::string, std::function<bool(nlohmann::json&)>> _callbacks;

    struct sharedEndpoint {
        std::any owner;
        std::function<void(connectionInstance&, const nlohmann::json&)> post;
        std::function<nlohmann::json()> snapshot;
    };
    std::map<std::string, sharedEndpoint> shared;
    std::map<std::string, std::string> producers;

    void rest_callback(const std::string& path, connectionInstance& con, nlohmann::json& json);

    /// Initial values found in config yaml file
    std::map<std::string, nlohmann::json> _init_values;

    /// Names of the variables found in each updatable config block
    std::map<std::string, std::vector<std::string>> _keys;

    /// Reference to the Config instance in order to pass updates to it
    Config* _config;
};

} // namespace kotekan

#endif // CONFIGUPDATER_H
