#define BOOST_TEST_MODULE "test_pipeline_graph"

#include "PipelineGraph.hpp"         // for PipelineGraph, GraphNode, GraphCluster
#include "kotekanLoggingFixture.hpp" // for kotekan_logging_fixture

#include <boost/test/included/unit_test.hpp>
#include <string>

using kotekan::PipelineGraph;

/// True if `needle` appears in `haystack`.
static bool contains(const std::string& haystack, const std::string& needle) {
    return haystack.find(needle) != std::string::npos;
}

/// Every statement in a DOT body has to be terminated: catching a run-on line is
/// the whole point of rendering in one place, so check it structurally.
static void check_statements_terminated(const std::string& dot) {
    size_t start = 0;
    while (start < dot.size()) {
        size_t end = dot.find('\n', start);
        if (end == std::string::npos)
            end = dot.size();
        const std::string line = dot.substr(start, end - start);
        start = end + 1;
        // Skip blanks, comments, and the block delimiters.
        std::string trimmed = line;
        trimmed.erase(0, trimmed.find_first_not_of(" \t"));
        if (trimmed.empty() || trimmed.compare(0, 2, "//") == 0 || trimmed == "}"
            || trimmed == "digraph pipeline {" || contains(trimmed, "{"))
            continue;
        BOOST_CHECK_MESSAGE(trimmed.back() == ';', "unterminated statement: " + trimmed);
    }
}

BOOST_GLOBAL_FIXTURE(kotekan_logging_fixture);

BOOST_AUTO_TEST_CASE(array_layout_line_formats_type_and_shape) {
    // Named dimensions read name:extent; an unnamed one is the bare extent, and a
    // short name list leaves the trailing dimensions unnamed.
    BOOST_CHECK_EQUAL(kotekan::array_layout_line("int8", {4, 2, 64}, {"Tbf", "P", "D"}),
                      "int8 Tbf:4 × P:2 × D:64");
    BOOST_CHECK_EQUAL(kotekan::array_layout_line("int32", {1, 384}, {"", "F"}), "int32 1 × F:384");
    BOOST_CHECK_EQUAL(kotekan::array_layout_line("float32", {3, 5}, {"A"}), "float32 A:3 × 5");
}

BOOST_AUTO_TEST_CASE(nodes_and_edges) {
    PipelineGraph graph;
    graph.add_node("buffer")
        .add_line("buffer")
        .add_line("2/4 (50.0%)")
        .set_attr("shape", "ellipse");
    graph.add_node("/a/stage").add_line("/a/stage").set_attr("shape", "box");
    graph.add_edge("buffer", "/a/stage").set_attr("style", "dotted");

    const std::string dot = graph.to_dot();
    BOOST_CHECK(contains(dot, "digraph pipeline {"));
    // Label lines are joined, not concatenated.
    BOOST_CHECK(contains(dot, "label=<buffer<BR/>2/4 (50.0%)>"));
    BOOST_CHECK(contains(dot, "\"buffer\" -> \"/a/stage\" [style=\"dotted\"];"));
    check_statements_terminated(dot);
}

BOOST_AUTO_TEST_CASE(add_node_is_idempotent_and_references_stay_valid) {
    PipelineGraph graph;
    auto& first = graph.add_node("one");
    // Adding further nodes must not invalidate a reference already handed out --
    // stages hold on to theirs while adding the rest of their detail.
    for (int i = 0; i < 64; i++)
        graph.add_node("filler" + std::to_string(i));
    first.add_line("added later");
    // Same id gives back the same node rather than a duplicate.
    graph.add_node("one").set_attr("shape", "box");

    const std::string dot = graph.to_dot();
    BOOST_CHECK(contains(dot, "\"one\" [label=<added later>, shape=\"box\"];"));
}

BOOST_AUTO_TEST_CASE(labels_are_escaped) {
    PipelineGraph graph;
    // Buffer and stage names come from the config, so they can hold anything.
    graph.add_node("odd").add_line("a & b <c> \"d\"");
    graph.add_cluster("group").label = "x > y";
    graph.add_node("odd").cluster = "group";

    const std::string dot = graph.to_dot();
    BOOST_CHECK(contains(dot, "label=<a &amp; b &lt;c&gt; &quot;d&quot;>"));
    BOOST_CHECK(contains(dot, "label=<x &gt; y>;"));
    BOOST_CHECK(!contains(dot, "<c>"));
}

BOOST_AUTO_TEST_CASE(ids_are_quoted) {
    PipelineGraph graph;
    graph.add_node("say \"hi\"").add_line("quoted");
    const std::string dot = graph.to_dot();
    BOOST_CHECK(contains(dot, "\"say \\\"hi\\\"\""));
}

BOOST_AUTO_TEST_CASE(clusters_nest_and_hold_their_nodes) {
    PipelineGraph graph;
    auto& device = graph.add_cluster("/gpu/gpu_0");
    device.label = "GPU 0";
    device.set_attr("style", "filled");
    auto& mem = graph.add_cluster("/gpu/gpu_0/mem");
    mem.parent = "/gpu/gpu_0";

    graph.add_node("/gpu/gpu_0").add_line("gpu_0").cluster = "/gpu/gpu_0";
    graph.add_node("/gpu/gpu_0/mem/voltage").add_line("voltage").cluster = "/gpu/gpu_0/mem";
    graph.add_node("host_buffer").add_line("host_buffer");
    graph.add_edge("host_buffer", "/gpu/gpu_0");

    const std::string dot = graph.to_dot();
    const size_t device_open = dot.find("subgraph \"cluster_/gpu/gpu_0\" {");
    const size_t mem_open = dot.find("subgraph \"cluster_/gpu/gpu_0/mem\" {");
    const size_t anchor = dot.find("\"/gpu/gpu_0\" [");
    const size_t voltage = dot.find("\"/gpu/gpu_0/mem/voltage\" [");
    BOOST_REQUIRE(device_open != std::string::npos);
    BOOST_REQUIRE(mem_open != std::string::npos);
    // The memory region, the stage's anchor node and the GPU memory all sit
    // inside the device region; the anchor is what host buffer edges land on.
    BOOST_CHECK(device_open < mem_open);
    BOOST_CHECK(device_open < anchor && anchor < mem_open);
    BOOST_CHECK(mem_open < voltage);
    BOOST_CHECK(contains(dot, "\"host_buffer\" -> \"/gpu/gpu_0\";"));
    // A top level node is not swallowed by a cluster.
    BOOST_CHECK(dot.find("\"host_buffer\" [") < device_open);
    check_statements_terminated(dot);
}

BOOST_AUTO_TEST_CASE(clusters_holding_nothing_are_not_drawn) {
    PipelineGraph graph;
    // A section whose only stage drew itself somewhere else -- a gpuProcess
    // moving into its device's region -- would otherwise render as a labelled
    // empty rectangle, reading as a part of the pipeline that holds nothing.
    graph.add_cluster("/run_n2k").label = "run_n2k";
    auto& device = graph.add_cluster("__gpu/0");
    device.label = "GPU 0";
    graph.add_node("/run_n2k/gpu_0").add_line("gpu_0").cluster = device.id;

    // Empty all the way down: a box holding only empty boxes is just as empty.
    graph.add_cluster("/outer").label = "outer";
    graph.add_cluster("/outer/inner").parent = "/outer";

    const std::string dot = graph.to_dot();
    BOOST_CHECK(contains(dot, "subgraph \"cluster___gpu/0\" {"));
    BOOST_CHECK(!contains(dot, "cluster_/run_n2k"));
    BOOST_CHECK(!contains(dot, "cluster_/outer"));
    check_statements_terminated(dot);
}

BOOST_AUTO_TEST_CASE(a_cluster_counts_as_full_if_a_nested_one_holds_a_node) {
    PipelineGraph graph;
    graph.add_cluster("__gpu/0").label = "GPU 0";
    auto& work = graph.add_cluster("/run_n2k/gpu_0/work");
    work.parent = "__gpu/0";
    work.label = "run_n2k";
    auto& mem = graph.add_cluster("/run_n2k/gpu_0/mem");
    mem.parent = work.id;
    // The only node sits two levels down; nothing above it may be dropped.
    graph.add_node("/run_n2k/gpu_0/mem/voltage").add_line("voltage").cluster = mem.id;

    const std::string dot = graph.to_dot();
    for (const char* id :
         {"cluster___gpu/0", "cluster_/run_n2k/gpu_0/work", "cluster_/run_n2k/gpu_0/mem"})
        BOOST_CHECK_MESSAGE(contains(dot, id), std::string("dropped ") + id);
}

BOOST_AUTO_TEST_CASE(a_loop_in_the_cluster_parents_is_broken_not_followed) {
    PipelineGraph graph;
    // Cluster parents are set by whatever builds the graph, so a stage can wire
    // two as each other's parent. Rendering follows parent links, so a loop here
    // is an infinite recursion rather than a wrong-looking picture.
    auto& first = graph.add_cluster("first");
    auto& second = graph.add_cluster("second");
    first.parent = "second";
    second.parent = "first";
    graph.add_node("caught").add_line("caught").cluster = "first";
    // A cluster that merely hangs off the loop must not take the whole graph
    // down with it either.
    graph.add_cluster("below").parent = "second";
    graph.add_node("below_node").add_line("below_node").cluster = "below";
    graph.add_node("fine").add_line("fine");

    const std::string dot = graph.to_dot();
    // Nothing is lost: the loop costs the nesting, not the contents.
    BOOST_CHECK(contains(dot, "\"caught\" ["));
    BOOST_CHECK(contains(dot, "\"below_node\" ["));
    BOOST_CHECK(contains(dot, "\"fine\" ["));
    BOOST_CHECK(contains(dot, "// drawn at the top level, its parent chain loops: first"));
    BOOST_CHECK(contains(dot, "// drawn at the top level, its parent chain loops: second"));
    check_statements_terminated(dot);
}

BOOST_AUTO_TEST_CASE(common_cluster_survives_a_parent_loop) {
    PipelineGraph graph;
    graph.add_cluster("first").parent = "second";
    graph.add_cluster("second").parent = "first";
    graph.add_node("a").cluster = "first";
    graph.add_node("b").cluster = "second";
    // A cluster hanging below the loop reaches it through its own ancestry.
    graph.add_cluster("below").parent = "second";
    graph.add_node("c").cluster = "below";
    graph.add_node("outside");

    // Before the guard this walked the loop forever. A node inside (or below)
    // a loop has no meaningful enclosing cluster, so it reads as top level.
    BOOST_CHECK_EQUAL(graph.common_cluster({"a"}), "");
    BOOST_CHECK_EQUAL(graph.common_cluster({"a", "b"}), "");
    BOOST_CHECK_EQUAL(graph.common_cluster({"c"}), "");
    BOOST_CHECK_EQUAL(graph.common_cluster({"a", "outside"}), "");
}

BOOST_AUTO_TEST_CASE(json_breaks_cluster_parent_loops_too) {
    PipelineGraph graph;
    graph.add_cluster("first").parent = "second";
    graph.add_cluster("second").parent = "first";
    graph.add_node("a").add_line("a").cluster = "first";
    graph.add_cluster("sane").label = "sane";
    graph.add_node("b").add_line("b").cluster = "sane";

    // Same rule as the DOT output: a consumer recursing on parents the way
    // cluster_dot() does must not inherit the loop.
    const nlohmann::json out = graph.to_json();
    BOOST_REQUIRE(out.contains("cyclic_clusters"));
    BOOST_CHECK_EQUAL(out["cyclic_clusters"].size(), 2u);
    for (const auto& cluster : out["clusters"]) {
        if (cluster["id"] == "first" || cluster["id"] == "second")
            BOOST_CHECK_EQUAL(cluster["parent"], "");
    }
    // A graph with sound wiring does not carry the key at all.
    PipelineGraph sound;
    sound.add_node("only").add_line("only");
    BOOST_CHECK(!sound.to_json().contains("cyclic_clusters"));
}

BOOST_AUTO_TEST_CASE(dangling_edges_are_dropped_not_drawn) {
    PipelineGraph graph;
    graph.add_node("known").add_line("known");
    graph.add_edge("known", "never_added");
    graph.add_edge("never_added", "known");

    const std::string dot = graph.to_dot();
    // Graphviz would invent an empty node for the unknown endpoint, which reads
    // as a real (but nameless) part of the pipeline.
    BOOST_CHECK(!contains(dot, "\"known\" -> \"never_added\";"));
    BOOST_CHECK(!contains(dot, "\"never_added\" -> \"known\";"));
    BOOST_CHECK(contains(dot, "// dropped edge(s) referring to unknown node: never_added"));
}

BOOST_AUTO_TEST_CASE(common_cluster_places_a_node_with_what_touches_it) {
    PipelineGraph graph;
    // section
    //   +-- device_0 (stage_a)
    //   +-- device_1 (stage_b)
    // stage_c is outside the section entirely.
    graph.add_cluster("section");
    graph.add_cluster("device_0").parent = "section";
    graph.add_cluster("device_1").parent = "section";
    graph.add_node("stage_a").cluster = "device_0";
    graph.add_node("stage_a2").cluster = "device_0";
    graph.add_node("stage_b").cluster = "device_1";
    graph.add_node("stage_c");

    // Everything on one device: the buffer is private to it.
    BOOST_CHECK_EQUAL(graph.common_cluster({"stage_a", "stage_a2"}), "device_0");
    // Shared across the section's devices: it belongs to the section.
    BOOST_CHECK_EQUAL(graph.common_cluster({"stage_a", "stage_b"}), "section");
    // Shared with a stage outside: it stays at the top level.
    BOOST_CHECK_EQUAL(graph.common_cluster({"stage_a", "stage_c"}), "");
    // An unknown node is at the top level as far as anyone can tell.
    BOOST_CHECK_EQUAL(graph.common_cluster({"stage_a", "no_such_node"}), "");
    BOOST_CHECK_EQUAL(graph.common_cluster({}), "");
}

BOOST_AUTO_TEST_CASE(stage_categories) {
    using kotekan::GraphCategory;
    // The GPU meta-stages are named exactly.
    BOOST_CHECK(kotekan::stage_category("cudaProcess") == GraphCategory::Gpu);
    BOOST_CHECK(kotekan::stage_category("hipProcess") == GraphCategory::Gpu);
    // I/O is matched on substrings, so unseen stages still land right.
    BOOST_CHECK(kotekan::stage_category("bufferSend") == GraphCategory::Io);
    BOOST_CHECK(kotekan::stage_category("hdf5FileRead") == GraphCategory::Io);
    // Anything else is compute.
    BOOST_CHECK(kotekan::stage_category("accumulate") == GraphCategory::Compute);
    BOOST_CHECK(kotekan::stage_category("") == GraphCategory::Compute);
}

BOOST_AUTO_TEST_CASE(leaf_names_and_byte_sizes) {
    BOOST_CHECK_EQUAL(kotekan::leaf_name("/gen/voltage"), "voltage");
    BOOST_CHECK_EQUAL(kotekan::leaf_name("/copy"), "copy");
    BOOST_CHECK_EQUAL(kotekan::leaf_name("copy"), "copy");
    // A trailing slash leaves nothing to shorten to.
    BOOST_CHECK_EQUAL(kotekan::leaf_name("/gen/"), "/gen/");

    BOOST_CHECK_EQUAL(kotekan::human_bytes(0), "0 B");
    BOOST_CHECK_EQUAL(kotekan::human_bytes(1023), "1023 B");
    BOOST_CHECK_EQUAL(kotekan::human_bytes(1024), "1 KiB");
    BOOST_CHECK_EQUAL(kotekan::human_bytes(32 * 1024), "32 KiB");
    BOOST_CHECK_EQUAL(kotekan::human_bytes(size_t(3) * 1024 * 1024 * 1024), "3 GiB");
}

BOOST_AUTO_TEST_CASE(json_carries_the_same_graph) {
    PipelineGraph graph;
    graph.graph_attrs["rankdir"] = "LR";
    graph.add_cluster("section").label = "gen";
    graph.add_node("stage").add_line("voltage").add_line("<testDataGen>").cluster = "section";
    graph.add_node("buffer").add_line("host_voltage_buffer").set_attr("shape", "box");
    graph.add_edge("stage", "buffer").set_attr("weight", "4");
    graph.add_edge("stage", "never_added");

    const nlohmann::json out = graph.to_json();
    BOOST_CHECK_EQUAL(out["graph_attrs"]["rankdir"], "LR");
    BOOST_REQUIRE_EQUAL(out["clusters"].size(), 1u);
    BOOST_CHECK_EQUAL(out["clusters"][0]["label"], "gen");
    BOOST_REQUIRE_EQUAL(out["nodes"].size(), 2u);
    BOOST_CHECK_EQUAL(out["nodes"][0]["id"], "stage");
    BOOST_CHECK_EQUAL(out["nodes"][0]["cluster"], "section");
    // The label stays in pieces, for a client that lays the graph out itself.
    BOOST_REQUIRE_EQUAL(out["nodes"][0]["label_lines"].size(), 2u);
    BOOST_CHECK_EQUAL(out["nodes"][0]["label_lines"][1], "<testDataGen>");
    // Same rule as the DOT output: an edge to a node that was never added is
    // not a fact about the pipeline.
    BOOST_REQUIRE_EQUAL(out["edges"].size(), 1u);
    BOOST_CHECK_EQUAL(out["edges"][0]["to"], "buffer");
    BOOST_CHECK_EQUAL(out["edges"][0]["attrs"]["weight"], "4");
}

BOOST_AUTO_TEST_CASE(graph_wide_attributes) {
    PipelineGraph graph;
    graph.header_comments.push_back("a pipeline");
    graph.graph_attrs["rankdir"] = "LR";
    graph.node_attrs["fontname"] = "Helvetica";
    graph.edge_attrs["fontsize"] = "8";
    graph.add_node("only").add_line("only");

    const std::string dot = graph.to_dot();
    BOOST_CHECK(contains(dot, "// a pipeline\n"));
    BOOST_CHECK(contains(dot, "graph [rankdir=\"LR\"];"));
    BOOST_CHECK(contains(dot, "node [fontname=\"Helvetica\"];"));
    BOOST_CHECK(contains(dot, "edge [fontsize=\"8\"];"));
    check_statements_terminated(dot);
}

BOOST_AUTO_TEST_CASE(options_are_read_from_query_arguments) {
    using kotekan::GraphOptions;

    // Nothing asked for leaves every default in place.
    const GraphOptions defaults = GraphOptions::from_query({});
    BOOST_CHECK(defaults.cluster && defaults.legend && defaults.pools && defaults.runtime);
    BOOST_CHECK_EQUAL(defaults.rankdir, "LR");

    const GraphOptions chosen = GraphOptions::from_query({{"legend", "0"},
                                                          {"runtime", "false"},
                                                          {"urls", "off"},
                                                          {"kernels", "on"},
                                                          {"gpu_table", "0"},
                                                          {"cluster", ""},
                                                          {"rankdir", "TB"}});
    BOOST_CHECK(!chosen.legend);
    BOOST_CHECK(!chosen.runtime);
    BOOST_CHECK(!chosen.urls); // any value that is not an "on" form turns it off
    BOOST_CHECK(chosen.kernels);
    BOOST_CHECK(defaults.gpu_table && !chosen.gpu_table);
    BOOST_CHECK(chosen.cluster); // a bare `?cluster` counts as asking for it
    BOOST_CHECK(chosen.pools);   // not mentioned, stays at its default
    BOOST_CHECK_EQUAL(chosen.rankdir, "TB");

    // A direction dot does not know cannot reach the layout.
    BOOST_CHECK_EQUAL(GraphOptions::from_query({{"rankdir", "sideways"}}).rankdir, "LR");
}

BOOST_AUTO_TEST_CASE(default_style_and_legend_render) {
    PipelineGraph graph;
    graph.options.rankdir = "BT";
    graph.apply_default_style();
    graph.add_legend();

    const std::string dot = graph.to_dot();
    // The style follows the direction the options asked for.
    BOOST_CHECK(contains(dot, "rankdir=\"BT\""));
    // Everything graphviz would leave black carries an explicit colour.
    BOOST_CHECK(contains(dot, "fontcolor"));
    // The key is a cluster of one node per category, each in its colours.
    BOOST_CHECK(contains(dot, "subgraph \"cluster___legend\""));
    BOOST_CHECK(contains(dot, "stage on the CPU"));
    BOOST_CHECK(contains(dot, "the far end: a socket, a port, a file"));
    check_statements_terminated(dot);
}

/// One device: host_in -> copyIn -> ring (full) -> kernel -> scratch -> copyOut -> host_out.
static void add_device(PipelineGraph& graph) {
    using kotekan::GraphCategory;
    auto& device = graph.add_cluster("__gpu/0");
    device.label = "GPU 0";
    device.set_attr("fillcolor", kotekan::graph_device_fill);
    auto& work = graph.add_cluster("/s/gpu_0/work");
    work.label = "s";
    work.parent = "__gpu/0";

    graph.add_node("host_in").add_line("host_in").set_category(GraphCategory::Buffer);
    graph.add_node("host_out").add_line("host_out").set_category(GraphCategory::Buffer);
    auto& ring = graph.add_node("ring");
    ring.add_line("host_ring").add_line("GPU 0: ring_buffer · 1 MiB");
    ring.set_category(GraphCategory::Memory).set_buffer_state(kotekan::BufferState::Full);
    ring.occupancy = 1.0;
    ring.cluster = "__gpu/0";
    auto& scratch = graph.add_node("scratch");
    scratch.add_line("scratch_mem").set_category(GraphCategory::Memory).cluster = "__gpu/0";

    // Added in the opposite order to the data flow, to check the sort.
    const char* commands[] = {"/s/gpu_0/commands/2", "/s/gpu_0/commands/1", "/s/gpu_0/commands/0"};
    const char* names[] = {"copyOut", "kernel", "copyIn"};
    for (int i = 0; i < 3; i++) {
        auto& node = graph.add_node(commands[i]).add_line(names[i]);
        node.set_category(GraphCategory::Gpu).cluster = work.id;
    }
    graph.add_node("/s/gpu_0").add_line("gpu_0").set_category(GraphCategory::Gpu).cluster = work.id;
    graph.add_edge("/s/gpu_0", "/s/gpu_0/commands/0").set_attr("style", "dotted");
    graph.add_edge("host_in", "/s/gpu_0/commands/0");
    graph.add_edge("/s/gpu_0/commands/0", "ring");
    graph.add_edge("ring", "/s/gpu_0/commands/1");
    graph.add_edge("/s/gpu_0/commands/1", "scratch");
    graph.add_edge("scratch", "/s/gpu_0/commands/2");
    graph.add_edge("/s/gpu_0/commands/2", "host_out");
}

BOOST_AUTO_TEST_CASE(device_svg_draws_memory_rows_and_command_columns) {
    PipelineGraph graph;
    add_device(graph);

    const std::string svg = graph.to_device_svg("__gpu/0");
    BOOST_REQUIRE(contains(svg, "<svg"));
    // Columns follow the data, whatever order they were added in.
    const size_t in = svg.find("s · copyIn"), kernel = svg.find("s · kernel"),
                 out = svg.find("s · copyOut");
    BOOST_REQUIRE(in != std::string::npos && kernel != std::string::npos
                  && out != std::string::npos);
    BOOST_CHECK(in < kernel && kernel < out);
    // A stage node with only the dotted execution-order edge is no column.
    BOOST_CHECK(!contains(svg, "s · gpu_0"));
    // Rows: name, last label line, and a gauge only where occupancy is known.
    BOOST_CHECK(contains(svg, "host_ring"));
    BOOST_CHECK(contains(svg, "GPU 0: ring_buffer · 1 MiB"));
    BOOST_CHECK(contains(svg, "scratch_mem"));
    BOOST_CHECK(contains(svg, ">full<"));
    // The writer of a full ring is drawn in the full colour.
    BOOST_CHECK(contains(svg, std::string("stroke=\"") + kotekan::graph_full_line));
    // Host buffers are named in the tooltips.
    BOOST_CHECK(contains(svg, "from host_in"));
    BOOST_CHECK(contains(svg, "to host_out"));

    BOOST_CHECK(graph.to_device_svg("__gpu/1").empty());
}

BOOST_AUTO_TEST_CASE(device_svg_uses_the_id_for_unlabelled_memory) {
    PipelineGraph graph;
    add_device(graph);
    graph.add_node("scratch").label_lines.clear();
    BOOST_CHECK(contains(graph.to_device_svg("__gpu/0"), ">scratch</text>"));
}

BOOST_AUTO_TEST_CASE(device_keeps_host_buffers_used_by_a_single_stage) {
    PipelineGraph graph;
    add_device(graph);
    auto& out = graph.add_node("host_out");
    out.cluster = graph.common_cluster({"/s/gpu_0/commands/2"});
    out.set_attr("URL", "/buffer_frame?name=host_out");
    // Changing the palette must leave the data flow alone.
    graph.add_node("scratch").set_attr("fillcolor", "white");

    const std::string dot = graph.to_dot();
    BOOST_CHECK(contains(dot, "URL=\"/buffer_frame?name=host_out\""));
    BOOST_CHECK(contains(dot, "\"__gpu/0\":\"out2\":e -> \"host_out\""));
    BOOST_CHECK(contains(dot, "<B>scratch_mem</B>"));
    const std::string svg = graph.to_device_svg("__gpu/0");
    BOOST_CHECK(contains(svg, "to host_out"));
    BOOST_CHECK(contains(svg, ">scratch_mem</text>"));
}

BOOST_AUTO_TEST_CASE(dot_draws_a_device_as_one_table) {
    PipelineGraph graph;
    add_device(graph);

    const std::string dot = graph.to_dot();
    BOOST_CHECK(!contains(dot, "cluster___gpu/0"));
    BOOST_CHECK(contains(dot, "\"__gpu/0\" [shape=\"plain\", label=<<TABLE"));
    // Host edges end on the rows of the commands copying them, in data-flow order.
    BOOST_CHECK(contains(dot, "\"host_in\" -> \"__gpu/0\":\"in0\":w"));
    BOOST_CHECK(contains(dot, "\"__gpu/0\":\"out2\":e -> \"host_out\""));
    // Edges inside the device, and the execution-order edge, are not drawn.
    BOOST_CHECK(!contains(dot, "-> \"ring\""));
    BOOST_CHECK(!contains(dot, "\"/s/gpu_0\""));
    // The ring's region is named from the ring's line for this device.
    BOOST_CHECK(contains(dot, "<B>ring</B>"));
    BOOST_CHECK(contains(dot, ">full<"));
    // Lines: down each region from its writer to its reader, and across the
    // kernel's row from what it reads to what it writes.
    using kotekan::graph_style;
    BOOST_CHECK(contains(dot, std::string("BGCOLOR=\"")
                                  + graph_style(kotekan::GraphCategory::Memory).line));
    BOOST_CHECK(
        contains(dot, std::string("BGCOLOR=\"") + graph_style(kotekan::GraphCategory::Gpu).line));

    graph.options.gpu_table = false;
    const std::string boxes = graph.to_dot();
    BOOST_CHECK(contains(boxes, "cluster___gpu/0"));
    BOOST_CHECK(contains(boxes, "\"host_in\" -> \"/s/gpu_0/commands/0\""));
}

BOOST_AUTO_TEST_CASE(dot_draws_what_the_table_cannot_hold_beside_it) {
    using kotekan::GraphCategory;
    PipelineGraph graph;
    add_device(graph);
    // A second stage on the device, reading a host buffer the first one writes:
    // common_cluster puts that buffer in the device box.
    auto& work = graph.add_cluster("/t/gpu_0/work");
    work.label = "t";
    work.parent = "__gpu/0";
    graph.add_node("mid").add_line("mid").set_category(GraphCategory::Buffer).cluster = "__gpu/0";
    graph.add_node("/t/gpu_0/commands/0")
        .add_line("copyIn")
        .set_category(GraphCategory::Gpu)
        .cluster = work.id;
    auto& t_mem = graph.add_node("t_mem");
    t_mem.add_line("t_mem").set_category(GraphCategory::Memory).cluster = "__gpu/0";
    graph.add_edge("/s/gpu_0/commands/2", "mid");
    graph.add_edge("mid", "/t/gpu_0/commands/0");
    graph.add_edge("/t/gpu_0/commands/0", "t_mem");
    // Two names for one region, and an edge from a host buffer straight to a region.
    graph.add_edge("ring", "scratch").set_attr("color", "red");
    graph.add_edge("host_in", "scratch");
    // A command's time on the device.
    graph.add_node("/s/gpu_0/commands/1")
        .add_line("kernel")
        .add_line("1.23 ms")
        .set_attr("fillcolor", "white");

    const std::string dot = graph.to_dot();
    check_statements_terminated(dot);
    BOOST_CHECK(contains(dot, "\"__gpu/0\" [shape=\"plain\", label=<<TABLE"));
    BOOST_CHECK(contains(dot, "\n    \"mid\" ["));
    // t's copyIn reads no device memory, so it sorts with s's copyIn, before the kernel.
    BOOST_CHECK(contains(dot, "\"__gpu/0\":\"out3\":e -> \"mid\""));
    BOOST_CHECK(contains(dot, "\"mid\" -> \"__gpu/0\":\"in1\":w"));
    BOOST_CHECK(contains(dot, "linked regions"));
    // Graphviz rejects an empty FONT element for an unlabelled link.
    BOOST_CHECK(contains(dot, "COLOR=\"red\"> </FONT>"));
    BOOST_CHECK(contains(dot, "kernel · 1.23 ms"));
    BOOST_CHECK(contains(dot, "// not drawn in the GPU table: host_in -> scratch"));
    BOOST_CHECK(!contains(dot, "not drawn in the GPU table: ring"));

    const std::string svg = graph.to_device_svg("__gpu/0");
    BOOST_CHECK(contains(svg, "to mid"));
    BOOST_CHECK(contains(svg, "from mid"));
    BOOST_CHECK(contains(svg, "<title>ring -> scratch</title>"));
    BOOST_CHECK(contains(svg, "◆ linked regions"));
}

BOOST_AUTO_TEST_CASE(dot_keeps_a_device_box_without_memory) {
    // As with kernels off: stages only, and a ring between them that is a
    // plain buffer node, not device memory.
    using kotekan::GraphCategory;
    PipelineGraph graph;
    auto& device = graph.add_cluster("__gpu/0");
    device.label = "GPU 0";
    device.set_attr("fillcolor", kotekan::graph_device_fill);
    graph.add_node("host_in").add_line("host_in");
    graph.add_node("ring").add_line("ring").set_category(GraphCategory::Buffer).cluster = device.id;
    for (const char* id : {"/a/gpu_0", "/b/gpu_0"})
        graph.add_node(id).add_line(id).set_category(GraphCategory::Gpu).cluster = device.id;
    graph.add_edge("host_in", "/a/gpu_0");
    graph.add_edge("/a/gpu_0", "ring");
    graph.add_edge("ring", "/b/gpu_0");

    const std::string dot = graph.to_dot();
    BOOST_CHECK(contains(dot, "cluster___gpu/0"));
    BOOST_CHECK(contains(dot, "\"/a/gpu_0\" -> \"ring\""));
    BOOST_CHECK(contains(dot, "\"ring\" -> \"/b/gpu_0\""));
}
