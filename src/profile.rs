//! Profiles: what a pipeline measured about its own stages, kept so that a
//! later run can start from it.
//!
//! A [`Profile`] holds, for every node, the time one item takes and how much
//! of it is processor time, and for every link how many items arrive per item
//! its producers process. It holds no worker counts: those depend on the
//! machine and on what else the machine is doing, and are worked out again at
//! every start.
//!
//! Take one from a run on input that looks like the real input
//! ([`Pipefitter::profile`](crate::Pipefitter::profile)), keep it ([`Profile::save`]),
//! and hand it to a later graph
//! ([`PipelineGraphBuilder::seed_profile`](crate::PipelineGraphBuilder::seed_profile)).
//! Under flow scaling a seeded node knows its cost before its first item, so
//! it takes the worker count planned for the work that arrives, on the
//! machine it is on, in one step, and the scaler carries on from there with
//! its own measurements. A profile starts no thread by itself: a seeded
//! pipeline with no input holds what a cold one holds.
//!
//! A profile belongs to one graph. It carries a fingerprint of the graph it
//! was measured on (node names and how they are linked); a graph with another
//! fingerprint ignores it and starts cold.

use serde::{Deserialize, Serialize};
use std::path::Path;

/// The format version written by this build.
pub const PROFILE_VERSION: u32 = 1;

/// Measurements of one pipeline run, per node and per link. See the
/// [module documentation](self).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Profile {
    /// The format version ([`PROFILE_VERSION`]). A profile of another version
    /// is ignored when seeding.
    pub version: u32,
    /// The fingerprint of the graph the profile was measured on: each node's
    /// name with its input and output link numbers, in builder order.
    pub graph: String,
    /// One entry per node, in the order the nodes were added to the builder.
    pub nodes: Vec<NodeProfile>,
    /// One entry per link; the position is the link's number.
    pub links: Vec<LinkProfile>,
}

/// What a run measured about one node.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct NodeProfile {
    /// The node's name.
    pub name: String,
    /// Items the measurements are taken over. Zero for a node that processed
    /// nothing, or that the pipeline does not run itself (an external node);
    /// such a node is not seeded.
    pub items: u64,
    /// Seconds one worker is taken up per item, by the clock: its time less
    /// the time it waited for input or for room downstream.
    pub service_secs: f64,
    /// Processor seconds per item. Zero where processor time per thread is
    /// not measured (not unix); the node is then taken to compute for all of
    /// `service_secs`.
    pub cpu_secs: f64,
    /// Seconds per item a worker spends off the processors because of the
    /// work itself (sleeping, blocked on I/O or a lock), as far as the scaler
    /// could tell that from a crowded machine. `None` when not measured,
    /// which is always the case outside flow scaling.
    pub off_cpu_secs: Option<f64>,
}

/// What a run measured about one link.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LinkProfile {
    /// Items that arrived on the link per item its producing nodes processed.
    /// 1 for a link nothing was measured on, and for the pipeline's input.
    pub outputs_per_input: f64,
    /// Items that arrived on the link.
    pub items: u64,
}

/// The fingerprint of a graph: each node's name with its input and output
/// link numbers, in builder order.
pub(crate) fn fingerprint<'a>(nodes: impl Iterator<Item = (&'a str, usize, &'a [usize])>) -> String {
    let mut text = String::new();
    for (name, input, outputs) in nodes {
        text.push_str(&format!("{name}:{input}>"));
        for (index, output) in outputs.iter().enumerate() {
            if index > 0 {
                text.push(',');
            }
            text.push_str(&output.to_string());
        }
        text.push(';');
    }
    text
}

/// Why a profile could not be read or written.
#[derive(Debug, thiserror::Error)]
pub enum ProfileError {
    /// The file could not be read or written.
    #[error("profile file: {0}")]
    Io(#[from] std::io::Error),
    /// The text is not a profile.
    #[error("profile format: {0}")]
    Format(#[from] serde_json::Error),
}

impl Profile {
    /// A profile with no measurements for a graph with this fingerprint.
    pub(crate) fn empty(graph: String, names: &[String], link_count: usize) -> Self {
        Self {
            version: PROFILE_VERSION,
            graph,
            nodes: names
                .iter()
                .map(|name| NodeProfile {
                    name: name.clone(),
                    items: 0,
                    service_secs: 0.0,
                    cpu_secs: 0.0,
                    off_cpu_secs: None,
                })
                .collect(),
            links: vec![
                LinkProfile {
                    outputs_per_input: 1.0,
                    items: 0,
                };
                link_count
            ],
        }
    }

    /// The node's entry, by name (the first, if several nodes share it).
    pub fn node(&self, name: &str) -> Option<&NodeProfile> {
        self.nodes.iter().find(|node| node.name == name)
    }

    /// Whether any node has measurements. A profile taken before the first
    /// sample, or in fixed mode (which does not sample), has none and seeds
    /// nothing.
    pub fn is_measured(&self) -> bool {
        self.nodes.iter().any(|node| node.items > 0 && node.service_secs > 0.0)
    }

    /// The profile as JSON text.
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).expect("a profile is plain data")
    }

    /// Reads a profile from JSON text.
    pub fn from_json(text: &str) -> Result<Self, ProfileError> {
        Ok(serde_json::from_str(text)?)
    }

    /// Writes the profile to a file as JSON, replacing the file.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), ProfileError> {
        Ok(std::fs::write(path, self.to_json())?)
    }

    /// Reads a profile from a file written by [`Profile::save`].
    pub fn load(path: impl AsRef<Path>) -> Result<Self, ProfileError> {
        Self::from_json(&std::fs::read_to_string(path)?)
    }
}

/// Running totals behind the profile a pipeline publishes while it runs.
pub(crate) struct Totals {
    occupied_nanos: Vec<f64>,
    items: Vec<u64>,
    cpu_nanos: Vec<u64>,
    cpu_items: Vec<u64>,
    arrivals: Vec<u64>,
    produced_from: Vec<u64>,
}

impl Totals {
    pub(crate) fn new(node_count: usize, link_count: usize) -> Self {
        Self {
            occupied_nanos: vec![0.0; node_count],
            items: vec![0; node_count],
            cpu_nanos: vec![0; node_count],
            cpu_items: vec![0; node_count],
            arrivals: vec![0; link_count],
            produced_from: vec![0; link_count],
        }
    }

    /// One sample of a node: nanoseconds its workers were taken up, the items
    /// they finished, and the processor time published with its own items.
    pub(crate) fn node(&mut self, node: usize, occupied_nanos: f64, items: u64, cpu_nanos: u64, cpu_items: u64) {
        self.occupied_nanos[node] += occupied_nanos;
        self.items[node] += items;
        self.cpu_nanos[node] += cpu_nanos;
        self.cpu_items[node] += cpu_items;
    }

    /// One sample of a link: items that arrived, and items its producing
    /// nodes processed in the same sample.
    pub(crate) fn link(&mut self, link: usize, arrivals: u64, produced_from: u64) {
        self.arrivals[link] += arrivals;
        self.produced_from[link] += produced_from;
    }

    /// Writes the totals into `profile`. `off_cpu` gives each node's time off
    /// the processors per item, where known.
    pub(crate) fn publish(&self, profile: &mut Profile, off_cpu: impl Fn(usize) -> Option<f64>) {
        for (node, entry) in profile.nodes.iter_mut().enumerate() {
            entry.items = self.items[node];
            if self.items[node] > 0 {
                entry.service_secs = self.occupied_nanos[node].max(0.0) / self.items[node] as f64 / 1e9;
            }
            if self.cpu_items[node] > 0 {
                entry.cpu_secs = self.cpu_nanos[node] as f64 / self.cpu_items[node] as f64 / 1e9;
            }
            entry.off_cpu_secs = off_cpu(node);
        }
        for (link, entry) in profile.links.iter_mut().enumerate() {
            entry.items = self.arrivals[link];
            if self.produced_from[link] > 0 {
                entry.outputs_per_input = self.arrivals[link] as f64 / self.produced_from[link] as f64;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fingerprint_names_nodes_and_links() {
        let nodes = [("a", 0usize, vec![1usize]), ("b", 1, vec![2, 3])];
        let text = fingerprint(nodes.iter().map(|(name, input, outputs)| (*name, *input, outputs.as_slice())));
        assert_eq!(text, "a:0>1;b:1>2,3;");
    }

    #[test]
    fn totals_become_per_item_figures() {
        let names = ["a".to_string(), "b".to_string()];
        let mut profile = Profile::empty("g".to_string(), &names, 3);
        assert!(!profile.is_measured());
        let mut totals = Totals::new(2, 3);
        // Node 0: 100 items in 2 ms of occupied time, 1 ms of it on a processor.
        totals.node(0, 1_500_000.0, 60, 600_000, 60);
        totals.node(0, 500_000.0, 40, 400_000, 40);
        // Link 1: 300 arrivals from 100 processed.
        totals.link(1, 300, 100);
        totals.publish(&mut profile, |node| (node == 0).then_some(1e-5));
        assert!(profile.is_measured());
        assert_eq!(profile.nodes[0].items, 100);
        assert!((profile.nodes[0].service_secs - 2e-5).abs() < 1e-12);
        assert!((profile.nodes[0].cpu_secs - 1e-5).abs() < 1e-12);
        assert_eq!(profile.nodes[0].off_cpu_secs, Some(1e-5));
        assert_eq!(profile.nodes[1].items, 0);
        assert_eq!(profile.nodes[1].off_cpu_secs, None);
        assert!((profile.links[1].outputs_per_input - 3.0).abs() < 1e-12);
        assert_eq!(profile.links[0].outputs_per_input, 1.0);
        assert_eq!(Profile::from_json(&profile.to_json()).unwrap(), profile);
    }
}
