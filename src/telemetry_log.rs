//! Reads the CSV telemetry log that `PipefitterConfig::csv_telemetry` writes.
//!
//! The file is self-describing:
//!
//! ```text
//! # pipefitter-telemetry-log-v2
//! # manifest {"version":2,"format":"...","links":[..],"nodes":[..],"anchors":[..],"metrics":[..]}
//! elapsed_ms,<column>,<column>,...
//! 12.004,3,0.91,Eligible,...
//! ```
//!
//! Line 1 names the format version. Line 2 is a JSON manifest of the graph
//! (nodes, links, anchors) and of every column: which object it belongs to
//! (`object_id`, for example `node2`), which metric it holds, and its unit.
//! Line 3 is the header. Each later line is one sample, starting with the
//! milliseconds since the pipeline started. Values are plain numbers,
//! `true`/`false`, or state names, and are never quoted.
//!
//! ```no_run
//! let log = pipefitter::telemetry_log::TelemetryLog::read("run.csv")?;
//! let column = log.node_column("score", "active_threads").expect("score's worker count");
//! for (ms, workers) in log.numbers("elapsed_ms").unwrap().iter().zip(log.numbers(&column).unwrap()) {
//!     println!("{ms:>8.0} ms: {workers} workers");
//! }
//! # Ok::<(), std::io::Error>(())
//! ```

use std::io::{self, BufRead, BufReader};
use std::path::Path;

/// The format this reader understands.
pub const VERSION_LINE: &str = "# pipefitter-telemetry-log-v2";
/// The same format as written before the library was renamed from Piper.
const OLD_VERSION_LINE: &str = "# piper-telemetry-log-v2";
const MANIFEST_PREFIX: &str = "# manifest ";

/// A telemetry log read into memory.
#[derive(Clone, Debug)]
pub struct TelemetryLog {
    /// The manifest, as JSON. See [`TelemetryLog::node_column`] and
    /// [`TelemetryLog::metrics`] for the parts most often needed.
    pub manifest: serde_json::Value,
    /// Column names, starting with `elapsed_ms`.
    pub columns: Vec<String>,
    /// One entry per sample, one value per column.
    pub rows: Vec<Vec<String>>,
}

/// One column's description from the manifest.
#[derive(Clone, Debug, PartialEq)]
pub struct MetricColumn {
    /// The column's name in the header line: what to pass to
    /// [`TelemetryLog::column`] or [`TelemetryLog::numbers`].
    pub column: String,
    /// The object the column describes, for example `node2` or `link0`.
    pub object_id: String,
    /// `node`, `link`, `anchor`, `budget`, `pipeline`, ...
    pub object_kind: String,
    /// What the column measures, for example `active_threads`. The same
    /// metric name appears once for every object that has it; `object_id`
    /// tells the columns apart.
    pub metric: String,
    /// The unit of the values, for example `ms`, `bytes` or `items/s`.
    /// `None` when the manifest gives none, as for counts and flags.
    pub unit: Option<String>,
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

impl TelemetryLog {
    /// Reads the log file at `path` into memory. Fails if the file cannot
    /// be opened, and as [`TelemetryLog::from_reader`] does.
    pub fn read(path: impl AsRef<Path>) -> io::Result<Self> {
        Self::from_reader(std::fs::File::open(path)?)
    }

    /// Reads a whole log from `reader` into memory (it is buffered here).
    ///
    /// Fails with `InvalidData` if the first line is not [`VERSION_LINE`]
    /// (logs from when this library was called Piper are read too),
    /// the second is not the manifest or its JSON does not parse, or there
    /// is no header line. A sample line is split at its commas and kept as
    /// text. Empty lines are skipped, and so is every sample line whose
    /// number of values differs from the header's, without an error: the
    /// last line can be cut short when the writing process is killed.
    pub fn from_reader(reader: impl io::Read) -> io::Result<Self> {
        let mut lines = BufReader::new(reader).lines();
        let version = lines.next().transpose()?.unwrap_or_default();
        if ![VERSION_LINE, OLD_VERSION_LINE].contains(&version.trim_end()) {
            return Err(invalid(format!(
                "not a Pipefitter telemetry log of this version: first line is {version:?}, expected {VERSION_LINE:?}"
            )));
        }
        let manifest_line = lines.next().transpose()?.unwrap_or_default();
        let manifest_json = manifest_line
            .strip_prefix(MANIFEST_PREFIX)
            .ok_or_else(|| invalid("second line is not the manifest"))?;
        let manifest: serde_json::Value = serde_json::from_str(manifest_json)
            .map_err(|error| invalid(format!("manifest is not valid JSON: {error}")))?;
        let header = lines.next().transpose()?.ok_or_else(|| invalid("no header line"))?;
        let columns: Vec<String> = header.split(',').map(str::to_string).collect();
        let mut rows = Vec::new();
        for line in lines {
            let line = line?;
            if line.is_empty() {
                continue;
            }
            let row: Vec<String> = line.split(',').map(str::to_string).collect();
            // The last row can be cut short if the process was killed mid-write.
            if row.len() == columns.len() {
                rows.push(row);
            }
        }
        Ok(Self {
            manifest,
            columns,
            rows,
        })
    }

    /// The values of one column, as text.
    pub fn column(&self, name: &str) -> Option<Vec<&str>> {
        let index = self.columns.iter().position(|column| column == name)?;
        Some(self.rows.iter().map(|row| row[index].as_str()).collect())
    }

    /// The values of one column as numbers (`true`/`false` read as 1 and 0;
    /// anything else that is not a number reads as NaN).
    pub fn numbers(&self, name: &str) -> Option<Vec<f64>> {
        Some(
            self.column(name)?
                .into_iter()
                .map(|value| match value {
                    "true" => 1.0,
                    "false" => 0.0,
                    other => other.parse().unwrap_or(f64::NAN),
                })
                .collect(),
        )
    }

    /// Every column's description from the manifest.
    pub fn metrics(&self) -> Vec<MetricColumn> {
        let text = |value: &serde_json::Value, key: &str| {
            value.get(key).and_then(serde_json::Value::as_str).map(str::to_string)
        };
        self.manifest
            .get("metrics")
            .and_then(serde_json::Value::as_array)
            .map(|metrics| {
                metrics
                    .iter()
                    .filter_map(|metric| {
                        Some(MetricColumn {
                            column: text(metric, "column")?,
                            object_id: text(metric, "object_id")?,
                            object_kind: text(metric, "object_kind").unwrap_or_default(),
                            metric: text(metric, "metric")?,
                            unit: text(metric, "unit"),
                        })
                    })
                    .collect()
            })
            .unwrap_or_default()
    }

    /// The node's id in the manifest (`node2`) from its name.
    pub fn node_id(&self, name: &str) -> Option<String> {
        self.manifest
            .get("nodes")?
            .as_array()?
            .iter()
            .find(|node| node.get("name").and_then(serde_json::Value::as_str) == Some(name))?
            .get("id")?
            .as_str()
            .map(str::to_string)
    }

    /// The column that holds `metric` for the node called `node`.
    pub fn node_column(&self, node: &str, metric: &str) -> Option<String> {
        let id = self.node_id(node)?;
        self.metrics()
            .into_iter()
            .find(|column| column.object_id == id && column.metric == metric)
            .map(|column| column.column)
    }
}
