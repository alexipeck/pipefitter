//! Reading the CSV telemetry log back with `pipefitter::telemetry_log`.

use pipefitter::telemetry_log::TelemetryLog;
use pipefitter::{NodeContext, PipefitterConfig, TelemetryLogConfig, inline_node};
use std::time::{Duration, Instant};

fn config() -> PipefitterConfig {
    PipefitterConfig::default().sample_interval(Duration::from_millis(2))
}

fn spin(micros: u64) {
    let until = Instant::now() + Duration::from_micros(micros);
    while Instant::now() < until {
        std::hint::spin_loop();
    }
}

#[test]
fn telemetry_log_reads_back_what_a_run_wrote() {
    let path = std::env::temp_dir().join(format!("pipefitter_log_read_{}.csv", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let mut builder = pipefitter::PipelineGraphBuilder::<u64, String>::new();
    let work = pipefitter::IntoNodeSpec::into_node_spec(inline_node(
        "work",
        || -> Result<(), String> { Ok(()) },
        |_: &mut (), x: u64, ctx: &mut NodeContext<u64, String>| {
            spin(200);
            ctx.emit(x);
            Ok(())
        },
    ))
    .scalable_threads(1, 2);
    let input = builder.input();
    let output = builder.add_node(input, work);
    let config = config().csv_telemetry(TelemetryLogConfig::new(&path).interval(Duration::from_millis(5)));
    let pipefitter = pipefitter::Pipefitter::start(config, builder.finish(output)).unwrap();
    pipefitter.run_all(0..1_000u64).unwrap();

    let log = TelemetryLog::read(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(log.columns[0], "elapsed_ms");
    assert!(log.rows.len() >= 3, "only {} rows", log.rows.len());
    let elapsed = log.numbers("elapsed_ms").unwrap();
    assert!(elapsed.windows(2).all(|pair| pair[0] <= pair[1]), "time goes forwards");

    let threads = log.node_column("work", "active_threads").expect("a column for work's workers");
    let workers = log.numbers(&threads).unwrap();
    assert!(workers.iter().all(|w| (0.0..=2.0).contains(w)), "{workers:?}");
    let processed = log.node_column("work", "processed_count").unwrap();
    assert!(log.numbers(&processed).unwrap().iter().any(|count| *count > 0.0));
    assert!(log.node_column("missing", "active_threads").is_none());
    assert!(log.metrics().iter().any(|metric| metric.object_kind == "node"));
}

#[test]
fn telemetry_log_refuses_other_files() {
    let error = TelemetryLog::from_reader("a,b\n1,2\n".as_bytes()).unwrap_err();
    assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);
}

/// Logs written before the library was renamed from Piper stay readable.
#[test]
fn a_log_with_the_old_name_is_read() {
    let log = "# piper-telemetry-log-v2\n# manifest {}\na,b\n1,2\n";
    assert!(TelemetryLog::from_reader(log.as_bytes()).is_ok());
}
