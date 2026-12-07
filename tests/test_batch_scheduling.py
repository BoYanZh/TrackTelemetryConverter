"""Keep independent conversions parallel when some output names overlap."""

import concurrent.futures
import os
import shutil
import threading
from pathlib import Path

import pytest
from conftest import EXAMPLES, _run_cli_in_process, _write_backup_rcz
from test_batch import _write_root_multistint_rcz

from track_telemetry_converter import cli
from track_telemetry_converter.conversion import ConversionResult


def _copy_csv(path, fixture="racechrono_sample.csv"):
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(Path(EXAMPLES) / fixture, path)
    return path


def _observe_order(monkeypatch, ordered, independent):
    """Require overlapping first/independent work and completed conflict predecessors."""
    paths = list(map(str, ordered))
    independent = str(independent)
    finished = {path: threading.Event() for path in [*paths, independent]}
    predecessors = dict(zip(paths[1:], paths[:-1], strict=True))
    rendezvous = threading.Barrier(2, timeout=10)
    calls = []
    convert = cli.convert_request

    def observed(request):
        source = request.source
        if source in predecessors:
            assert finished[predecessors[source]].is_set(), "conflicting conversion started too soon"
        calls.append(("start", source))
        try:
            if source in (paths[0], independent):
                rendezvous.wait()
            return convert(request)
        finally:
            calls.append(("finish", source))
            finished[source].set()

    monkeypatch.setattr(cli, "convert_request", observed)
    return calls


@pytest.mark.parametrize("force", [False, True])
def test_output_collision_does_not_serialize_unrelated_inputs(tmp_path, monkeypatch, force):
    source, output = tmp_path / "source", tmp_path / "output"
    first = _copy_csv(source / "a" / "session.csv")
    second = _copy_csv(source / "b" / "session.csv", "pbbuddy_sample.csv")
    independent = _copy_csv(source / "c" / "independent.csv")
    calls = _observe_order(monkeypatch, [first, second], independent)
    submitted = []

    class ObservedPool(concurrent.futures.ThreadPoolExecutor):
        def submit(self, fn, *args, **kwargs):
            submitted.append(args)
            return super().submit(fn, *args, **kwargs)

    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", ObservedPool)
    args = [str(source), "AUTO", "--recursive", "--output-dir", str(output), "--jobs", "2"]
    if force:
        args.append("--force")
    result = _run_cli_in_process(args)
    assert result.returncode == 0, result.stdout + result.stderr
    assert ("3 converted, 0 skipped" if force else "2 converted, 1 skipped") in result.stdout
    assert len(submitted) == 3
    assert calls.index(("finish", str(first))) < calls.index(("start", str(second)))
    assert sorted(path.name for path in output.iterdir()) == [
        "independent.ld", "independent.ldx", "session.ld", "session.ldx",
    ]


def _prepared_tasks(directory, options=()):
    args = cli.build_parser().parse_args([str(directory), "AUTO", *options])
    files = sorted(str(path) for path in directory.iterdir())
    args._protected_sources = frozenset(os.path.normcase(os.path.realpath(path)) for path in files)
    args._protected_file_ids = frozenset()
    tasks = []
    for index, path in enumerate(files, 1):
        prepared = cli._batch_prepare_file(args, path, True, args.output_dir, [], [])
        assert prepared is not None
        file_args, detected, notice = prepared
        assert notice is None
        tasks.append((index, path, file_args, detected))
    return args, tasks


def test_transitive_conflicts_keep_sorted_order_with_independent_work(tmp_path, monkeypatch):
    paths = [_copy_csv(tmp_path / f"{stem}.csv") for stem in "abcd"]
    args, tasks = _prepared_tasks(tmp_path)
    # B bridges two groups: A and C never write the same target themselves.
    targets = {"a": ["x.ld"], "b": ["x.ld", "y.ld"], "c": ["y.ld"], "d": ["z.ld"]}
    monkeypatch.setattr(cli, "_batch_output_sets", lambda _args, path, *_: [
        ([str(tmp_path / target) for target in targets[Path(path).stem]], None, None),
    ])
    groups = cli._batch_output_groups(tasks, None, False)
    assert groups is not None
    assert [[task[0] for task in group] for group in groups] == [[1, 2, 3], [4]]
    calls = _observe_order(monkeypatch, paths[:3], paths[3])
    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", concurrent.futures.ThreadPoolExecutor)
    results = list(cli._batch_scheduled_results(args, tasks, 2, False))
    assert all(record[3].status == "success" for record in results)
    for before, after in zip(paths[:2], paths[1:3], strict=True):
        assert calls.index(("finish", str(before))) < calls.index(("start", str(after)))


@pytest.mark.parametrize("backup", [False, True])
@pytest.mark.parametrize("force", [False, True])
def test_fanout_conflict_leaves_independent_conversion_parallel(tmp_path, monkeypatch, backup, force):
    source, output = tmp_path / "source", tmp_path / "output"
    source.mkdir()
    archive = source / "a.rcz"
    (_write_backup_rcz if backup else _write_root_multistint_rcz)(archive)
    stem = "session_20260101_1000" if backup else "a_stint0"
    conflicting = _copy_csv(source / f"{stem}.csv")
    independent = _copy_csv(source / "z.csv")
    calls = _observe_order(monkeypatch, [archive, conflicting], independent)
    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", concurrent.futures.ThreadPoolExecutor)
    args = [str(source), "AUTO", "--output-dir", str(output), "--jobs", "2"]
    if backup:
        args += ["--session", "all"]
    if force:
        args.append("--force")
    result = _run_cli_in_process(args)
    assert result.returncode == 0, result.stdout + result.stderr
    assert ("3 converted, 0 skipped" if force else "2 converted, 1 skipped") in result.stdout
    assert calls.index(("finish", str(archive))) < calls.index(("start", str(conflicting)))
    assert len(list(output.glob("*.ld"))) == (4 if backup else 3)


@pytest.mark.parametrize("failure", ["failed", "skipped", "exception"])
def test_completed_failure_or_skip_releases_next_conflicting_task(tmp_path, monkeypatch, failure):
    source, output = tmp_path / "source", tmp_path / "output"
    first = _copy_csv(source / "a" / "session.csv")
    second = _copy_csv(source / "b" / "session.csv")
    independent = _copy_csv(source / "c" / "independent.csv")

    def convert(request):
        if request.source == str(first):
            if failure == "exception":
                raise RuntimeError("worker failed")
            return ConversionResult(status="failed" if failure == "failed" else "skipped")
        return ConversionResult(status="success")

    monkeypatch.setattr(cli, "convert_request", convert)
    calls = _observe_order(monkeypatch, [first, second], independent)
    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", concurrent.futures.ThreadPoolExecutor)
    result = _run_cli_in_process([
        str(source), "AUTO", "--recursive", "--output-dir", str(output), "--jobs", "2",
    ])
    assert result.returncode == (0 if failure == "skipped" else 1), result.stdout + result.stderr
    assert ("2 converted, 1 skipped, 0 failed" if failure == "skipped" else
            "2 converted, 0 skipped, 1 failed") in result.stdout
    assert calls.index(("finish", str(first))) < calls.index(("start", str(second)))


def test_unknown_output_plan_falls_back_to_serial_without_losing_protection(tmp_path, monkeypatch):
    for stem in "abc":
        _copy_csv(tmp_path / f"{stem}.csv")
    args, tasks = _prepared_tasks(tmp_path)
    output_sets = cli._batch_output_sets

    def unknown(file_args, path, *rest):
        if Path(path).stem == "b":
            raise ValueError("cannot determine fanout")
        return output_sets(file_args, path, *rest)

    def forbidden_pool(**_kwargs):
        pytest.fail("unknown write set must not be run concurrently")

    active = False
    seen = []

    def convert(request):
        nonlocal active
        assert not active
        active = True
        assert request.options._protected_sources is args._protected_sources
        seen.append(request.source)
        active = False
        return ConversionResult(status="success")

    monkeypatch.setattr(cli, "_batch_output_sets", unknown)
    monkeypatch.setattr(cli, "convert_request", convert)
    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", forbidden_pool)
    results = list(cli._batch_scheduled_results(args, tasks, 2, False))
    assert seen == [task[1] for task in tasks]
    assert len(results) == 3


def test_skipped_backup_does_not_enter_scheduling_plan(tmp_path, monkeypatch):
    _write_backup_rcz(tmp_path / "backup.rcz")
    for stem in "ab":
        _copy_csv(tmp_path / f"{stem}.csv")
    output_sets = cli._batch_output_sets

    def checked(file_args, path, *rest, **kwargs):
        if not kwargs.get("all_auxiliary"):
            assert not path.endswith(".rcz"), "skipped backup is not a runnable task"
        return output_sets(file_args, path, *rest, **kwargs)

    monkeypatch.setattr(cli, "_batch_output_sets", checked)
    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", concurrent.futures.ThreadPoolExecutor)
    result = _run_cli_in_process([str(tmp_path), "AUTO", "--jobs", "2"])
    assert result.returncode == 0, result.stdout + result.stderr
    assert "2 converted, 1 skipped" in result.stdout
    assert "Batch parallel mode" in result.stdout


@pytest.mark.parametrize("extension", ["csv", "vbo", "dlap", "gpx", "kml"])
def test_auxiliary_only_and_symlink_alias_conflicts_are_grouped(tmp_path, monkeypatch, extension):
    for stem in "abc":
        _copy_csv(tmp_path / f"{stem}.csv")
    args, tasks = _prepared_tasks(tmp_path, [f"--{extension}"])
    shared = tmp_path / f"shared.{extension}"
    shared.touch()
    alias = tmp_path / f"alias.{extension}"
    try:
        alias.symlink_to(shared)
    except OSError as exc:
        pytest.skip(f"cannot create symlink: {exc}")
    output_sets = cli._batch_output_sets

    def planned(file_args, path, *rest):
        sets = output_sets(file_args, path, *rest)
        if Path(path).stem in ("a", "b"):
            for targets, _, _ in sets:
                targets[-1] = str(shared if Path(path).stem == "a" else alias)
        return sets

    monkeypatch.setattr(cli, "_batch_output_sets", planned)
    groups = cli._batch_output_groups(tasks, args.output_dir, False)
    assert groups is not None
    assert [[task[0] for task in group] for group in groups] == [[1, 2], [3]]


@pytest.mark.parametrize("independent, expected", [(2, 2), (62, 61 if os.name == "nt" else 62)])
def test_pool_size_respects_independent_queues_and_os_limit(tmp_path, monkeypatch, independent, expected):
    for i in range(independent + 1):
        _copy_csv(tmp_path / f"run{i:02}.csv")
    args, tasks = _prepared_tasks(tmp_path)
    # One colliding pair and zero or more singletons alongside it.
    monkeypatch.setattr(cli, "_batch_output_groups", lambda *_: [tasks[:2], *([task] for task in tasks[2:])])
    sizes = []

    class InlinePool:
        def __init__(self, *, max_workers, initializer, initargs):
            sizes.append(max_workers)
            initializer(*initargs)

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def submit(self, worker, task):
            future = concurrent.futures.Future()
            future.set_result(worker(task))
            return future

    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", InlinePool)
    monkeypatch.setattr(cli, "convert_request", lambda _request: ConversionResult(status="success"))
    assert len(list(cli._batch_scheduled_results(args, tasks, 62, False))) == len(tasks)
    assert sizes == [expected]


@pytest.mark.skipif(os.name != "nt", reason="Windows may allocate DOS aliases as files are created")
@pytest.mark.parametrize("force", [False, True])
def test_new_dos_short_name_alias_preserves_serial_order(tmp_path, monkeypatch, force):
    source, output = tmp_path / "source", tmp_path / "output"
    long_name = _copy_csv(source / "a" / "Session_December_track_day.csv")
    short_name = _copy_csv(source / "b" / "SESSIO~1.csv", "pbbuddy_sample.csv")
    unrelated = _copy_csv(source / "c" / "unrelated.csv")
    output.mkdir()
    control = tmp_path / "control"
    args = [str(source), "AUTO", "--recursive", "--output-dir"]
    extra = ["--force"] if force else []
    serial = _run_cli_in_process([*args, str(control), "--jobs", "1", *extra])
    assert serial.returncode == 0, serial.stdout + serial.stderr
    seen = []
    convert = cli.convert_request

    def observe(request):
        seen.append(request.source)
        return convert(request)

    def forbidden_pool(**_kwargs):
        pytest.fail("future DOS short-name aliases cannot be planned as independent outputs")

    monkeypatch.setattr(cli, "convert_request", observe)
    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", forbidden_pool)
    result = _run_cli_in_process([*args, str(output), "--jobs", "2", *extra])
    assert result.returncode == 0, result.stdout + result.stderr
    assert seen == list(map(str, (long_name, short_name, unrelated)))
    # Volume settings determine which aliases exist. On --force, replacing a
    # short-name alias can even remove the long spelling. Match actual serial
    # names and winners instead of assuming either behavior.
    assert sorted(p.name for p in output.iterdir()) == sorted(p.name for p in control.iterdir())
    summary = next(line for line in serial.stdout.splitlines() if line.startswith("Batch complete:"))
    assert summary in result.stdout
    from track_telemetry_converter._vendor.ldparser import ldData

    for path in control.glob("*.ld"):
        expected = ldData.fromfile(str(path)).channs
        actual = ldData.fromfile(str(output / path.name)).channs
        assert [channel.name for channel in actual] == [channel.name for channel in expected]
        for left, right in zip(actual, expected, strict=True):
            assert left.data.tobytes() == right.data.tobytes()


@pytest.mark.parametrize("force", [False, True])
def test_inline_csv_successor_waits_while_new_csv_inputs_are_parallel(tmp_path, monkeypatch, force):
    source, output = tmp_path / "source", tmp_path / "output"
    # CSV's real header can follow a non-telemetry-looking preamble. These
    # filenames deliberately resemble artifacts; names must not select routing.
    telemetry = "metadata\n'Timestamp','GPS Latitude','GPS Longitude'\n0,38,-122\n1,38.001,-122.001\n"
    first = source / "a" / "manifest.csv"
    successor = source / "b" / "manifest.csv"
    independent = source / "c" / "video_record.csv"
    for path, content in [(first, telemetry), (successor, "Time (s),map_x\n0,10\n1,20\n"),
                          (independent, telemetry)]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    calls = _observe_order(monkeypatch, [first, successor], independent)
    convert = cli.convert_request
    threads = {}
    submitted = []

    def observed(request):
        threads[request.source] = threading.get_ident()
        return convert(request)

    class ObservedPool(concurrent.futures.ThreadPoolExecutor):
        def submit(self, fn, *args, **kwargs):
            submitted.append(args[0][1])
            return super().submit(fn, *args, **kwargs)

    monkeypatch.setattr(cli, "convert_request", observed)
    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", ObservedPool)
    options = ["--force"] if force else []
    result = _run_cli_in_process([
        str(source), "AUTO", "--recursive", "--output-dir", str(output), "--jobs", "14", *options,
    ])
    assert result.returncode == 0, result.stdout + result.stderr
    assert "2 converted, 1 skipped, 0 failed" in result.stdout
    assert sorted(submitted) == sorted(map(str, (first, independent)))
    assert threads[str(successor)] == threading.get_ident()
    assert calls.index(("finish", str(first))) < calls.index(("start", str(successor)))


@pytest.mark.parametrize("force", [False, True])
def test_gpsless_csv_rerun_uses_real_conversion_without_starting_pool(tmp_path, monkeypatch, force):
    # Include both fallback first-row schemas and a dynamically located header.
    contents = [
        "file_id,url\nabc,https://example.com/a\n",
        "video_t,map_x,map_y\n0,10,20\n1,11,21\n",
        "metadata\n'Time','Throttle Pos'\n0,10\n1,20\n",
    ]
    for index, content in enumerate(contents):
        (tmp_path / f"artifact{index}.csv").write_text(content, encoding="utf-8")
    args, tasks = _prepared_tasks(tmp_path, ["--force"] if force else [])
    convert = cli.convert_request
    requests = []

    def observed(request):
        assert request.options._protected_sources is args._protected_sources
        requests.append(request)
        return convert(request)

    def forbidden_pool(**_kwargs):
        pytest.fail("GPS-less CSV schemas must not pay process-pool startup")

    monkeypatch.setattr(cli, "convert_request", observed)
    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", forbidden_pool)
    records = list(cli._batch_scheduled_results(args, tasks, 14, False))
    assert [request.source for request in requests] == [task[1] for task in tasks]
    assert all(record[3].error and record[3].error["code"] == "NO_VALID_TELEMETRY" for record in records)
    assert all(record[3].status == "skipped" for record in records)
    assert not list(tmp_path.glob("*.ld*"))


def test_existing_outputs_rerun_does_not_start_pool_or_parse(tmp_path, monkeypatch):
    for stem in "abc":
        _copy_csv(tmp_path / f"{stem}.csv")
    args, tasks = _prepared_tasks(tmp_path)
    for stem in "abc":
        (tmp_path / f"{stem}.ldx").write_text("existing output", encoding="utf-8")
    convert = cli.convert_request
    seen = []

    def observed(request):
        seen.append(request.source)
        return convert(request)

    def forbidden_pool(**_kwargs):
        pytest.fail("already blocked outputs must not pay process-pool startup")

    def forbidden_load(*_args, **_kwargs):
        pytest.fail("real conversion must retain the existing-output preparse guard")

    monkeypatch.setattr(cli, "convert_request", observed)
    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", forbidden_pool)
    monkeypatch.setattr("track_telemetry_converter.conversion.load_log_data", forbidden_load)
    records = list(cli._batch_scheduled_results(args, tasks, 14, False))
    assert seen == [task[1] for task in tasks]
    assert all(record[3].error and record[3].error["code"] == "OUTPUT_EXISTS" for record in records)


def test_shared_csv_header_preserves_metadata_overlong_and_duplicate_columns(tmp_path, capsys):
    from track_telemetry_converter.log import DataLog
    from track_telemetry_converter.parsers.csv_parser import _csv_header

    long_name = "metadata_column_" + "x" * 40
    content = (
        "GPS Latitude,GPS Longitude are only metadata\n\n"
        f"'Timestamp','value','{long_name}','value','GPS Latitude','GPS Longitude'\n"
        "0,10,20,30,38,-122\n1,11,21,31,38.001,-122.001\n"
    )
    path = tmp_path / "header.csv"
    path.write_text(content, encoding="utf-8")
    with path.open(encoding="utf-8") as stream:
        assert _csv_header(stream) == (2, ["value", long_name, "value", "GPS Latitude", "GPS Longitude"])
    assert capsys.readouterr().out == "", "the shared header seam must be pure"
    log = DataLog()
    log.from_csv_log(content.splitlines(keepends=True))
    assert "Ignoring over-long CSV column" in capsys.readouterr().out
    assert list(log.channels) == ["value", "GPS Latitude", "GPS Longitude"]
    # Preserve the existing compacted-column mapping and duplicate-last winner.
    assert list(log.channels["value"].values) == [20, 21]
    assert list(log.channels["GPS Latitude"].values) == [30, 31]
    assert list(log.channels["GPS Longitude"].values) == [38, 38.001]
    args, tasks = _prepared_tasks(tmp_path)
    assert not cli._batch_inline_hint(tasks[0], args.output_dir, False)


@pytest.mark.parametrize("unavailable", ["nonregular", "unreadable"])
def test_uncertain_csv_routing_keeps_real_worker_results(tmp_path, monkeypatch, unavailable):
    for stem in "abc":
        (tmp_path / f"{stem}.csv").write_text(
            "Timestamp,GPS Latitude,GPS Longitude\n0,38,-122\n1,38.001,-122.001\n",
            encoding="utf-8",
        )
    args, tasks = _prepared_tasks(tmp_path)
    bad_path = tasks[0][1]
    if unavailable == "nonregular":
        Path(bad_path).unlink()
        Path(bad_path).mkdir()
    else:
        real_open = open

        def unavailable_probe(path, *args, **kwargs):
            if path == bad_path:
                raise PermissionError("header probe denied")
            return real_open(path, *args, **kwargs)

        # Only deny the scheduler's speculative read; real conversion remains
        # authoritative and still works if the transient probe error clears.
        monkeypatch.setattr(cli, "open", unavailable_probe, raising=False)
    assert not cli._batch_inline_hint(tasks[0], args.output_dir, False)
    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", concurrent.futures.ThreadPoolExecutor)
    records = list(cli._batch_scheduled_results(args, tasks, 2, False))
    assert sorted(record[0] for record in records) == [1, 2, 3]
    result = next(record[3] for record in records if record[1] == bad_path)
    assert result.status == ("failed" if unavailable == "nonregular" else "success")
    assert sum(record[3].status == "success" for record in records) == (2 if unavailable == "nonregular" else 3)


@pytest.mark.parametrize("invalid", ["option", "protection", "changed_target"])
def test_existing_target_hint_never_invents_skip_or_bypasses_validation(tmp_path, monkeypatch, invalid):
    for stem in "abc":
        _copy_csv(tmp_path / f"{stem}.csv")
    args, tasks = _prepared_tasks(tmp_path)
    for task in tasks:
        target = str(Path(task[1]).with_suffix(".ldx"))
        Path(target).write_text("existing output", encoding="utf-8")
        if invalid == "option":
            task[2].frequency = "not-a-frequency"
        elif invalid == "protection":
            task[2]._protected_sources = args._protected_sources | {os.path.normcase(os.path.realpath(target))}
    convert = cli.convert_request
    seen = []

    def observed(request):
        seen.append(request.source)
        if invalid == "changed_target":
            Path(request.source).with_suffix(".ldx").unlink()
        return convert(request)

    def forbidden_pool(**_kwargs):
        pytest.fail("the scheduling hint must route these tasks to real parent conversions")

    monkeypatch.setattr(cli, "convert_request", observed)
    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", forbidden_pool)
    records = list(cli._batch_scheduled_results(args, tasks, 14, False))
    assert seen == [task[1] for task in tasks]
    assert all(record[3].status == ("success" if invalid == "changed_target" else "failed") for record in records)
    assert all(not record[3].error or record[3].error["code"] != "OUTPUT_EXISTS" for record in records)


@pytest.mark.parametrize("backup", [False, True])
def test_blocked_fanout_and_csv_artifacts_need_no_pool(tmp_path, monkeypatch, backup):
    (_write_backup_rcz if backup else _write_root_multistint_rcz)(tmp_path / "archive.rcz")
    (tmp_path / "artifact.csv").write_text("video_t,map_x\n0,10\n1,20\n", encoding="utf-8")
    args, tasks = _prepared_tasks(tmp_path, ["--session", "all"])
    for task in tasks:
        if task[3] == "RCZ":
            for targets, _, _ in cli._batch_output_sets(task[2], task[1], args.output_dir, True):
                Path(targets[1]).parent.mkdir(parents=True, exist_ok=True)
                Path(targets[1]).write_text("existing output", encoding="utf-8")

    def forbidden_pool(**_kwargs):
        pytest.fail("fully blocked fanout and GPS-less CSVs require no workers")

    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", forbidden_pool)
    records = list(cli._batch_scheduled_results(args, tasks, 14, True))
    errors = [record[3].error for record in records]
    assert all(error is not None for error in errors)
    assert sorted(error["code"] for error in errors if error is not None) == ["NO_VALID_TELEMETRY", "OUTPUT_EXISTS"]
    assert all(record[3].status == "skipped" for record in records)


def test_broken_pool_releases_inline_successor_to_real_protected_conversion(tmp_path, monkeypatch):
    for stem in "ac":
        _copy_csv(tmp_path / f"{stem}.csv")
    (tmp_path / "b.csv").write_text("Time,map_x\n0,10\n1,20\n", encoding="utf-8")
    args, tasks = _prepared_tasks(tmp_path)
    monkeypatch.setattr(cli, "_batch_output_groups", lambda *_: [tasks[:2], tasks[2:]])
    convert = cli.convert_request
    seen = []

    def observed(request):
        assert request.options._protected_sources is args._protected_sources
        seen.append(request.source)
        return convert(request)

    class BrokenPool:
        def __init__(self, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def submit(self, _worker, _task):
            raise concurrent.futures.BrokenExecutor("worker terminated")

    monkeypatch.setattr(cli, "convert_request", observed)
    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", BrokenPool)
    records = list(cli._batch_scheduled_results(args, tasks, 2, False))
    assert seen == [tasks[1][1]]
    assert [record[0] for record in records].index(1) < [record[0] for record in records].index(2)
    assert sorted(record[3].status for record in records) == ["failed", "failed", "skipped"]
    inline_error = next(record[3] for record in records if record[0] == 2).error
    assert inline_error is not None
    assert inline_error["code"] == "NO_VALID_TELEMETRY"
    assert all(record[3].error and record[3].error["stage"] == "batch.worker" for record in records if record[3].status == "failed")


def test_broken_pool_records_unsent_successors_instead_of_aborting_batch(tmp_path, monkeypatch):
    for stem in "abc":
        _copy_csv(tmp_path / f"{stem}.csv")
    args, tasks = _prepared_tasks(tmp_path)
    monkeypatch.setattr(cli, "_batch_output_groups", lambda *_: [tasks[:2], tasks[2:]])

    class BrokenPool:
        def __init__(self, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def submit(self, _worker, _task):
            raise concurrent.futures.BrokenExecutor("worker terminated")

    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", BrokenPool)
    results = list(cli._batch_scheduled_results(args, tasks, 2, False))
    assert sorted(record[0] for record in results) == [1, 2, 3]
    for *_, result in results:
        assert result.status == "failed"
        assert result.error is not None
        assert result.error["stage"] == "batch.worker"
