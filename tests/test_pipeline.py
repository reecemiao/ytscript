from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from fakes import FakeTranscriber, FakeYouTubeClient, make_videos
from ytscript.config import Config
from ytscript.models import Segment
from ytscript.pipeline import Pipeline, select_videos
from ytscript.state import State


def make_config(tmp_path: Path, **kwargs) -> Config:
    defaults = {
        "channel": "@testchannel",
        "language": "en",
        "output_dir": tmp_path / "scripts",
        "state_file": tmp_path / "state.json",
    }
    defaults.update(kwargs)
    return Config(**defaults)


def build(tmp_path: Path, videos, **kwargs):
    client = FakeYouTubeClient(videos)
    transcriber = FakeTranscriber()
    pipeline = Pipeline(make_config(tmp_path, **kwargs), client=client, transcriber=transcriber)
    return pipeline, client, transcriber


def test_select_videos_returns_unseen_oldest_first(tmp_path: Path) -> None:
    videos = make_videos(3)
    state = State(path=tmp_path / "s.json")
    state.record(videos[0].id)
    assert [v.id for v in select_videos(videos, state)] == ["vid002", "vid001"]


def test_first_run_backfills_thirty(tmp_path: Path) -> None:
    pipeline, client, transcriber = build(tmp_path, make_videos(40))
    report = pipeline.run()

    assert client.listed == [("@testchannel", 30)]
    assert report.checked == 30
    assert len(transcriber.calls) == 30
    assert len(list((tmp_path / "scripts").glob("*.txt"))) == 30
    assert len(State.load(tmp_path / "state.json").videos) == 30


def test_later_runs_only_check_the_newest_few(tmp_path: Path) -> None:
    videos = make_videos(10)
    pipeline, client, _ = build(tmp_path, videos, initial_backfill=3, check_limit=5)
    pipeline.run()
    assert client.listed[-1] == ("@testchannel", 3)

    # A newer video appears on the channel.
    fresh = make_videos(1, start=100)
    client.videos = fresh + videos
    report = pipeline.run()

    # The window now covers vid100, the three already-done ones and vid003,
    # which the smaller backfill never reached.
    assert client.listed[-1] == ("@testchannel", 5)
    assert report.checked == 5
    assert report.skipped == ["vid000", "vid001", "vid002"]
    assert len(report.written) == 2
    assert any("vid100" in path for path in report.written)
    assert any("vid003" in path for path in report.written)


def test_catch_up_lists_back_to_the_last_run(tmp_path: Path) -> None:
    videos = make_videos(3)
    pipeline, client, _ = build(tmp_path, videos, initial_backfill=3, check_limit=2)
    pipeline.run()

    # Five uploads since the last run: more than a two-video window can see.
    fresh = make_videos(5, start=100)
    client.videos = fresh + videos
    plain = pipeline.run(dry_run=True)
    assert len(plain.written) == 2

    report = pipeline.run(catch_up=True)
    # 2 -> 4 -> 8, and the eight-video listing reaches vid000.
    assert [limit for _, limit in client.listed[-3:]] == [2, 4, 8]
    assert len(report.written) == 5
    assert report.skipped == ["vid000", "vid001", "vid002"]
    assert not report.catch_up_capped


def test_catch_up_stops_at_the_first_listing_that_knows_a_video(tmp_path: Path) -> None:
    videos = make_videos(3)
    pipeline, client, _ = build(tmp_path, videos, initial_backfill=3, check_limit=2, catch_up=True)
    pipeline.run()
    client.videos = make_videos(1, start=100) + videos

    report = pipeline.run()
    assert client.listed[-1] == ("@testchannel", 2)
    assert len(report.written) == 1


def test_catch_up_counts_a_recorded_failure_as_known(tmp_path: Path) -> None:
    videos = make_videos(2)
    client = FakeYouTubeClient(videos)
    config = make_config(tmp_path, initial_backfill=2, check_limit=1, catch_up=True)
    Pipeline(config, client=client, transcriber=FakeTranscriber(fail_on={"vid000"})).run()
    client.videos = make_videos(1, start=100) + videos

    Pipeline(config, client=client, transcriber=FakeTranscriber()).run(dry_run=True)
    assert client.listed[-2:] == [("@testchannel", 1), ("@testchannel", 2)]


def test_catch_up_gives_up_at_catch_up_limit(tmp_path: Path) -> None:
    pipeline, client, _ = build(
        tmp_path, make_videos(1), initial_backfill=1, check_limit=2, catch_up_limit=5
    )
    pipeline.run()
    client.videos = make_videos(20, start=100)

    report = pipeline.run(catch_up=True, dry_run=True)
    assert [limit for _, limit in client.listed[1:]] == [2, 4, 5]
    assert report.catch_up_capped and len(report.written) == 5


def test_catch_up_leaves_the_first_run_and_an_explicit_limit_alone(tmp_path: Path) -> None:
    pipeline, client, _ = build(tmp_path, make_videos(10), initial_backfill=3, catch_up=True)
    pipeline.run(dry_run=True)
    assert client.listed == [("@testchannel", 3)]

    pipeline.run()
    client.videos = make_videos(10, start=100) + client.videos
    pipeline.run(limit=4, dry_run=True)
    assert client.listed[-1] == ("@testchannel", 4)


def test_run_with_nothing_new_writes_nothing(tmp_path: Path) -> None:
    pipeline, _, transcriber = build(tmp_path, make_videos(2), initial_backfill=2)
    pipeline.run()
    calls = len(transcriber.calls)
    report = pipeline.run()
    assert report.written == []
    assert len(transcriber.calls) == calls


def test_language_is_passed_to_the_backend(tmp_path: Path) -> None:
    pipeline, _, transcriber = build(tmp_path, make_videos(1), language="ja", initial_backfill=1)
    pipeline.run()
    assert transcriber.calls[0][1] == "ja"

    other = tmp_path / "auto"
    pipeline, _, transcriber = build(
        other,
        make_videos(1),
        language="auto",
        initial_backfill=1,
        output_dir=other / "scripts",
        state_file=other / "state.json",
    )
    pipeline.run()
    assert transcriber.calls[0][1] is None


def test_failures_are_reported_and_not_recorded(tmp_path: Path) -> None:
    client = FakeYouTubeClient(make_videos(3))
    transcriber = FakeTranscriber(fail_on={"vid001"})
    pipeline = Pipeline(
        make_config(tmp_path, initial_backfill=3), client=client, transcriber=transcriber
    )
    report = pipeline.run()

    assert [vid for vid, _ in report.failed] == ["vid001"]
    assert len(report.written) == 2
    state = State.load(tmp_path / "state.json")
    assert not state.seen("vid001")
    assert state.seen("vid000") and state.seen("vid002")


def test_failed_video_is_retried_on_the_next_run(tmp_path: Path) -> None:
    client = FakeYouTubeClient(make_videos(2))
    transcriber = FakeTranscriber(fail_on={"vid001"})
    config = make_config(tmp_path, initial_backfill=2, check_limit=2)
    Pipeline(config, client=client, transcriber=transcriber).run()

    healthy = FakeTranscriber()
    report = Pipeline(config, client=client, transcriber=healthy).run()
    assert [call[0].stem for call in healthy.calls] == ["vid001"]
    assert len(report.written) == 1


def test_a_failure_is_written_to_the_state_file(tmp_path: Path) -> None:
    client = FakeYouTubeClient(make_videos(2))
    transcriber = FakeTranscriber(fail_on={"vid001"})
    config = make_config(tmp_path, initial_backfill=2)
    Pipeline(config, client=client, transcriber=transcriber).run()

    entry = State.load(tmp_path / "state.json").failures["vid001"]
    assert entry["attempts"] == 1
    assert entry["title"] == "Episode 1"
    assert entry["url"].endswith("vid001")
    assert "backend exploded" in entry["error"]


def test_retry_failed_picks_up_a_video_outside_the_window(tmp_path: Path) -> None:
    videos = make_videos(6)
    client = FakeYouTubeClient(videos)
    config = make_config(tmp_path, initial_backfill=6, check_limit=2)
    Pipeline(config, client=client, transcriber=FakeTranscriber(fail_on={"vid005"})).run()

    # vid005 is the oldest, so a later run's two-video window no longer covers it.
    healthy = FakeTranscriber()
    plain = Pipeline(config, client=client, transcriber=healthy).run()
    assert plain.written == [] and plain.retried == []

    report = Pipeline(config, client=client, transcriber=healthy).run(retry_failed=True)
    assert report.retried == ["vid005"]
    assert len(report.written) == 1
    state = State.load(tmp_path / "state.json")
    assert state.seen("vid005") and state.failures == {}


def test_retry_failed_can_be_turned_on_in_the_config(tmp_path: Path) -> None:
    client = FakeYouTubeClient(make_videos(3))
    config = make_config(tmp_path, initial_backfill=3, check_limit=1, retry_failed=True)
    Pipeline(config, client=client, transcriber=FakeTranscriber(fail_on={"vid002"})).run()

    report = Pipeline(config, client=client, transcriber=FakeTranscriber()).run()
    assert report.retried == ["vid002"]


def test_a_failure_inside_the_window_is_not_queued_twice(tmp_path: Path) -> None:
    client = FakeYouTubeClient(make_videos(2))
    config = make_config(tmp_path, initial_backfill=2, check_limit=2, retry_failed=True)
    Pipeline(config, client=client, transcriber=FakeTranscriber(fail_on={"vid001"})).run()

    healthy = FakeTranscriber()
    report = Pipeline(config, client=client, transcriber=healthy).run()
    assert report.retried == []
    assert [call[0].stem for call in healthy.calls] == ["vid001"]


def test_a_video_is_left_alone_after_retry_max_attempts(tmp_path: Path) -> None:
    client = FakeYouTubeClient(make_videos(3))
    config = make_config(
        tmp_path, initial_backfill=3, check_limit=1, retry_failed=True, retry_max_attempts=2
    )
    broken = FakeTranscriber(fail_on={"vid002"})
    for _ in range(2):
        Pipeline(config, client=client, transcriber=broken).run()
    assert State.load(tmp_path / "state.json").attempts("vid002") == 2

    report = Pipeline(config, client=client, transcriber=broken).run()
    assert report.retried == [] and report.given_up == ["vid002"]

    # An explicit --only-failed run overrules the cap.
    forced = Pipeline(config, client=client, transcriber=broken).run(only_failed=True)
    assert forced.retried == ["vid002"]


def test_only_failed_never_lists_the_channel(tmp_path: Path) -> None:
    client = FakeYouTubeClient(make_videos(2))
    config = make_config(tmp_path, initial_backfill=2)
    Pipeline(config, client=client, transcriber=FakeTranscriber(fail_on={"vid001"})).run()
    listings = len(client.listed)

    healthy = FakeTranscriber()
    report = Pipeline(config, client=client, transcriber=healthy).run(only_failed=True)
    assert len(client.listed) == listings
    assert report.checked == 1 and report.retried == ["vid001"]
    assert [call[0].stem for call in healthy.calls] == ["vid001"]


def test_only_failed_with_nothing_on_the_list_does_nothing(tmp_path: Path) -> None:
    pipeline, client, transcriber = build(tmp_path, make_videos(2))
    report = pipeline.run(only_failed=True)
    assert client.listed == [] and transcriber.calls == []
    assert report.checked == 0 and report.written == []


def test_a_retried_members_only_video_is_still_passed_over(tmp_path: Path) -> None:
    videos = _with_members_only(make_videos(2), 1)
    config = make_config(
        tmp_path,
        initial_backfill=2,
        include_members_only=True,
        cookies_file=tmp_path / "cookies.txt",
    )
    client = FakeYouTubeClient(videos)
    Pipeline(config, client=client, transcriber=FakeTranscriber(fail_on={"vid001"})).run()
    assert State.load(tmp_path / "state.json").failures["vid001"]["members_only"] is True

    # The membership lapses: the failure is on record but must not be downloaded again.
    signed_out = make_config(tmp_path, initial_backfill=2, retry_failed=True)
    report = Pipeline(signed_out, client=client, transcriber=FakeTranscriber()).run(
        only_failed=True
    )
    assert report.retried == [] and report.members_only == ["vid001"]


def test_dry_run_downloads_nothing(tmp_path: Path) -> None:
    pipeline, client, transcriber = build(tmp_path, make_videos(2), initial_backfill=2)
    report = pipeline.run(dry_run=True)

    assert client.downloaded == [] and transcriber.calls == []
    assert len(report.written) == 2
    assert not (tmp_path / "state.json").exists()


def test_explicit_limit_overrides_the_configured_one(tmp_path: Path) -> None:
    pipeline, client, _ = build(tmp_path, make_videos(10), initial_backfill=30)
    pipeline.run(limit=2)
    assert client.listed == [("@testchannel", 2)]


def test_multiple_output_formats_and_audio_cleanup(tmp_path: Path) -> None:
    pipeline, _, _ = build(
        tmp_path,
        make_videos(1),
        initial_backfill=1,
        output_formats=("txt", "json"),
        timestamps=True,
    )
    pipeline.run()

    scripts = sorted(p.name for p in (tmp_path / "scripts").iterdir())
    assert scripts == ["2024-05-01_Episode-0_vid000.json", "2024-05-01_Episode-0_vid000.txt"]
    payload = json.loads((tmp_path / "scripts" / scripts[0]).read_text(encoding="utf-8"))
    assert payload["backend"] == "fake"
    assert "[00:00:00]" in (tmp_path / "scripts" / scripts[1]).read_text(encoding="utf-8")


def test_keep_audio_leaves_the_file_behind(tmp_path: Path) -> None:
    pipeline, _, _ = build(tmp_path, make_videos(1), initial_backfill=1, keep_audio=True)
    pipeline.run()
    assert (tmp_path / "scripts" / "audio" / "vid000.m4a").is_file()


def _with_members_only(videos, index: int):
    marked = list(videos)
    marked[index] = replace(marked[index], members_only=True)
    return marked


def test_members_only_videos_are_skipped_by_default(tmp_path: Path) -> None:
    videos = _with_members_only(make_videos(3), 1)
    pipeline, client, _ = build(tmp_path, videos)
    report = pipeline.run()

    assert report.checked == 3
    assert report.members_only == ["vid001"]
    assert client.downloaded == ["vid002", "vid000"]
    # Not done, but noted, so it comes back the day the membership starts.
    state = State.load(tmp_path / "state.json")
    assert "vid001" not in state.videos
    assert state.members_only["vid001"]["title"] == "Episode 1"


def test_members_only_videos_are_taken_when_signed_in(tmp_path: Path) -> None:
    videos = _with_members_only(make_videos(3), 1)
    pipeline, client, _ = build(
        tmp_path,
        videos,
        include_members_only=True,
        cookies_file=tmp_path / "cookies.txt",
    )
    report = pipeline.run()

    assert report.members_only == []
    assert sorted(client.downloaded) == ["vid000", "vid001", "vid002"]


def _signed_in(tmp_path: Path, **kwargs) -> Config:
    return make_config(
        tmp_path, include_members_only=True, cookies_file=tmp_path / "cookies.txt", **kwargs
    )


def test_turning_members_only_on_takes_every_one_skipped_before(tmp_path: Path) -> None:
    # vid002 and vid004 are members-only; the first run skips them.
    videos = _with_members_only(_with_members_only(make_videos(6), 2), 4)
    client = FakeYouTubeClient(videos)
    config = make_config(tmp_path, initial_backfill=6, check_limit=2)
    Pipeline(config, client=client, transcriber=FakeTranscriber()).run()
    assert sorted(State.load(tmp_path / "state.json").members_only) == ["vid002", "vid004"]

    # Ten uploads later both have long left the two-video window.
    client.videos = make_videos(10, start=100) + videos
    Pipeline(config, client=client, transcriber=FakeTranscriber()).run(limit=10)

    signed_in = _signed_in(tmp_path, initial_backfill=6, check_limit=2)
    client.downloaded.clear()
    report = Pipeline(signed_in, client=client, transcriber=FakeTranscriber()).run()

    assert client.listed[-1] == ("@testchannel", 2)
    assert report.members_only_backlog == ["vid004", "vid002"]  # oldest first
    assert client.downloaded == ["vid004", "vid002"]
    state = State.load(tmp_path / "state.json")
    assert state.seen("vid002") and state.seen("vid004")
    assert state.members_only == {}

    # Done is done: the next run has nothing left to pick up.
    again = Pipeline(signed_in, client=client, transcriber=FakeTranscriber()).run()
    assert again.members_only_backlog == []


def test_a_backlog_video_still_in_the_window_is_taken_once(tmp_path: Path) -> None:
    videos = _with_members_only(make_videos(3), 0)
    client = FakeYouTubeClient(videos)
    Pipeline(
        make_config(tmp_path, initial_backfill=3), client=client, transcriber=FakeTranscriber()
    ).run()

    client.downloaded.clear()
    report = Pipeline(
        _signed_in(tmp_path, check_limit=3), client=client, transcriber=FakeTranscriber()
    ).run()
    assert client.downloaded == ["vid000"]
    assert report.members_only_backlog == []


def test_a_backlog_video_that_fails_moves_to_the_failure_list(tmp_path: Path) -> None:
    videos = _with_members_only(make_videos(4), 3)
    client = FakeYouTubeClient(videos)
    Pipeline(
        make_config(tmp_path, initial_backfill=4), client=client, transcriber=FakeTranscriber()
    ).run()

    signed_in = _signed_in(tmp_path, check_limit=1)
    failing = FakeTranscriber(fail_on={"vid003"})
    report = Pipeline(signed_in, client=client, transcriber=failing).run()
    assert report.members_only_backlog == ["vid003"]
    state = State.load(tmp_path / "state.json")
    assert state.members_only == {}
    assert state.failures["vid003"]["members_only"] is True

    # From here it waits for --retry-failed like any other failure.
    report = Pipeline(signed_in, client=client, transcriber=FakeTranscriber()).run()
    assert report.members_only_backlog == [] and report.retried == []
    report = Pipeline(signed_in, client=client, transcriber=FakeTranscriber()).run(
        retry_failed=True
    )
    assert report.retried == ["vid003"]


def test_only_failed_leaves_the_members_only_backlog_alone(tmp_path: Path) -> None:
    videos = _with_members_only(make_videos(2), 1)
    client = FakeYouTubeClient(videos)
    Pipeline(
        make_config(tmp_path, initial_backfill=2), client=client, transcriber=FakeTranscriber()
    ).run()

    client.downloaded.clear()
    report = Pipeline(_signed_in(tmp_path), client=client, transcriber=FakeTranscriber()).run(
        only_failed=True
    )
    assert client.downloaded == [] and report.members_only_backlog == []
    assert "vid001" in State.load(tmp_path / "state.json").members_only


def test_a_dry_run_notes_nothing(tmp_path: Path) -> None:
    videos = _with_members_only(make_videos(2), 1)
    pipeline, _, _ = build(tmp_path, videos, initial_backfill=2)
    report = pipeline.run(dry_run=True)
    assert report.members_only == ["vid001"]
    assert not (tmp_path / "state.json").exists()


def _legacy_state(tmp_path: Path, done: list[str]) -> None:
    """A version 2 state file: it passed members-only videos over without noting them."""
    payload = {
        "version": 2,
        "channel": "@testchannel",
        "videos": {video_id: {"transcribed_at": "2024-05-01T00:00:00+00:00"} for video_id in done},
        "failures": {},
    }
    (tmp_path / "state.json").write_text(json.dumps(payload), encoding="utf-8")


def test_an_old_state_file_is_swept_back_to_the_oldest_video_it_knows(tmp_path: Path) -> None:
    # Twelve videos; the old runs reached vid007. Members-only: vid001 and vid005 inside
    # that stretch, and vid009 beyond it, which no run ever listed.
    videos = make_videos(12)
    for index in (1, 5, 9):
        videos = _with_members_only(videos, index)
    _legacy_state(tmp_path, [v.id for v in videos[:8] if not v.members_only])
    client = FakeYouTubeClient(videos)

    report = Pipeline(
        _signed_in(tmp_path, check_limit=2), client=client, transcriber=FakeTranscriber()
    ).run()

    # Six ids on record: the sweep lists 6, then 12, which takes in vid007.
    assert client.listed == [("@testchannel", 2), ("@testchannel", 6), ("@testchannel", 12)]
    # vid001 is inside the two-video window, so the listing takes it, not the backlog.
    assert report.members_only_backlog == ["vid005"]
    assert client.downloaded == ["vid005", "vid001"]
    state = State.load(tmp_path / "state.json")
    assert state.members_only_swept and not state.seen("vid009")

    # Once only: the next run lists the usual window and nothing more.
    client.listed.clear()
    Pipeline(
        _signed_in(tmp_path, check_limit=2), client=client, transcriber=FakeTranscriber()
    ).run()
    assert client.listed == [("@testchannel", 2)]


def test_the_sweep_is_remembered_even_when_it_finds_nothing(tmp_path: Path) -> None:
    _legacy_state(tmp_path, ["vid000", "vid001"])
    client = FakeYouTubeClient(make_videos(2))
    Pipeline(_signed_in(tmp_path), client=client, transcriber=FakeTranscriber()).run()
    assert State.load(tmp_path / "state.json").members_only_swept


def test_a_signed_out_run_does_not_sweep(tmp_path: Path) -> None:
    _legacy_state(tmp_path, ["vid000"])
    videos = _with_members_only(make_videos(2), 1)
    client = FakeYouTubeClient(videos)
    Pipeline(make_config(tmp_path), client=client, transcriber=FakeTranscriber()).run()
    assert client.listed == [("@testchannel", 5)]
    state = State.load(tmp_path / "state.json")
    assert not state.members_only_swept and "vid001" in state.members_only


def test_the_video_primes_the_model_with_its_hashtags(tmp_path: Path) -> None:
    videos = [replace(make_videos(1)[0], description="Ignored description\n#AVGO #TSM")]
    pipeline, _, transcriber = build(tmp_path, videos, whisper_initial_prompt="Seed.")
    pipeline.run()
    assert transcriber.prompts == ["Seed.#AVGO #TSM"]
    written = next((tmp_path / "scripts").glob("*.txt")).read_text(encoding="utf-8")
    assert "Hashtags: #AVGO #TSM" in written
    assert "Ignored description" not in written


def test_the_vocabulary_joins_the_prompt_and_fixes_the_text(tmp_path: Path) -> None:
    glossary = tmp_path / "glossary.txt"
    glossary.write_text("对中基金 => 对冲基金\n", encoding="utf-8")
    client = FakeYouTubeClient(make_videos(1))
    transcriber = FakeTranscriber(
        language="zh", segments=[Segment(0.0, 2.0, "对中基金的仓位,很重")]
    )
    config = make_config(tmp_path, language="zh", vocabulary=str(glossary))
    pipeline = Pipeline(config, client=client, transcriber=transcriber)
    pipeline.run()

    assert "对冲基金" in (transcriber.prompts[0] or "")
    written = next((tmp_path / "scripts").glob("*.txt")).read_text(encoding="utf-8")
    assert "对冲基金的仓位，很重" in written


def test_metadata_priming_can_be_turned_off(tmp_path: Path) -> None:
    pipeline, _, transcriber = build(
        tmp_path,
        [replace(make_videos(1)[0], description="#AVGO")],
        language="zh",
        prompt_from_metadata=False,
    )
    pipeline.run()
    assert transcriber.prompts == ["以下是普通话的句子。"]


def test_polish_off_leaves_the_text_exactly_as_recognised(tmp_path: Path) -> None:
    client = FakeYouTubeClient(make_videos(1))
    transcriber = FakeTranscriber(language="zh", segments=[Segment(0.0, 2.0, "重仓,很重")])
    config = make_config(tmp_path, language="zh", polish=False)
    Pipeline(config, client=client, transcriber=transcriber).run()
    written = next((tmp_path / "scripts").glob("*.txt")).read_text(encoding="utf-8")
    assert "重仓,很重" in written
