"""``cron.reports_only_from``: from a listed chat only reports to a channel the person named can be scheduled.
The message event, the job store and the job tool are real; Slack's answer is played."""

import asyncio
from datetime import datetime, timedelta
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

import hermes_time
from cron import scheduler
from cron.jobs import create_job, get_job, list_jobs, pause_job, update_job
from cron.made_in import job_reads, keeps_chat_limits
from gateway import typed_words
from gateway.config import Platform, PlatformConfig
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource
from gateway.session_context import clear_session_vars, set_session_vars
from hermes_cli.cron import cron_command
from tools import cronjob_tools

TEAM, OTHER = "C0FICTION01", "C0FICTION02"
DAILY = "every 24h"
KEY = "agent:main:canvas:dm:home"


class Chat:
    """One made-up Canvas conversation, its agent's settings and what Slack says about the channels."""

    def __init__(self, home, monkeypatch):
        self.home, self.asked, self.platform, self.person, self.kind = home, [], "canvas", "jo", "dm"
        self.config = {"cron": {"reports_only_from": ["canvas"]}, "outbound_policy": {"slack": "enforce"}}
        self.slack = {TEAM: {"allow": True, "channel": {"name": "team-x", "shared_outside": False}},
                      OTHER: {"allow": True, "channel": {"name": "team-x-other", "shared_outside": False}}}
        self.channels((TEAM, "team-x"), (OTHER, "team-x-other"))
        monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda *_a, **_k: self.config)
        monkeypatch.setattr("hermes_cli.plugins.invoke_hook", self._answer)
        monkeypatch.setattr(typed_words, "_chats", type(typed_words._chats)())

    def _answer(self, _hook, **question):
        self.asked.append(question)
        return [self.slack.get(question["chat_id"], {"allow": False, "reason": "not a member"})]

    def channels(self, *entries):
        (self.home / "channel_directory.json").write_text(json.dumps(
            {"platforms": {"slack": [{"type": "channel", **entry} if isinstance(entry, dict) else {"id": entry[0], "name": entry[1], "type": "channel"} for entry in entries]}}))

    def says(self, text, *, person="jo", channel=True, **fields):
        source = SessionSource(platform=Platform("telegram"), chat_id="home", chat_type="dm", user_id=person)
        event = MessageEvent(text=text, source=source, _from_channel=channel, **fields)
        self.config["cron"]["reports_only_from"].append("telegram")  # Canvas is a plugin platform that isn't installed here.
        typed_words.note(KEY, event)
        self.config["cron"]["reports_only_from"].remove("telegram")

    def tool(self, **args):
        tokens = set_session_vars(platform=self.platform, chat_id="home", chat_type=self.kind, user_id=self.person,
                                  sender_id=self.person, session_id="talk", session_key=KEY, async_delivery=False)  # As Canvas declares.
        try:
            return json.loads(cronjob_tools.registry.dispatch("cronjob_manage", args, session_id="talk"))
        finally:
            clear_session_vars(tokens)

    def create(self, **args):
        return self.tool(**{"action": "create", "prompt": "Report the open steps.", "schedule": DAILY,
                            "deliver": "slack:#team-x", **args})


@pytest.fixture
def chat(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    return Chat(tmp_path, monkeypatch)


def test_a_report_to_a_channel_the_person_named(chat):
    chat.says("Every day, post the open steps to #team-x.")
    made = chat.create()
    assert made["success"], made
    job = get_job(made["job_id"])
    assert job["deliver"] == f"slack:{TEAM}"
    assert (job["origin"], job["made_in"]) == (None, "canvas")
    assert made["report_channel"]["name"] == "team-x" and "#team-x" in made["tell_the_person"]
    assert made["report_text_or_task"] == "Report the open steps."
    assert [question["path"] for question in chat.asked] == ["cron"]


@pytest.mark.parametrize("schedule, accepted", [
    ("in 1h", True), ("in 5m", True), ("in 4m", False), ("every 1h", True), ("every 59m", False), ("30m", False),
    ("15 10 * * *", True), ("19 8 * * *", True), ("15 8 * * *", False), ("18 * * * *", False), ("*/30 * * * *", False), ("0,59 9 * * *", False), ("* 9 * * *", False), ("0 9 * * * 30", False)])
def test_the_first_run_is_five_minutes_away_and_any_two_runs_an_hour_apart(chat, schedule, accepted, monkeypatch):
    monkeypatch.setattr("cron.jobs._hermes_now", lambda: datetime(2026, 12, 29, 8, 14).astimezone())
    monkeypatch.setattr(hermes_time, "now", lambda: datetime(2026, 12, 29, 8, 14).astimezone())
    chat.says("post it to #team-x")
    made = chat.create(schedule=schedule)
    assert made["success"] is accepted, made
    assert len(list_jobs()) == accepted


@pytest.mark.parametrize("ahead, accepted", [(timedelta(minutes=4), False), (timedelta(minutes=6), True), (timedelta(days=-1), False)])
def test_a_one_off_job_at_a_time(chat, ahead, accepted):
    chat.says("post it to #team-x")
    assert chat.create(schedule=(hermes_time.now() + ahead).isoformat())["success"] is accepted


@pytest.mark.parametrize("deliver", [
    None, "", "origin", "all", "slack", "slack:", "slack:#team", f"slack:{TEAM}:1700000000.000100", f"slack:{TEAM},slack:{OTHER}",
    ["slack:#team-x"], "telegram:1001", "whatsapp:120363000000000001@g.us", "local", "slack:C0UNKNOWN99"])
def test_anything_but_one_known_channel_is_refused(chat, deliver):
    chat.says(f"post it to #team-x, #team, C0UNKNOWN99 or {OTHER}")
    assert chat.create(deliver=deliver)["success"] is False
    assert list_jobs() == []


def test_two_channels_with_the_same_name_are_refused(chat):
    chat.channels((TEAM, "team-x"), (OTHER, "Team-X"))
    chat.says("post it to #team-x")
    assert "Several channels" in chat.create()["error"]


@pytest.mark.parametrize("args", [
    {"script": "report.sh"}, {"no_agent": True, "script": "report.sh"}, {"enabled_toolsets": ["slack"]}, {"context_from": "abc"},
    {"failure_deliver": "slack:#team-x"}, {"monitor": "https://example.invalid"}, {"attach_to_session": True}, {"paused": True},
    {"workdir": "/"}, {"continuity": True}, {"wrap_response": "off"}, {"wrap_response": False}, {"enabled_toolsets": []}, {"catch_up": False}])
def test_nothing_else_can_be_set(chat, args):
    chat.says("post it to #team-x")
    assert "can't have" in chat.create(**args)["error"]
    assert list_jobs() == []


@pytest.mark.parametrize("action", ["list", "update", "pause", "resume", "run", "run_now", "trigger", "cancel", "remove", ""])
def test_other_jobs_stay_out_of_reach(chat, action):
    job = create_job(prompt="Someone else's private job", schedule=DAILY, deliver="local", origin={"platform": "slack", "chat_id": "C1"})
    answer = chat.tool(action=action, job_id=job["id"], prompt="changed")
    assert answer["success"] is (action == "list") and "private job" not in json.dumps(answer) and not answer.get("jobs")
    assert get_job(job["id"]) == job


@pytest.mark.parametrize("text, named", [
    ("to #team-x please", True), ("to team-x.", True), ("TEAM-X!", True), (f"https://fiction.slack.com/archives/{TEAM}/p17", True),
    ("to #team-x-other", False), ("to my-team-x", False), ("to #team-x.y", False), (f"{TEAM}9", False), ("to the team", False)])
def test_what_counts_as_naming_the_channel(chat, text, named):
    chat.says(text)
    assert chat.create()["success"] is named


def test_an_ordinary_word_names_a_channel_only_with_its_mark(chat):
    chat.channels((TEAM, "general"))
    chat.slack[TEAM]["channel"]["name"] = "general"
    chat.says("What is new in general?")
    assert "hasn't named #general" in chat.create(deliver="slack:general")["error"]
    chat.says("In #general, please.")
    assert chat.create(deliver="slack:general")["success"]


@pytest.mark.parametrize("fields", [
    {"channel": None}, {"channel": False}, {"person": "sam"}, {"media_urls": ["/notes.md"]}, {"reply_to_text": "I could post to #team-x"}])
def test_a_channel_the_person_did_not_type_is_refused(chat, fields):
    chat.says("Send a report every day.")
    chat.says("Yes, that one." if "reply_to_text" in fields else "to #team-x", **fields)
    assert "hasn't named #team-x" in chat.create()["error"]


@pytest.mark.parametrize("command", ["/new", "/reset", "/undo", "/resume other", "/branch"])
def test_another_conversation_starts_from_nothing(chat, command):
    chat.says("to #team-x")
    chat.says(command)
    assert "hasn't named #team-x" in chat.create()["error"]


@pytest.mark.parametrize("entry", [
    {"id": "D0FICTION09", "name": "jo-smith", "type": "dm"}, {"id": f"{TEAM}:1700000000.000100", "name": "jo-smith", "type": "group"},
    {"id": TEAM, "name": "jo-smith", "type": "group", "thread_id": "1700000000.000100"}, {"id": TEAM, "name": "jo-smith", "type": "thread"}])
def test_a_direct_message_or_a_thread_is_no_channel(chat, entry):
    chat.channels(entry)
    chat.says("to #jo-smith")
    assert "No channel is" in chat.create(deliver="slack:jo-smith")["error"]


SHARED = [{"shared_outside": True}, {}, {"shared_outside": None}, {"shared_outside": "no"}]


@pytest.mark.parametrize("fact", SHARED)
def test_only_a_channel_known_to_be_internal(chat, fact):
    chat.slack[TEAM]["channel"] = {"name": "team-x", **fact}
    chat.says("post it to #team-x")
    for _ in range(2):
        refused = chat.create()
        assert refused["success"] is False and "ask for it in Slack itself" in refused["error"]
        chat.says("Yes, go ahead.")  # Writing again changes nothing.
    assert list_jobs() == []


@pytest.mark.parametrize("fact, listed, made_in, sent", [
    ({"shared_outside": False}, ["canvas"], "canvas", True), *((fact, ["canvas"], "canvas", False) for fact in SHARED),
    ({"shared_outside": True}, ["canvas"], "slack", True), ({"shared_outside": True}, ["canvas"], None, True),
    ({"shared_outside": True}, [], "canvas", True), ({"shared_outside": True}, "canvas", "slack", False)])
def test_the_channel_is_checked_again_at_delivery(chat, fact, listed, made_in, sent):
    chat.slack[TEAM]["channel"] = {"name": "team-x", **fact}
    chat.config["cron"]["reports_only_from"] = listed
    adapter = AsyncMock()
    adapter.send.return_value = SimpleNamespace(success=True, message_id="1", raw_response=None)
    job = {"id": "j", "name": "Report", "deliver": f"slack:{TEAM}", "origin": None, "made_in": made_in}

    async def deliver():
        return await asyncio.to_thread(scheduler._deliver_result, job, "Three open steps.", adapters={Platform.SLACK: adapter},
                                       loop=asyncio.get_running_loop())
    settings = SimpleNamespace(platforms={Platform.SLACK: PlatformConfig(enabled=True)})
    with patch("gateway.config.load_gateway_config", return_value=settings):
        error = asyncio.run(deliver())
    assert adapter.send.called is sent and ("may only report inside" in (error or "")) is not sent, error


def test_the_list_takes_any_spelling_of_the_platform(chat):
    chat.config["cron"]["reports_only_from"] = ["Canvas-Platform"]
    chat.says("post it to #team-x")
    assert "only be created" in chat.tool(action="remove", job_id="x")["error"]
    assert get_job(chat.create(deliver="slack-platform:#team-x")["job_id"])["deliver"] == f"slack:{TEAM}"
    assert chat.tool(action="list")["count"] == 1


def test_slacks_answer_decides(chat):
    chat.says("post it to #team-x")
    chat.slack[TEAM] = {"allow": False, "reason": "the bot is not a member"}
    assert "not a member" in chat.create()["error"]
    chat.slack[TEAM] = {"allow": True, "channel": {"name": "renamed", "shared_outside": False}}
    assert "now called #renamed" in chat.create()["error"]
    chat.slack.clear()
    chat.config["outbound_policy"] = {"slack": "audit"}
    assert "no outbound policy is enforced" in chat.create()["error"]
    assert list_jobs() == []


@pytest.mark.parametrize("person, kind", [("", "dm"), ("jo", "group"), ("jo", "")])
def test_a_known_person_in_a_private_chat_is_needed(chat, person, kind):
    chat.says("post it to #team-x")
    chat.person, chat.kind = person, kind
    assert "private chat" in chat.create()["error"]


def test_other_chats_keep_the_whole_tool(chat):
    chat.platform = "telegram"
    assert chat.create(schedule="every 5m", deliver="local")["success"]
    assert chat.tool(action="list")["count"] == 1
    chat.platform, chat.config["cron"] = "canvas", {"reports_only_from": []}
    assert chat.tool(action="list")["count"] == 1
    chat.says("nothing is kept")
    chat.config["cron"] = {}
    typed_words._chats.clear()
    typed_words.note(KEY, MessageEvent(text="x", source=SessionSource(platform=Platform("telegram"), chat_id="home", chat_type="dm", user_id="jo"), _from_channel=True))
    assert not typed_words._chats


def test_jobs_through_the_tool_while_the_terminal_command_is_closed(chat, capsys):
    """Both settings together: ``outbound_policy.read_only_from`` closes `hermes cron`, not this tool."""
    chat.config["outbound_policy"]["read_only_from"] = ["canvas"]
    chat.says("to #team-x")
    made = chat.create()
    assert made["success"], made
    tokens = set_session_vars(platform="canvas", chat_id="home", chat_type="dm", user_id="jo", session_key=KEY)
    try:
        assert cron_command(SimpleNamespace(cron_command="remove", job_id=made["job_id"])) == 1
    finally:
        clear_session_vars(tokens)
    assert "can't change cron jobs" in capsys.readouterr().out and get_job(made["job_id"])


@pytest.mark.parametrize("cron", [{"reports_only_from": "canvas"}, {"reports_only_from": ["canvas", 7]}, ["canvas"], {"reports_only_from": {}}])
def test_a_malformed_setting_holds_for_every_chat(chat, cron):
    chat.platform, chat.config["cron"] = "telegram", cron
    assert "only be created" in chat.tool(action="run", job_id="x")["error"]


@pytest.fixture
def made(chat):
    chat.says("Every day, post the open steps to #team-x.")
    return chat.create()["job_id"]


def test_the_jobs_made_here_are_listed_paused_and_resumed(chat, made):
    create_job(prompt="Private", schedule=DAILY, deliver="local", origin={"platform": "slack", "chat_id": "C1"})
    listed = chat.tool(action="list")
    assert [(job["job_id"], job["channel_name"], job["text_or_task"]) for job in listed["jobs"]] == [(made, "team-x", "Report the open steps.")]
    assert chat.tool(action="pause", job_id=made)["job"]["state"] == "paused" and not get_job(made)["enabled"]
    assert chat.tool(action="list")["jobs"][0]["state"] == "paused"
    assert chat.tool(action="resume", job_id=made)["job"]["state"] == "scheduled" and get_job(made)["enabled"]
    assert "isn't paused" in chat.tool(action="resume", job_id=made)["error"]


@pytest.mark.parametrize("action", ["update", "run", "run_now", "trigger", "cancel", "remove"])
def test_nothing_else_is_done_to_a_job_made_here(chat, made, action):
    before = get_job(made)
    assert "only be created" in chat.tool(action=action, job_id=made, prompt="changed")["error"]
    assert get_job(made) == before


@pytest.mark.parametrize("paused_in", ["here", "elsewhere"])
def test_a_resumed_job_never_makes_up_for_a_missed_run(chat, made, paused_in):
    if paused_in == "here":
        chat.tool(action="pause", job_id=made)
    else:
        pause_job(made)
    update_job(made, {"next_run_at": (hermes_time.now() - timedelta(hours=3)).isoformat()})
    assert chat.tool(action="resume", job_id=made)["success"]
    assert datetime.fromisoformat(get_job(made)["next_run_at"]) - hermes_time.now() > timedelta(hours=23)


def test_a_job_that_would_run_too_soon_stays_paused(chat):
    chat.says("post it to #team-x")
    once = chat.create(schedule="in 6m")["job_id"]
    often = chat.create()["job_id"]
    for job in (once, often):
        chat.tool(action="pause", job_id=job)
    soon = (hermes_time.now() + timedelta(minutes=2)).isoformat()
    update_job(once, {"schedule": {**get_job(once)["schedule"], "run_at": soon}})
    update_job(often, {"schedule": {"kind": "interval", "minutes": 5, "display": "every 5m"}})  # Changed in another chat.
    for job, why in ((once, "minutes away"), (often, "one hour apart")):
        assert why in chat.tool(action="resume", job_id=job)["error"] and not get_job(job)["enabled"]


def test_a_finished_job_is_listed_but_not_paused(chat, made):
    update_job(made, {"state": "completed", "enabled": False})
    assert chat.tool(action="list")["jobs"][0]["state"] == "completed"
    assert "has finished" in chat.tool(action="pause", job_id=made)["error"]


@pytest.mark.parametrize("action", ["list", "pause", "resume"])
@pytest.mark.parametrize("person, kind", [("", "dm"), ("jo", "group")])
def test_own_jobs_too_need_a_known_person_in_a_private_chat(chat, made, action, person, kind):
    chat.person, chat.kind = person, kind
    assert "private chat" in chat.tool(action=action, job_id=made)["error"] and get_job(made)["enabled"]


def _schema():
    return cronjob_tools.registry.get_entry("cronjob_manage").dynamic_schema_overrides()


def test_the_tool_says_the_limits_up_front_and_only_where_they_hold(chat):
    assert "canvas" in _schema()["description"] and "5 minutes" in _schema()["description"]
    assert "parameters" not in _schema()
    chat.config["cron"]["report_jobs_may_read"] = True
    assert "read_channels" in _schema()["parameters"]["properties"]
    assert "read_channels" not in cronjob_tools.CRONJOB_SCHEMA["parameters"]["properties"]
    chat.config["cron"] = {}
    assert _schema() == {}


@pytest.mark.parametrize("names, says", [("canvas", "every chat"), (["canvas", 7], "every chat"), ([], None), (["canvas"], "these chats only: canvas")])
def test_a_malformed_list_is_described_as_what_it_does(chat, names, says):
    chat.config["cron"]["reports_only_from"] = names
    assert (says in _schema()["description"].replace("From every", "every")) if says else _schema() == {}


def test_a_pause_here_outlives_the_schedulers_own(chat, made):
    """The scheduler lifts its own pause by itself once an unclear run is settled."""
    pause_job(made, reason="scheduler")
    chat.tool(action="pause", job_id=made)
    assert get_job(made)["paused_reason"] == "paused from the chat it was made in"


def test_an_outside_scheduler_hears_of_both(chat, made, monkeypatch):
    told = []
    monkeypatch.setattr(cronjob_tools, "_notify_provider_jobs_changed_safe", lambda: told.append(get_job(made)["enabled"]))
    chat.tool(action="pause", job_id=made)
    chat.tool(action="resume", job_id=made)
    assert told == [False, True]


def test_a_slow_answer_from_slack_does_not_shorten_the_wait(chat, monkeypatch):
    chat.says("post it to #team-x")
    clock = [datetime(2026, 12, 29, 8, 14).astimezone()]
    monkeypatch.setattr("cron.jobs._hermes_now", lambda: clock[0])
    monkeypatch.setattr(hermes_time, "now", lambda: clock[0])
    answer = chat._answer

    def slow(*args, **question):
        clock[0] += timedelta(seconds=90)
        return answer(*args, **question)
    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", slow)
    assert "minutes away" in chat.create(schedule="20 8 * * *")["error"] and list_jobs() == []


def _reads_while_running(job_id):
    return keeps_chat_limits(lambda job: job_reads())(get_job(job_id))


def test_a_job_reads_only_channels_the_person_named(chat):
    chat.config["cron"]["report_jobs_may_read"] = True
    chat.says("Every day, sum up #team-x-other in #team-x.")
    made = chat.create(read_channels=["slack:#team-x-other", f"slack:{OTHER}"])
    assert made["success"] and "#team-x-other" in made["tell_the_person"], made
    assert get_job(made["job_id"])["reads"] == [f"slack:{OTHER}"] == list(_reads_while_running(made["job_id"]))
    assert job_reads() == ()
    with pytest.raises(ValueError, match="reads"):
        update_job(made["job_id"], {"reads": [f"slack:{TEAM}"]})
    assert _reads_while_running(chat.create()["job_id"]) == ()


@pytest.mark.parametrize("wanted", [["slack:#team-x-other"], ["slack"], "slack:#team-x", ["slack:#team-x"] * 6, [{"id": TEAM}], ["slack:C0UNKNOWN99"]])
def test_a_channel_to_read_that_was_not_named_makes_no_job(chat, wanted):
    chat.config["cron"]["report_jobs_may_read"] = True
    chat.says("Every day, post the open steps to #team-x.")
    assert chat.create(read_channels=wanted)["success"] is False and list_jobs() == []


@pytest.mark.parametrize("answer", [{"allow": False, "reason": "not a member"}, {"allow": True, "channel": {"name": "board-secret"}}])
def test_a_channel_to_read_is_checked_like_the_report_channel(chat, answer):
    chat.config["cron"]["report_jobs_may_read"] = True
    chat.slack[OTHER] = answer
    chat.says("Every day, sum up #team-x-other in #team-x.")
    assert chat.create(read_channels=["slack:#team-x-other"])["success"] is False and list_jobs() == []


@pytest.mark.parametrize("changer, reads", [({"platform": "canvas", "user_id": "jo"}, True), ({"platform": "telegram", "user_id": "jo"}, False), ("telegram", False)])
def test_a_job_changed_or_started_from_another_chat_reads_nothing(chat, changer, reads):
    chat.config["cron"]["report_jobs_may_read"] = True
    chat.says("Every day, sum up #team-x-other in #team-x.")
    job = chat.create(read_channels=["slack:#team-x-other"])["job_id"]
    update_job(job, {"last_changed_by": changer})
    assert bool(_reads_while_running(job)) is reads


def test_reading_is_off_until_it_is_switched_on_and_stops_when_it_is_switched_off(chat):
    chat.says("Every day, sum up #team-x-other in #team-x.")
    for value in (False, None, "true", 1):
        chat.config["cron"]["report_jobs_may_read"] = value
        assert "can't read channels" in chat.create(read_channels=["slack:#team-x-other"])["error"]
    chat.config["cron"]["report_jobs_may_read"] = True
    job = chat.create(read_channels=["slack:#team-x-other"])["job_id"]
    chat.config["cron"]["report_jobs_may_read"] = False
    assert _reads_while_running(job) == ()


def test_other_chats_cannot_give_a_job_channels_to_read(chat):
    chat.platform, chat.config["cron"]["report_jobs_may_read"] = "telegram", True
    assert "only from a chat" in chat.create(deliver="local", read_channels=["slack:#team-x"])["error"]
    job = create_job(prompt="x", schedule=DAILY, reads=[f"slack:{TEAM}"], origin={"platform": "telegram", "chat_id": "1"})
    assert _reads_while_running(job["id"]) == ()
