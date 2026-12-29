"""Where the user's rules stand and the clean-up of a long list
(agent_os/agent/topic_rules.py)."""
import asyncio
import json
import os
import shutil

import pytest

from agent_os.agent import record_reply, topic_record, topic_rules, topic_tidy, topic_views, topics
from tests.unit.test_topics_record import add, do
from tests.unit.test_topics_tidy import Killed, answer, get, killed_after, put, started

RULES = "instructions/user_directives.md"
EN = ("# My rules\n\nThese come from me.\n\n## Talking\n- Be brief.\n  - Also in mails.\n- Never use emojis.\n\n"
      "Some prose between them,\nover two lines.\n\n## Work\n"
      "- Videos are always 4K.\n  - Except drafts:\n    `draft.mp4`\n* a star line\n"
      "1. Tag only on Tuesday (Added 2026-11-03, about releases.)\n"
      "- Do not use any emoji (Added 2026-12-01, about talking.)\n\n> a quote at the end\n")
ZH = ("# 我的规则\n\n下面都是我定的。\n\n- 回答要简短。\n- 视频一律用 4K 导出，不要压缩。\n  - 草稿除外\n"
      "- 只在周二打标签。\n- 不要用表情符号 (Added 2026-12-01.)\n\n最后一段说明。\n")


@pytest.fixture
def ws(tmp_path, monkeypatch):
    monkeypatch.setattr(topics, "ENABLED", True)
    ws = started(str(tmp_path))
    topics.add_notes(ws, "videos", [topics.make_note("Use ffmpeg", before="cutting"), topics.make_note("Clips are long")],
                     title="Making videos", when="Before making a video")
    topics.add_notes(ws, "releasing", [topics.make_note("CI first")], title="Releasing", when="Before a release")
    put(ws, RULES, EN)
    topics.reconcile(ws)
    return ws


def clean(ws, reply, click=True):
    if click:
        topic_rules.start(ws)
    job = topic_tidy.next_job(ws)
    assert job.key == topic_rules.KEY
    ok = asyncio.run(topic_tidy.run_job(ws, job, answer(reply)))
    topic_rules.ended(ws)
    return ok


def number(ws, words):
    topic_rules.start(ws)
    return next(ln.split("]")[0][1:] for ln in topic_tidy.next_job(ws).prompt.split("\n")
                if ln.startswith("[") and words in ln)


def held(ws, name):
    """The text of every note file of a topic."""
    return "\n".join(f.text for f in topics.read_page(ws, name).files)


def leading(ws, name):
    return [(b.fields.get("kind"), topics.words(b)) for b in topics.read_page(ws, name).notes]


# --- the hint --------------------------------------------------------------------

def test_the_hint_shows_past_the_limit_and_comes_back_after_growing_by_half(ws, tmp_path):
    prefs = str(tmp_path / "prefs.md")

    def grow(tokens):                                   # goals and preferences count too
        put(ws, "instructions/project_goals.md", "g" * 4000)
        with open(prefs, "w") as f:
            f.write("p" * 4 * (tokens - topic_rules._size(ws, ("", ""))))
        return topic_rules._size(ws, (prefs, ""))

    def state():
        return topic_rules.card(ws, (prefs, ""))["state"]
    assert grow(5000) == 5000 and state() == ""
    assert grow(5001) == 5001 and state() == "hint"
    topic_rules.dismiss(ws, (prefs, ""))
    assert state() == ""
    grow(7501)
    assert state() == ""
    grow(7502)
    assert state() == "hint"
    assert topic_tidy.next_job(ws) is None              # looking at it starts nothing


def test_no_hint_without_rules_of_the_project_or_with_a_file_that_cannot_be_written(ws):
    put(ws, "instructions/project_goals.md", "g" * 40000)
    assert topic_rules.card(ws)["state"] == "hint"
    put(ws, RULES, "Only prose here.\n")
    assert topic_rules.card(ws)["state"] == ""
    put(ws, RULES, b"- rule \xff\xfe\xfa\x81\n- two\n")
    if not topics.parse_page(topics._read_bytes(topic_rules._path(ws)), "", "").writable:
        assert topic_rules.card(ws)["state"] == ""


def test_nothing_to_move_is_said_and_not_offered_again_until_the_rules_change(ws):
    put(ws, "instructions/project_goals.md", "g" * 40000)
    assert clean(ws, {"move": {}, "repeated": []})
    done = topic_rules.card(ws)
    assert done["state"] == "done" and done["moved"] == [] and done["repeats"] == 0
    assert get(ws, RULES) == EN
    topic_rules.dismiss(ws)
    assert topic_rules.card(ws)["state"] == ""
    put(ws, RULES, EN + "- A new one\n")
    assert topic_rules.card(ws)["state"] == "hint"


# --- the clean-up ------------------------------------------------------------------

def test_rules_move_word_for_word_and_all_other_text_stays(ws):
    put(ws, "instructions/project_goals.md", "# Goals\n- Tag only on Tuesday\n")
    v, t = number(ws, "Videos are"), number(ws, "Tag only")
    a, b = number(ws, "Never use emojis"), number(ws, "Do not use any")
    # The two stand under different headings, but Orbital put the newer one there.
    assert clean(ws, {"move": {v: "videos", t: "releasing", b: "nowhere"}, "repeated": [[int(b), int(a)]]})
    assert get(ws, RULES) == EN.replace(
        "- Videos are always 4K.\n  - Except drafts:\n    `draft.mp4`\n", "").replace(
        "1. Tag only on Tuesday (Added 2026-11-03, about releases.)\n", "").replace("- Never use emojis.\n", "")
    assert leading(ws, "videos") == [("rule", "Videos are always 4K. - Except drafts: `draft.mp4`"),
                                     (None, "Use ffmpeg"), (None, "Clips are long")]
    assert "\n  - Except drafts:\n    `draft.mp4`\n" in held(ws, "videos")
    tag = topics.read_page(ws, "releasing").notes[0]
    assert tag.text == "Tag only on Tuesday (Added 2026-11-03, about releases.)"
    assert tag.fields["kind"] == "rule" and tag.created == "2026-11-03" and tag.id
    assert [x.text for x in topics.read_history(ws, topic_rules.HISTORY).notes] == ["Never use emojis."]
    assert "history/_rules.md" in get(ws, "INDEX.md")
    assert get(ws, "instructions/project_goals.md") == "# Goals\n- Tag only on Tuesday\n"
    card = topic_rules.card(ws)
    assert card["moved"] == [{"topic": "Releasing", "count": 1}, {"topic": "Making videos", "count": 1}] or \
        card["moved"] == [{"topic": "Making videos", "count": 1}, {"topic": "Releasing", "count": 1}]
    assert card["repeats"] == 1


def test_chinese_rules(ws):
    put(ws, RULES, ZH)
    assert clean(ws, {"move": {number(ws, "4K"): "videos"}})
    assert get(ws, RULES) == ZH.replace("- 视频一律用 4K 导出，不要压缩。\n  - 草稿除外\n", "")
    assert leading(ws, "videos")[0] == ("rule", "视频一律用 4K 导出，不要压缩。 - 草稿除外")


def test_without_topics_only_repeats_can_go(tmp_path, monkeypatch):
    monkeypatch.setattr(topics, "ENABLED", True)
    ws = started(str(tmp_path))
    put(ws, "instructions/project_goals.md", "g" * 40000)
    put(ws, RULES, "- One rule\n")
    assert topic_rules.card(ws)["state"] == ""             # nothing a clean-up could do
    put(ws, RULES, "- One rule\n- Other\n- one rule\n")
    assert topic_rules.card(ws)["state"] == "hint"
    assert clean(ws, {"move": {"2": "videos"}, "repeated": [[1, 3]]})
    assert get(ws, RULES) == "- Other\n- one rule\n" and topics.topic_names(ws) == []


def test_exact_twins_leave_one(ws):
    put(ws, RULES, "- Same\n- Other\n- Same\n")
    assert clean(ws, {"repeated": [[1, 3]]})
    assert get(ws, RULES) == "- Other\n- Same\n"


@pytest.mark.parametrize("older,newer", [
    ("- Keep 30 backups\n", "- Keep 10 backups\n"),
    ("- Never touch `a.py`\n", "- Never touch the code\n"),
    ("## Mails\n- Keep it short\n", "## Videos\n- Keep it short\n"),
])
def test_rules_that_only_resemble_each_other_both_stay(ws, older, newer):
    put(ws, RULES, older + newer)
    assert clean(ws, {"move": {}, "repeated": [[1, 2]]})
    assert get(ws, RULES) == older + newer
    assert topics.read_history(ws, topic_rules.HISTORY).notes == []


def test_text_that_is_not_a_whole_rule_is_never_numbered(ws):
    put(ws, RULES, "- Glued\nto this line\n\n- With a gap\n\n  that goes on\n\n```yaml\n- not: a rule\n```\n\n"
                   "<!--\n- switched off\n-->\n\n- Plain one\n")
    topic_rules.start(ws)
    shown = topic_tidy.next_job(ws).prompt
    assert "[1] - Plain one" in shown and "[2]" not in shown.split("The file:")[1]
    assert "- switched off" in shown                      # it is still read as context


@pytest.mark.parametrize("reply", ["no idea", {"move": 3}, {"rules": {}}, ""])
def test_a_useless_answer_changes_nothing(ws, reply):
    assert not clean(ws, reply)
    assert get(ws, RULES) == EN and topic_rules.card(ws)["state"] == "failed"
    assert topic_tidy.next_job(ws) is None                # until the next click


def test_a_stop_between_the_two_writes_leaves_the_rule_in_both_places_then_one(ws):
    v, a, b = (number(ws, w) for w in ("Videos are", "Never use emojis", "Do not use any"))
    reply = {"move": {v: "videos"}, "repeated": [[int(a), int(b)]]}
    start, both = ws + "-start", 0
    shutil.copytree(topics.orbital_dir(ws), start)
    for n in range(60):
        shutil.rmtree(topics.orbital_dir(ws))
        shutil.copytree(start, topics.orbital_dir(ws))
        topic_rules.start(ws)
        with pytest.MonkeyPatch.context() as m:
            count = killed_after(m, n)
            try:
                asyncio.run(topic_tidy.run_job(ws, topic_tidy.next_job(ws), answer(reply)))
            except Killed:
                pass
            finished = count[0] <= n
        history = "".join(x.text for x in topics.read_history(ws, "_rules").notes)
        there = get(ws, RULES), held(ws, "videos")
        for rule in ("Videos are always 4K.", "Never use emojis.", "Do not use any emoji", "Tag only on Tuesday"):
            assert rule in "".join(there) + history, n
        both += all("Videos are always 4K." in t for t in there)
        if topic_rules.asked(ws):                      # the click is done after the restart
            asyncio.run(topic_tidy.run_job(ws, topic_tidy.next_job(ws), answer({
                "move": {v: "videos"} if "Videos are" in get(ws, RULES) else {},
                "repeated": reply["repeated"] if "Never use" in get(ws, RULES) else []})))
        assert "Videos are" not in get(ws, RULES) and "Never use" not in get(ws, RULES)
        assert held(ws, "videos").count("Videos are always 4K.") == 1
        assert get(ws, "topics/history/_rules.md").count("Never use emojis.") == 1
        if finished:
            break
    assert finished and both


HAND = {
    "a rule added": (lambda t: t + "- Typed just now\n", True),
    "prose added": (lambda t: t.replace("Some prose", "Typed just now. Some prose"), True),
    "the rule reworded": (lambda t: t.replace("always 4K", "typed just now 8K"), False),
    "the rule deleted": (lambda t: t.replace("- Videos are always 4K.\n  - Except drafts:\n    `draft.mp4`\n", ""), False),
}


@pytest.mark.parametrize("hand", HAND)
@pytest.mark.parametrize("when", ["while the model thinks", "between the writes"])
def test_a_hand_edit_in_the_middle_survives(ws, monkeypatch, hand, when):
    edit, moves = HAND[hand]
    n = number(ws, "Videos are")
    want = edit(EN)
    topic_rules.start(ws)
    job = topic_tidy.next_job(ws)
    if when.startswith("while"):
        async def ask(_p):
            put(ws, RULES, want)
            return json.dumps({"move": {n: "videos"}})
    else:
        ask = answer({"move": {n: "videos"}})
        take = topic_rules._take_out
        monkeypatch.setattr(topic_rules, "_take_out", lambda *a: (put(ws, RULES, want), take(*a)))
    asyncio.run(topic_tidy.run_job(ws, job, ask))
    rule = "- Videos are always 4K.\n  - Except drafts:\n    `draft.mp4`\n"
    assert get(ws, RULES) == (want.replace(rule, "") if moves else want)
    assert ("Videos are" in held(ws, "videos")) is moves


def test_a_rule_labelled_after_the_question_stays(ws):
    n = number(ws, "Videos are")
    topic_rules.start(ws)
    job = topic_tidy.next_job(ws)
    put(ws, RULES, get(ws, RULES).replace("- Videos are always 4K.\n", "- Videos are always 4K.\n  <!--mem before:cutting-->\n"))
    assert asyncio.run(topic_tidy.run_job(ws, job, answer({"move": {n: "videos"}})))
    assert "before:cutting" in get(ws, RULES) and "Videos are always 4K." not in held(ws, "videos")


def test_an_editor_saving_right_before_the_write_is_read_again(ws, monkeypatch):
    n, replace, once = number(ws, "Videos are"), topics._replace, []

    def meddle(path, *a, **k):
        if path.endswith("user_directives.md") and not once:
            once.append(1)
            put(ws, RULES, EN + "- Typed just now\n")
        return replace(path, *a, **k)
    monkeypatch.setattr(topics, "_replace", meddle)
    assert clean(ws, {"move": {n: "videos"}})
    assert get(ws, RULES).endswith("- Typed just now\n") and "Videos are" not in get(ws, RULES)


def test_an_agent_is_told_that_a_moved_rule_still_applies(ws):
    before = topic_views.collect(ws)
    clean(ws, {"move": {number(ws, "Videos are"): "videos"}})
    said = topic_views.change_text(before, topic_views.collect(ws))
    assert "now reads, in full" in said and topic_views.MOVED_RULES in said
    put(ws, RULES, "")
    assert topic_views.MOVED_RULES in topic_views.change_text(before, topic_views.collect(ws))


# --- recording ----------------------------------------------------------------------

SAID = ["For videos: always 4K, please. never  use emojis"]


def test_a_rule_for_one_topic_leads_its_list_in_the_users_words(ws):
    do(ws, add("videos", "- always 4K\n  kind: rule\n- Always in 4K, says the user\n  kind: rule"), users=SAID)
    assert leading(ws, "videos")[0] == ("rule", "always 4K")
    assert (None, "Always in 4K, says the user") in leading(ws, "videos")      # not the user's words
    assert get(ws, RULES) == EN
    do(ws, add("videos", "- always 4K\n  kind: rule") + "<rule>always 4K</rule>", users=SAID)
    assert [w for _k, w in leading(ws, "videos")].count("always 4K") == 1 and get(ws, RULES) == EN


@pytest.mark.parametrize("name", ["_tray", "no-such-topic"])
def test_a_rule_that_fits_no_topic_is_always_shown_and_never_in_the_tray(ws, name):
    done = do(ws, add(name, "- never use emojis\n  kind: rule"), users=SAID)
    assert "- never use emojis (Added 20" in get(ws, RULES) and get(ws, RULES).startswith(EN)
    assert topics.read_page(ws, topics.TRAY).notes == [] and done.added == 1


def test_a_rule_can_make_the_topic_it_is_for(ws):
    do(ws, add("drafts", "- never use emojis\n  kind: rule", "Before a draft"), users=SAID)
    assert leading(ws, "drafts") == [("rule", "never use emojis")] and get(ws, RULES) == EN


def test_a_rule_whose_words_stand_there_as_a_note_still_becomes_a_rule(ws):
    topics.add_notes(ws, "videos", [topics.make_note("always 4K", kind="lesson")])
    do(ws, add("videos", "- always 4K\n  kind: rule"), users=SAID)
    assert leading(ws, "videos")[0] == ("rule", "always 4K")


def test_a_wider_rule_is_not_taken_for_one_that_is_there(ws):
    put(ws, RULES, "- Never deploy on Fridays\n")
    do(ws, "<rule>Never deploy</rule>", users=["Never deploy"])
    assert "- Never deploy (Added" in get(ws, RULES)


def test_a_long_rule_is_not_sent_back_to_be_shortened(ws):
    reply = "<orbit-record>" + add("videos", "- " + "word " * 500 + "\n  kind: rule") + "</orbit-record>"
    assert record_reply.ask_again(ws)(reply) is None


def test_the_file_tools_form(ws):
    topics.add_notes(ws, "videos", [topics.make_note("always 4K")])
    for name in ("one", "two"):                           # the same rule twice, and a note in its words
        put(ws, f"topics/videos/{name}.md", "- always 4K\n  kind: rule\n")
    put(ws, "topics/_tray.md", "- never use emojis\n  kind: rule\n- a note\n  kind: fact\n")
    topic_record.absorb(ws)
    assert leading(ws, "videos")[0] == ("rule", "always 4K")
    assert sorted(w for _k, w in leading(ws, "videos")) == ["Clips are long", "Use ffmpeg", "always 4K", "always 4K"]
    assert get(ws, "topics/videos/_list.md").startswith("- always 4K → `one.md`")
    assert get(ws, RULES) == EN + "- never use emojis\n"
    assert [b.text for b in topics.read_page(ws, topics.TRAY).notes] == ["a note"]


def test_every_form_asks_the_same_question(ws):
    from agent_os.agent.prompt_builder import PromptBuilder
    reply = topic_record.recording(ws, reply=True)
    tools = topic_record.recording(ws, reply=False)
    context = type("C", (), dict(is_scratch=False, workspace=ws, tool_names=(), user_memory_path=""))()
    own = PromptBuilder._memory(PromptBuilder.__new__(PromptBuilder), context)
    for form in (reply, tools, own):
        assert "does it apply to any task?" in form and "kind: rule" in form and "{always}" not in form
    assert "<rule covers" in reply and "user_directives.md" in tools and "user_directives.md" in own
    topics.update_state(ws, adopted=None)
    old = PromptBuilder._memory(PromptBuilder.__new__(PromptBuilder), context)
    assert "kind: rule" not in old and "a rule for this project → append" in old


# --- tidy leaves rules alone -----------------------------------------------------------

def test_an_agents_note_never_replaces_a_rule_and_a_newer_rule_does(ws):
    do(ws, add("videos", "- always 4K\n  kind: rule"), users=SAID)
    done = do(ws, add("videos", "- 8K is better\n  kind: lesson\n  replaces: - always 4K"), users=SAID)
    assert any("rule of the user" in n for n in done.notes) and ("rule", "always 4K") in leading(ws, "videos")
    do(ws, add("videos", "- always 8K\n  kind: rule\n  replaces: - always 4K"), users=["always 8K"])
    assert ("rule", "always 4K") not in leading(ws, "videos") and leading(ws, "videos")[0] == ("rule", "always 8K")


def test_comparing_a_page_never_retires_a_rule(ws):
    ids = topics.add_notes(ws, "videos", [topics.make_note("always 4K", kind="rule"),
                                          *(topics.make_note(f"n{i}") for i in range(9))])
    job = topic_tidy.next_job(ws)
    assert job.key == "compare:videos" and "a rule the user set" in job.prompt
    assert asyncio.run(topic_tidy.run_job(ws, job, answer({
        "replaced": [{"id": ids[0], "by": ids[1]}], "repeated": [{"id": ids[2], "same_as": ids[0]}]})))
    here = {b.id for b in topics.read_page(ws, "videos").notes}
    assert ids[0] in here and ids[2] not in here


def test_filing_never_cuts_or_relabels_a_rule_nor_makes_one(ws):
    rule, note = (topics.make_note(t, id=i, **k) for t, i, k in (
        ("One. Two.", "r1", {"kind": "rule"}), ("Three. Four.", "n1", {})))
    blocks = {i: (n, topics._notes_in("\n".join(n))[2][0]) for i, n in (("r1", rule), ("n1", note))}
    by, settled = topic_tidy._file_notes(ws, {"notes": {
        "r1": {"topic": "videos", "kind": "lesson", "before": "x",
               "parts": [{"text": "One.", "topic": "videos"}, {"text": "Two.", "topic": "videos"}]},
        "n1": {"topic": "videos", "kind": "rule"}}}, blocks, topic_tidy._known_topics(ws), may_split=True)
    assert settled == {"r1", "n1"} and by["videos"][0] == rule
    assert "kind:" not in "\n".join(by["videos"][1])


def test_orbitals_own_edit_of_a_note_is_labelled_at_once(ws):
    from agent_os.agent.tools.edit import EditTool
    file = next(f.path for f in topics.read_page(ws, "videos").files if "Use ffmpeg" in f.text)
    out = EditTool(ws).execute(path=os.path.relpath(file, ws), old_text="- Use ffmpeg\n",
                               new_text="- always 4K\n  kind: rule\n- Use ffmpeg\n")
    assert "success" in out.content
    assert leading(ws, "videos")[0] == ("rule", "always 4K")
    assert os.path.exists(os.path.join(ws, "orbital", RULES)) and get(ws, RULES) == EN
