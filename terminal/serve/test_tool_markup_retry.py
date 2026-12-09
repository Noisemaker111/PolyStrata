"""serve/test_tool_markup_retry.py - (a): a reply to a request with tools that ends in tool-call markup that is no call (a
name the request did not declare, a call cut before its end, a block that reads as no call) is written again once, inside
the same request; strata_unread_tool_markup marks a reply that still ends in such markup.  The 43 forms are the shapes of a
user's report of agent turns that stopped (499 turns, 63 sessions): its 30 undeclared names and 13 cut or unreadable blocks,
rewritten with neutral text.  Against a scripted engine (no GPU, no pack).

    python -m unittest serve.test_tool_markup_retry -v
"""
from __future__ import annotations

import json
import os
import sys
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate, OutputParser  # noqa: E402
from serve.server import (ByteTokenizer, MockEngine, Service, ToolMarkupHold, closest_declared,  # noqa: E402
                          dead_markup_tail, markup_names, serve)

ROOT = Path(__file__).resolve().parents[1]
DECLARED = ["pwsh", "read", "write", "edit", "glob", "grep", "background_jobs", "ask_user_question", "todo_write",
            "web_fetch", "web_search"]
P = {"type": "object", "properties": {"command": {"type": "string"}, "description": {"type": "string"},
                                      "file_path": {"type": "string"}, "content": {"type": "string"}}}
TOOLS = [{"name": n, "parameters": P} for n in DECLARED]


def call(name, **params):
    body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in params.items())
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


# The report's 30 undeclared names (the name the model wrote, the declared one the hint should give, if any)
REJECTED = [("delete", None), ("delete", None), ("delete", None), ("psh", "pwsh"), ("psh:", "pwsh"),
            ("read_file", "read"), ("read_file", "read"), ("pash", "pwsh"), ("exec", None), ("exec", None),
            ("exec", None), ("exec", None), ("exec", None), ("Bash", None), ("PowerShell", None), ("exec", None),
            ("background_job", "background_jobs"), ("background_job", "background_jobs"), ("task", None),
            ("task", None), ("powrsh_placeholder", None), ("write_file", "write"), ("write_file", "write"),
            ("psn", None), ("psh", "pwsh"), ("pash", "pwsh"), ("ask_user_questions", "ask_user_question"),
            ("gread", "read"), ("run", None), ("pwash", "pwsh")]
# The report's cut and unreadable blocks, as shapes (the reason the server gives)
CUT_OR_GARBAGE = [
    ("Let me look at the folder first.\n<tool_call>", "cut_off"),                                    # bare opener
    ("<tool_call>\n<parameter name=\"command\">ls\n</parameter>\n<parameter=description>\nlist the", "cut_off"),
    ("<tool_call>\n<function=pw", "cut_off"),
    ("<tool_call>\n<=>\n</parameter>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>", "unreadable"),
    ("I will run it now.\n<tool_call>\n<=true>\n</invoke>\n</function>\n</tool_call>", "unreadable"),
    ("<tool_call>", "cut_off"),
    ("<tool_call>\n<=>\n</function>\n</tool_call>", "unreadable"),
    ("Next step.\n\n<tool_call>", "cut_off"),
    ("<tool_call>\n", "cut_off"),
    ("<tool_call>\n</function>\n</tool_call>", "unreadable"),
    ("<tool_call>\n<=command>\n</function>\n</tool_call>", "unreadable"),
    ("<tool_call>\n<function=", "cut_off"),
]
PROSE_ONLY = "I will read the file and then edit the line that sets the port."   # the report's 13th: no markup at all


def rejected_text(i, name):
    lead = "Checking the log.\n" if i % 4 == 1 else ""
    return lead + call(name, command="Get-ChildItem .\\logs", description="list the logs")


# Daily Task 23 (2026-12-07): a sub-agent brief sent with no tools; the model answered with calls right after its prose
# (no line break before `<tool_call>`), which went to the user as the answer.  Two blocks, as it wrote them.
TASK23_PROSE = "I'll start by reading AGENTS.md and getting oriented in the repo."
TASK23 = (TASK23_PROSE + "<tool_call>\n<function=read>\n<parameter=path>\nC:\\repo\\AGENTS.md\n</parameter>\n</function>\n"
          "</tool_call><tool_call>\n<function=command>\n<parameter=command>\ngit log --oneline -5\n</parameter>\n"
          "<parameter=description>\nShow recent commits\n</parameter>\n</function>\n</tool_call>")
TASK23_ANSWER = "Root cause: each screen hand-writes its own assistant tool, so coverage grows one feature at a time."


def run_hold(raw, step=0, tools=TOOLS):
    """-> (events sent, the hold) after the parser and the hold read `raw` and the model stopped, as Service._run does."""
    p = OutputParser(thinking=False, tools=tools, stream_tools=True, recover=True, declared_only=True)
    hold, out = ToolMarkupHold(True, strict=not tools), []
    w = step or len(raw) or 1
    for i in range(0, len(raw), w):
        out += hold.push(p.feed(raw[i:i + w]))
    out += hold.push(p.finish("stop"))
    return out, hold


class DeadMarkupTail(unittest.TestCase):
    def test_ends(self):
        for text, want in [("<tool_call>", "cut_off"), ("ok\n<tool_call>\n<function=x>\n", "cut_off"),
                           ("ok\n" + call("x", a=1), "unreadable"), ("ok\n<function=x>\n</function>", "unreadable"),
                           ("ok\n<function=x>\n<parameter=a>", "cut_off"),
                           ("<tool_call>\n</function>\n</tool_call>\n\n", "unreadable")]:
            with self.subTest(text=text):
                got = dead_markup_tail(text)
                self.assertIsNotNone(got)
                self.assertEqual(got[1], want)
                self.assertTrue(text[got[0]:].startswith(("<tool_call>", "<function=")))

    def test_not_an_end(self):
        for text in ["plain answer", call("x", a=1) + "\n\nDone: the file is fixed.",
                     "Write `<tool_call>` to call a tool.", "```\n<tool_call>\n<function=x>\n```",
                     "```xml\n" + call("x", a=1), "see <function=x> in the doc"]:
            with self.subTest(text=text):
                self.assertIsNone(dead_markup_tail(text))

    def test_a_run_of_blocks_starts_at_the_first(self):
        text = "Two tries.\n" + call("a", q=1) + "\n" + call("b", q=2) + "\n"
        start, reason = dead_markup_tail(text)
        self.assertEqual((text[start:start + 11], reason), ("<tool_call>", "unreadable"))
        self.assertEqual(text[:start], "Two tries.\n")

    def test_a_call_right_after_prose(self):
        """Task 23: `<tool_call>` + `<function=` after prose on the same line is a block, with or without tools."""
        for strict in (False, True):
            with self.subTest(strict=strict):
                self.assertEqual(dead_markup_tail(TASK23, strict), (len(TASK23_PROSE), "unreadable"))
                self.assertEqual(dead_markup_tail("Reading it.<tool_call>\n<function=read>\n<parameter=path>", strict),
                                 (len("Reading it."), "cut_off"))
                self.assertEqual(dead_markup_tail("Reading it. <tool_call><function=read>", strict)[0],
                                 len("Reading it. "))

    def test_strict_counts_only_whole_invocations(self):
        """No tools declared: prose naming the tag, a bare opener, a quoted or fenced block are never the reply's end."""
        for text in ["Here: <tool_call>", "<tool_call>", "Next step.\n\n<tool_call>\n", "<tool_call>\n</tool_call>",
                     "ok\n<function=x>\n</function>", "Write `<tool_call>` to call a tool.",
                     "Use `<tool_call><function=x>` to call one.", "```\n<tool_call>\n<function=x>\n```",
                     "```xml\n" + call("x", a=1), TASK23 + "\n\nThose tools are not here, so: 4.",
                     "The tag <tool_call> then <function=x> mean a call."]:
            with self.subTest(text=text):
                self.assertIsNone(dead_markup_tail(text, strict=True))
        self.assertEqual(dead_markup_tail("ok\n" + call("x", a=1), strict=True), (3, "unreadable"))


class ReportShapes(unittest.TestCase):
    """The parser and the hold over the report's 43 stops: 42 end in markup the server writes again; prose does not."""

    def test_all_43(self):
        verdicts = []
        for step in (0, 1):
            seen = []
            for i, (name, near) in enumerate(REJECTED):
                raw = rejected_text(i, name)
                out, hold = run_hold(raw, step)
                dead = dead_markup_tail(hold.text) if hold.held and not hold.calls else None
                with self.subTest(case=i, step=step):
                    self.assertIsNotNone(dead, raw)
                    names = [x for x in markup_names(hold.text) if x not in DECLARED]
                    self.assertEqual(names, [name.strip()])
                    self.assertEqual(closest_declared(names[0], DECLARED), near)
                    sent = "".join(e.text for e in out if e.kind == "content")
                    self.assertEqual(sent, raw[:raw.index("<tool_call>")])      # the words before it went out
                seen.append("rejected")
            for raw, reason in CUT_OR_GARBAGE:
                out, hold = run_hold(raw, step)
                dead = dead_markup_tail(hold.text) if hold.held and not hold.calls else None
                with self.subTest(raw=raw, step=step):
                    self.assertIsNotNone(dead)
                    self.assertEqual(dead[1], reason)
                    self.assertFalse(any(e.kind in ("tool_call", "tool_start") for e in out))
                seen.append(reason)
            out, hold = run_hold(PROSE_ONLY, step)
            self.assertFalse(hold.held)
            self.assertEqual("".join(e.text for e in out), PROSE_ONLY)
            verdicts.append(seen)
        self.assertEqual(verdicts[0], verdicts[1])
        self.assertEqual(len(verdicts[0]), 42)

    def test_a_declared_call_is_never_held(self):
        raw = "Reading it.\n" + call("read", file_path="a.txt")
        out, hold = run_hold(raw, 1)
        self.assertTrue(hold.calls)
        self.assertEqual([e.call.name for e in out if e.kind == "tool_call"], ["read"])

    def test_task23_is_held_after_its_prose(self):
        """Inline calls (no tools, and an undeclared name with tools): the prose goes out, the markup is held, at any
        chunking."""
        undeclared = TASK23.replace("=read>", "=read_file>")
        for tools, raw in ((None, TASK23), (TOOLS, undeclared)):
            for step in (0, 1, 3, 7):
                out, hold = run_hold(raw, step, tools)
                with self.subTest(tools=bool(tools), step=step):
                    self.assertEqual("".join(e.text for e in out if e.kind == "content"), TASK23_PROSE)
                    self.assertEqual(hold.text, raw[len(TASK23_PROSE):])
                    self.assertEqual(hold.dead(), (0, "unreadable"))
                    self.assertFalse(hold.calls)

    def test_prose_naming_the_tag_is_never_held(self):
        for tools in (None, TOOLS):
            for raw in ["Here: <tool_call>", "The tag <tool_call> starts a call; <function=x> names it.",
                        "Write `<tool_call>` to call a tool.", "a <tool_call>\nb"]:
                for step in (0, 1, 4):
                    out, hold = run_hold(raw, step, tools)
                    dead = hold.dead()                  # what the server reads at the stop, before it sends the rest
                    out += hold.release()
                    with self.subTest(tools=bool(tools), raw=raw, step=step):
                        self.assertIsNone(dead)
                        self.assertEqual("".join(e.text for e in out if e.kind == "content"), raw)

    def test_a_call_after_prose_naming_the_tag_is_still_held(self):
        raw = "The tag <tool_call> is it. Then " + call("read", path="a")
        for step in (0, 1):
            out, hold = run_hold(raw, step, None)
            with self.subTest(step=step):
                self.assertEqual("".join(e.text for e in out if e.kind == "content"), raw[:raw.rindex("<tool_call>")])
                self.assertEqual(hold.dead(), (0, "unreadable"))

    def test_prose_after_the_block_releases_it(self):
        raw = call("exec", command="ls") + "\n\nThat tool does not exist here, so here is the answer: 4."
        out, hold = run_hold(raw, 1)
        self.assertFalse(hold.held)
        self.assertEqual("".join(e.text for e in out if e.kind == "content"), raw)


class Scripted(MockEngine):
    """Each generate() call (a pass, the retry included) gets the next text; the last one repeats."""

    def __init__(self, tok, texts):
        super().__init__(tok, "x", max_context=32768)
        self.texts, self.prompts = list(texts), []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.prompts.append(list(ids))
        text = self.texts[min(len(self.prompts) - 1, len(self.texts) - 1)]
        yield from (self.tok.encode(text) + self.tok.encode("<|im_end|>", parse_special=True))[:max_new]


OPENAI_TOOLS = [{"type": "function", "function": {"name": n, "parameters": P}} for n in DECLARED]


class ServerRetry(unittest.TestCase):
    def start(self, texts, env=None):
        self.tok = ByteTokenizer()
        self.engine = Scripted(self.tok, texts)
        with mock.patch.dict(os.environ, env or {}):
            self.svc = Service(self.engine, self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def post(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            raw = r.read().decode()
            return json.loads(raw) if not body.get("stream") else raw

    def chat(self, tools=OPENAI_TOOLS, **extra):
        return self.post("/v1/chat/completions", {"model": "m", "max_tokens": 4000, "tools": tools,
                                                  "messages": [{"role": "user", "content": "list the logs"}], **extra})

    def metric(self, name):
        with urllib.request.urlopen(self.base + "/metrics/prometheus", timeout=30) as r:
            for line in r.read().decode().splitlines():
                if line.startswith(name + " "):
                    return float(line.split()[1])
        return None

    def test_an_undeclared_name_is_written_again_as_a_declared_call(self):
        good = call("pwsh", command="Get-ChildItem .\\logs")
        self.start(["</think>\n\nChecking.\n" + call("exec", command="Get-ChildItem .\\logs"), good])
        b = self.chat()
        msg = b["choices"][0]["message"]
        self.assertEqual(b["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual([c["function"]["name"] for c in msg["tool_calls"]], ["pwsh"])
        self.assertNotIn("exec", msg.get("content") or "")
        self.assertEqual((msg.get("content") or "").strip(), "Checking.")
        self.assertNotIn("strata_rejected_tool_calls", b)
        self.assertNotIn("strata_unread_tool_markup", b)
        self.assertEqual(len(self.engine.prompts), 2)
        retry = self.tok.decode(self.engine.prompts[1])
        note = retry[len(self.tok.decode(self.engine.prompts[0])):]
        self.assertIn("`exec`, which is not one of the tools you can call", note)
        for n in DECLARED:
            self.assertIn(n, note)
        self.assertTrue(note.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"))
        self.assertEqual(self.metric("strata:tool_markup_retries_total"), 1)

    def test_the_hint_names_the_closest_declared_tool(self):
        self.start(["</think>\n\n" + call("read_file", file_path="a.txt"), call("read", file_path="a.txt")])
        b = self.chat()
        self.assertEqual([c["function"]["name"] for c in b["choices"][0]["message"]["tool_calls"]], ["read"])
        self.assertIn("Did you mean `read`?", self.tok.decode(self.engine.prompts[1]))

    def test_a_forced_call_is_opened_again(self):
        """tool_choice "required": the retry's reply opens with the call's opening too, as the first one did."""
        self.start([call("exec", command="ls")[len("<tool_call>\n"):], call("pwsh", command="ls")[len("<tool_call>\n"):]])
        b = self.chat(tool_choice="required", chat_template_kwargs={"enable_thinking": False})
        self.assertEqual(b["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual([c["function"]["name"] for c in b["choices"][0]["message"]["tool_calls"]], ["pwsh"])
        self.assertTrue(self.tok.decode(self.engine.prompts[1]).endswith("</think>\n\n<tool_call>\n"))
        self.assertFalse((b["choices"][0]["message"].get("content") or "").strip())

    def test_one_retry_only_then_the_text_and_the_markers(self):
        for first, again, field, want in [
                (call("exec", command="ls"), call("exec", command="ls"), "strata_rejected_tool_calls",
                 [{"name": "exec", "reason": "undeclared"}]),
                ("<tool_call>", "<tool_call>\n<=>\n</function>\n</tool_call>", "strata_unread_tool_markup",
                 {"reason": "unreadable", "chars": len("<tool_call>\n<=>\n</function>\n</tool_call>")}),
                ("<tool_call>\n</function>\n</tool_call>", "Sure.\n<tool_call>", "strata_unread_tool_markup",
                 {"reason": "cut_off", "chars": len("<tool_call>")})]:
            with self.subTest(first=first):
                self.start(["</think>\n\n" + first, again])
                for stream in (False, True):
                    self.engine.prompts.clear()
                    b = self.chat(stream=stream)
                    self.assertEqual(len(self.engine.prompts), 2, "one retry, never a second")
                    if stream:
                        chunks = [json.loads(x[6:]) for x in b.splitlines() if x.startswith("data: {")]
                        text = "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks if c["choices"])
                        got = [c[field] for c in chunks if field in c]
                        self.assertEqual(len(got), 1)
                        got = got[0]
                    else:
                        text = b["choices"][0]["message"]["content"]
                        got = b.get(field)
                    self.assertEqual(text.strip(), again.strip())
                    self.assertEqual(got, want)
                    if field == "strata_unread_tool_markup":
                        self.assertEqual(text[len(text) - got["chars"]:].strip(), text[text.index("<tool_call>"):].strip())

    def test_the_rollback_switch_sends_the_text_as_before(self):
        dead = "<tool_call>\n<=>\n</function>\n</tool_call>"
        self.start(["</think>\n\nOne moment.\n" + dead, call("pwsh", command="ls")],
                   env={"STRATA_TOOL_MARKUP_RETRY": "0"})
        b = self.chat()
        self.assertEqual(len(self.engine.prompts), 1)
        self.assertEqual(b["choices"][0]["message"]["content"], "One moment.\n" + dead)
        self.assertEqual(b["strata_unread_tool_markup"], {"reason": "unreadable", "chars": len(dead)})
        self.assertEqual(self.metric("strata:tool_markup_retries_total"), 0)

    def test_no_room_left_no_retry(self):
        """The note is prompt: with too few output tokens left after it, the reply goes out as written."""
        dead = "<tool_call>\n<=>\n</function>\n</tool_call>"
        self.start(["</think>\n\n" + dead, call("pwsh", command="ls")])
        b = self.chat(max_tokens=400)               # one token per byte here: the note alone is longer
        self.assertEqual(len(self.engine.prompts), 1)
        self.assertEqual(b["strata_unread_tool_markup"], {"reason": "unreadable", "chars": len(dead)})

    def test_no_tools_no_retry_and_no_marker(self):
        self.start(["</think>\n\nHere: <tool_call>", call("pwsh", command="ls")])
        b = self.post("/v1/chat/completions", {"model": "m", "max_tokens": 300,
                                               "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(len(self.engine.prompts), 1)
        self.assertNotIn("strata_unread_tool_markup", b)

    def no_tools(self, path, stream):
        msgs = [{"role": "user", "content": "Research brief: read AGENTS.md, then report the root cause."}]
        if path == "/v1/responses":
            return self.post(path, {"model": "m", "max_output_tokens": 4000, "input": msgs[0]["content"],
                                    "stream": stream})
        return self.post(path, {"model": "m", "max_tokens": 4000, "messages": msgs, "stream": stream})

    @staticmethod
    def answer_text(path, b, stream):
        if not stream:
            if path == "/v1/chat/completions":
                return b["choices"][0]["message"]["content"]
            if path == "/v1/messages":
                return "".join(c.get("text", "") for c in b["content"] if c["type"] == "text")
            return "".join(c.get("text", "") for o in b["output"] if o["type"] == "message" for c in o["content"])
        chunks = [json.loads(x[6:]) for x in b.splitlines() if x.startswith("data: {")]
        if path == "/v1/chat/completions":
            return "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks if c["choices"])
        if path == "/v1/messages":
            return "".join(c["delta"].get("text", "") for c in chunks if c.get("type") == "content_block_delta")
        return "".join(c.get("delta", "") for c in chunks if c.get("type") == "response.output_text.delta")

    def test_task23_no_tools_retry_gives_a_plain_answer(self):
        """Task 23: no tools, the reply ends in inline calls after its prose.  The calls never reach the client; the
        retry's plain answer does, on Chat Completions and Messages, streamed or not."""
        for path in ("/v1/chat/completions", "/v1/messages"):
            for stream in (False, True):
                with self.subTest(path=path, stream=stream):
                    self.start(["</think>\n\n" + TASK23, TASK23_ANSWER])
                    b = self.no_tools(path, stream)
                    self.assertEqual(len(self.engine.prompts), 2)
                    raw = b if stream else json.dumps(b)
                    for leak in ("tool_call", "function=", "AGENTS.md\\n", "strata_unread_tool_markup"):
                        self.assertNotIn(leak, raw)
                    self.assertEqual(self.answer_text(path, b, stream), TASK23_PROSE + "\n\n" + TASK23_ANSWER)
                    note = self.tok.decode(self.engine.prompts[1])[len(self.tok.decode(self.engine.prompts[0])):]
                    self.assertIn("no tools are available in this chat", note)
                    self.assertIn("complete final answer directly, in plain text", note)
                    self.assertNotIn("The tools you can call", note)
                    self.assertEqual(self.metric("strata:tool_markup_retries_total"), 1)

    def test_the_retry_text_is_set_apart_from_the_words_before_it(self):
        """The words before the held markup stay sent: a retry after prose that ends mid-line starts on a new paragraph
        (Task 23 live: "...then write the report.I could not run..."), one after a line break or space as written, and
        a retry that calls a tool adds nothing."""
        cases = [("Reading it." + "<tool_call>\n<function=read>\n<parameter=path>\na\n</parameter>\n</function>\n</tool_call>",
                  "Done.", "Reading it.\n\nDone."),
                 ("Reading it.\n" + "<tool_call>\n<function=read>\n<parameter=path>\na\n</parameter>\n</function>\n</tool_call>",
                  "Done.", "Reading it.\nDone."),
                 ("<tool_call>\n<function=read>\n<parameter=path>\na\n</parameter>\n</function>\n</tool_call>",
                  "Done.", "Done.")]
        for first, again, want in cases:
            for stream in (False, True):
                with self.subTest(first=first[:12], stream=stream):
                    self.start(["</think>\n\n" + first, again])
                    b = self.no_tools("/v1/chat/completions", stream)
                    self.assertEqual(len(self.engine.prompts), 2)
                    self.assertEqual(self.answer_text("/v1/chat/completions", b, stream), want)
        self.start(["</think>\n\nChecking." + call("exec", command="ls"), call("pwsh", command="ls")])
        b = self.chat()
        self.assertEqual(b["choices"][0]["message"].get("content"), "Checking.")

    def test_task23_on_responses_comes_back_as_calls(self):
        """The Responses route reads calls with no tools declared (a Codex compaction request keeps its tools in the
        prompt only): function_call items, no markup in the text, nothing to write again."""
        for stream in (False, True):
            with self.subTest(stream=stream):
                self.start(["</think>\n\n" + TASK23, TASK23_ANSWER])
                b = self.no_tools("/v1/responses", stream)
                self.assertEqual(len(self.engine.prompts), 1)
                self.assertNotIn("<tool_call>", b if stream else json.dumps(b))
                self.assertEqual(self.answer_text("/v1/responses", b, stream), TASK23_PROSE)
                if not stream:
                    self.assertEqual([o["name"] for o in b["output"] if o["type"] == "function_call"], ["read", "command"])

    def test_task23_no_tools_second_time_is_marked(self):
        """The retry wrote the calls again: they go out as written (one retry only), named in strata_rejected_tool_calls
        (the marker for a name the request did not declare)."""
        self.start(["</think>\n\n" + TASK23, TASK23])
        want = [{"name": "read", "reason": "undeclared"}, {"name": "command", "reason": "undeclared"}]
        for stream in (False, True):
            self.engine.prompts.clear()
            b = self.no_tools("/v1/chat/completions", stream)
            self.assertEqual(len(self.engine.prompts), 2)
            if stream:
                chunks = [json.loads(x[6:]) for x in b.splitlines() if x.startswith("data: {")]
                got = [c["strata_rejected_tool_calls"] for c in chunks if "strata_rejected_tool_calls" in c]
                self.assertEqual(len(got), 1)
                got = got[0]
            else:
                got = b.get("strata_rejected_tool_calls")
            self.assertEqual(got, want)
            self.assertEqual(self.answer_text("/v1/chat/completions", b, stream), TASK23_PROSE + "\n\n" + TASK23)

    def test_no_tools_cut_call_second_time_is_marked(self):
        """A cut invocation the retry wrote again (no name to reject) carries strata_unread_tool_markup."""
        cut = "Reading it.<tool_call>\n<function="
        self.start(["</think>\n\n" + cut, cut])
        b = self.no_tools("/v1/chat/completions", False)
        self.assertEqual(len(self.engine.prompts), 2)
        self.assertEqual(b.get("strata_unread_tool_markup"), {"reason": "cut_off", "chars": len(cut) - len("Reading it.")})

    def test_no_tools_prose_naming_the_tag_goes_out_as_is(self):
        text = "Qwen calls a tool with <tool_call> then <function=NAME>, as the template says."
        self.start(["</think>\n\n" + text, TASK23_ANSWER])
        for stream in (False, True):
            self.engine.prompts.clear()
            b = self.no_tools("/v1/chat/completions", stream)
            self.assertEqual(len(self.engine.prompts), 1)
            self.assertEqual(self.answer_text("/v1/chat/completions", b, stream), text)
            self.assertNotIn("strata_unread_tool_markup", b if stream else json.dumps(b))

    def test_an_inline_undeclared_call_with_tools_is_written_again(self):
        """With tools, an undeclared call right after prose (no line break) is caught too."""
        self.start(["</think>\n\nChecking." + call("exec", command="ls"), call("pwsh", command="ls")])
        b = self.chat()
        self.assertEqual(len(self.engine.prompts), 2)
        self.assertEqual([c["function"]["name"] for c in b["choices"][0]["message"]["tool_calls"]], ["pwsh"])
        self.assertEqual((b["choices"][0]["message"].get("content") or "").strip(), "Checking.")

    def test_streamed_markup_never_reaches_the_client_when_the_retry_calls(self):
        self.start(["</think>\n\nChecking.\n" + call("Bash", command="ls"), call("pwsh", command="ls")])
        raw = self.chat(stream=True)
        self.assertNotIn("Bash", raw)
        self.assertIn('"pwsh"', raw)

    def test_messages_and_responses_carry_the_marker(self):
        dead = "<tool_call>\n<=>\n</function>\n</tool_call>"
        want = {"reason": "unreadable", "chars": len(dead)}
        self.start(["</think>\n\n" + dead])
        a = self.post("/v1/messages", {"model": "m", "max_tokens": 4000, "messages": [{"role": "user", "content": "x"}],
                                       "tools": [{"name": n, "input_schema": P} for n in DECLARED]})
        self.assertEqual(a.get("strata_unread_tool_markup"), want)
        s = self.post("/v1/messages", {"model": "m", "max_tokens": 4000, "stream": True,
                                       "messages": [{"role": "user", "content": "x"}],
                                       "tools": [{"name": n, "input_schema": P} for n in DECLARED]})
        deltas = [json.loads(x[6:]) for x in s.splitlines() if x.startswith("data: {") and "message_delta" in x]
        self.assertEqual(deltas[-1].get("strata_unread_tool_markup"), want)
        r = self.post("/v1/responses", {"model": "m", "max_output_tokens": 4000, "input": "x",
                                        "tools": [{"type": "function", "name": n, "parameters": P} for n in DECLARED]})
        self.assertEqual(r.get("strata_unread_tool_markup"), want)


if __name__ == "__main__":
    unittest.main()
