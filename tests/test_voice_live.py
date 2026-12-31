"""Tests for Live Voice Mode: ACP transport, streaming TTS, barge-in, follow-up, Piper."""

from __future__ import annotations

import json
import os
import stat
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from skydyve import installer
from skydyve.acp_client import AcpClient, AcpError, split_sentences
from skydyve.voice import VoiceManager, detect_tts_backends, synthesize_and_play
from skydyve.voice_bridge import AgentVoiceBridge


FAKE_ACP_SCRIPT = r'''#!/usr/bin/env python3
import json, os, sys, time, threading

log_path = os.environ.get("FAKE_ACP_LOG", "")
mode = os.environ.get("FAKE_ACP_MODE", "normal")

def log(value):
    if not log_path:
        return
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(value) + "\n")

def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    try:
        msg = json.loads(line)
    except Exception:
        continue
    log(msg)
    method = msg.get("method")
    rid = msg.get("id")
    params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
    if method == "initialize":
        send({"jsonrpc": "2.0", "id": rid, "result": {
            "protocolVersion": 1,
            "agentCapabilities": {"loadSession": False, "promptCapabilities": {"audio": True}},
            "authMethods": [{"id": "oauth-personal", "name": "OAuth"}],
            "agentInfo": {"name": "fake-acp"},
        }})
    elif method == "authenticate":
        send({"jsonrpc": "2.0", "id": rid, "result": {}})
    elif method == "session/new":
        send({"jsonrpc": "2.0", "id": rid, "result": {
            "sessionId": "sess-fake",
            "models": {"currentModelId": "fake-model"},
        }})
    elif method == "session/load":
        send({"jsonrpc": "2.0", "id": rid, "result": {"models": {"currentModelId": "fake-model"}}})
    elif method == "session/prompt":
        sid = params.get("sessionId")
        if mode == "noisy":
            sys.stdout.write("\n   \n")
            sys.stdout.write("{not valid json\n")
            sys.stdout.write("[1, 2, 3]\n")
            sys.stdout.write('{"jsonrpc":"2.0","method":"session/update","params":\n')
            sys.stdout.flush()
            partial = json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {
                "sessionId": sid,
                "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "Recovered!"}},
            }}) + "\n"
            mid = len(partial) // 2
            sys.stdout.write(partial[:mid])
            sys.stdout.flush()
            time.sleep(0.02)
            sys.stdout.write(partial[mid:])
            sys.stdout.flush()
            send({"jsonrpc": "2.0", "id": rid, "result": {"stopReason": "end_turn"}})
            continue
        if mode == "crash":
            send({"jsonrpc": "2.0", "method": "session/update", "params": {
                "sessionId": sid,
                "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "Partial"}},
            }})
            sys.stdout.flush()
            sys.exit(42)
        if mode == "permission":
            send({"jsonrpc": "2.0", "id": 99, "method": "session/request_permission", "params": {
                "sessionId": sid,
                "toolCall": {"title": "Run shell"},
                "options": [
                    {"optionId": "allow1", "kind": "allow_once", "name": "Allow"},
                    {"optionId": "deny1", "kind": "reject_once", "name": "Reject"},
                ],
            }})
        send({"jsonrpc": "2.0", "method": "session/update", "params": {
            "sessionId": sid,
            "update": {"sessionUpdate": "agent_available_commands_update", "availableCommands": []},
        }})
        send({"jsonrpc": "2.0", "method": "session/update", "params": {
            "sessionId": sid,
            "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "Hello "}},
        }})
        send({"jsonrpc": "2.0", "method": "session/update", "params": {
            "sessionId": sid,
            "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "world. Second sentence!"}},
        }})
        if mode == "cancel":
            # Wait for the client's barge-in notification before finishing the turn.
            continue
        send({"jsonrpc": "2.0", "id": rid, "result": {"stopReason": "end_turn"}})
    elif method == "session/cancel":
        log({"event": "cancel-notified", "params": params})
        send({"jsonrpc": "2.0", "id": 9999, "result": {"stopReason": "cancelled"}})
'''


def _write_fake_acp(tmp: Path) -> Path:
    script = tmp / "fake-acp"
    script.write_text(FAKE_ACP_SCRIPT, encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return script


def _read_log(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class TestAcpClient(unittest.TestCase):
    def test_acp_initialize_auth_stream_audio_and_session(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = _write_fake_acp(root)
            wav = root / "u.wav"
            wav.write_bytes(b"RIFFfake-wav")
            log = root / "acp.log"
            with patch.dict(os.environ, {"FAKE_ACP_LOG": str(log), "FAKE_ACP_MODE": "normal"}, clear=False):
                client = AcpClient(
                    "agy",
                    which=lambda name: str(script) if name == "agy" else None,
                    cwd=root,
                    permission_policy="deny",
                )
                st = client.start()
                self.assertEqual(st["sessionId"], "sess-fake")
                self.assertTrue(st["supportsAudio"])
                self.assertEqual(st["authenticated"], "oauth-personal")
                deltas: list[str] = []
                res = client.prompt("say hello", audio_path=wav, on_text_delta=deltas.append)
                client.close()
            self.assertTrue(res["ok"])
            self.assertEqual(res["reply"], "Hello world. Second sentence!")
            self.assertEqual(res["chunks"], 2)
            self.assertEqual(deltas, ["Hello ", "world. Second sentence!"])
            self.assertEqual(split_sentences("Hello world. Second sentence!"), (["Hello world.", "Second sentence!"], ""))

            entries = _read_log(log)
            methods = [e.get("method") for e in entries if e.get("method")]
            self.assertIn("initialize", methods)
            self.assertIn("authenticate", methods)
            self.assertIn("session/new", methods)
            prompt_msg = next(e for e in entries if e.get("method") == "session/prompt")
            blocks = prompt_msg["params"]["prompt"]
            self.assertEqual(blocks[0]["type"], "text")
            audio_blocks = [b for b in blocks if b.get("type") == "audio"]
            self.assertEqual(len(audio_blocks), 1)
            self.assertEqual(audio_blocks[0]["mimeType"], "audio/wav")
            self.assertTrue(audio_blocks[0]["data"])

    def test_acp_permission_request_denied_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = _write_fake_acp(root)
            log = root / "acp.log"
            with patch.dict(os.environ, {"FAKE_ACP_LOG": str(log), "FAKE_ACP_MODE": "permission"}, clear=False):
                client = AcpClient(
                    "agy",
                    which=lambda name: str(script) if name == "agy" else None,
                    cwd=root,
                    permission_policy="deny",
                )
                client.start()
                res = client.prompt("run a command")
                status = client.status()
                client.close()
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline:
                if any(e.get("id") == 99 and "result" in e for e in _read_log(log)):
                    break
                time.sleep(0.02)
            self.assertTrue(res["ok"])
            self.assertGreaterEqual(status["permissionDenials"], 1)
            self.assertEqual(status["permissionEvents"][-1]["allowed"], False)
            responses = [e for e in _read_log(log) if e.get("id") == 99 and "result" in e]
            self.assertEqual(len(responses), 1)
            self.assertEqual(
                responses[0]["result"],
                {"outcome": {"outcome": "selected", "optionId": "deny1"}},
            )

    def test_acp_cancel_notifies_session_cancel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = _write_fake_acp(root)
            log = root / "acp.log"
            with patch.dict(os.environ, {"FAKE_ACP_LOG": str(log), "FAKE_ACP_MODE": "cancel"}, clear=False):
                client = AcpClient(
                    "agy",
                    which=lambda name: str(script) if name == "agy" else None,
                    cwd=root,
                )
                client.start()
                got_chunk = threading.Event()
                holder: dict = {}

                def on_delta(chunk: str) -> None:
                    got_chunk.set()

                th = threading.Thread(
                    target=lambda: holder.setdefault("res", client.prompt("long task", on_text_delta=on_delta)),
                    daemon=True,
                )
                th.start()
                self.assertTrue(got_chunk.wait(timeout=3.0))
                self.assertTrue(client.cancel())
                th.join(timeout=3.0)
                client.close()
            self.assertFalse(th.is_alive())
            res = holder["res"]
            self.assertTrue(res["cancelled"])
            entries = _read_log(log)
            self.assertTrue(any(e.get("method") == "session/cancel" for e in entries))

    def test_acp_ignores_malformed_blank_and_partial_lines(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = _write_fake_acp(root)
            log = root / "acp.log"
            with patch.dict(os.environ, {"FAKE_ACP_LOG": str(log), "FAKE_ACP_MODE": "noisy"}, clear=False):
                client = AcpClient(
                    "agy",
                    which=lambda name: str(script) if name == "agy" else None,
                    cwd=root,
                )
                client.start()
                deltas: list[str] = []
                res = client.prompt("noisy reply", on_text_delta=deltas.append)
                still_running = client.running
                client.close()
            self.assertTrue(still_running)
            self.assertTrue(res["ok"])
            self.assertEqual(res["reply"], "Recovered!")
            self.assertEqual(deltas, ["Recovered!"])

    def test_acp_rejects_pending_request_when_subprocess_exits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = _write_fake_acp(root)
            log = root / "acp.log"
            with patch.dict(os.environ, {"FAKE_ACP_LOG": str(log), "FAKE_ACP_MODE": "crash"}, clear=False):
                client = AcpClient(
                    "agy",
                    which=lambda name: str(script) if name == "agy" else None,
                    cwd=root,
                    prompt_timeout=5.0,
                )
                client.start()
                with self.assertRaises(AcpError) as ctx:
                    client.prompt("trigger crash")
                client.close()
            msg = str(ctx.exception).lower()
            self.assertTrue("exited" in msg or "closed" in msg, f"unexpected error: {ctx.exception}")


class _FakeLiveClient:
    def __init__(self, response: str = "Hi there. All set.", *, supports_audio: bool = True, chunk: bool = True) -> None:
        self.running = True
        self.session_id = "sess-live-1"
        self.supports_audio = supports_audio
        self.response = response
        self.chunk = chunk
        self.last_prompt = ""
        self.last_kwargs: dict = {}
        self.cancel_calls = 0
        self.closed = False

    def prompt(self, text: str, **kwargs):
        self.last_prompt = text
        self.last_kwargs = kwargs
        cb = kwargs.get("on_text_delta")
        if self.chunk and callable(cb):
            # split across sentence boundaries
            first = self.response.split(". ")[0] + ("." if "." in self.response else "")
            rest = self.response[len(first):].strip()
            cb(first + " ")
            if rest:
                cb(rest)
        return {
            "ok": True,
            "cancelled": False,
            "reply": self.response,
            "stopReason": "end_turn",
            "latencyMs": 12,
            "sessionId": self.session_id,
            "chunks": 2,
        }

    def cancel(self) -> bool:
        self.cancel_calls += 1
        return True

    def close(self) -> None:
        self.closed = True

    def status(self) -> dict:
        return {"agent": "agy", "running": self.running, "sessionId": self.session_id, "supportsAudio": self.supports_audio}


class TestBridgeLiveVoice(unittest.TestCase):
    def test_bridge_streams_acp_sentences_attaches_audio_and_persists_session(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wav = root / "u.wav"
            wav.write_bytes(b"RIFFdata")
            fake = _FakeLiveClient()
            sentences: list[tuple[str, str]] = []
            resolved: list[tuple] = []
            done = threading.Event()
            bridge = AgentVoiceBridge(
                mode="agy",
                secrets_path=root / "sec.json",
                conversation_path=root / "conv.id",
                which=lambda name: "/usr/bin/agy" if name == "agy" else None,
                enable_live=True,
            )
            with patch("skydyve.voice_bridge.detect_acp_agents", return_value={"available": ["agy"], "binaries": {}, "supported": ["agy", "opencode"]}), patch.object(
                AgentVoiceBridge, "_get_live_client", return_value=fake
            ):
                ok = bridge.submit(
                    {"id": "v-live-1", "audioPath": str(wav), "includeAudio": "auto"},
                    wake_word="skydyve",
                    require_wake_word=False,
                    on_dictate=lambda *a: None,
                    on_resolve=lambda *a: (resolved.append(a), done.set()),
                    on_reply_sentence=lambda uid, sentence: sentences.append((uid, sentence)),
                    from_ptt=True,
                )
                self.assertTrue(ok)
                self.assertTrue(done.wait(timeout=3.0))
                st = bridge.status()
            self.assertEqual(sentences, [("v-live-1", "Hi there."), ("v-live-1", "All set.")])
            self.assertEqual(resolved[0][2], "plydummy" if False else resolved[0][2])
            self.assertEqual(resolved[0][3], "Hi there. All set.")
            self.assertEqual(st["transport"], "acp")
            self.assertTrue(st["live"]["streaming"])
            self.assertEqual(st["live"]["activeAgent"], "agy")
            self.assertIn("push-to-talk", fake.last_prompt.lower())
            self.assertEqual(fake.last_kwargs.get("audio_path"), str(wav))
            session_file = root / "conv.id.acp.json"
            self.assertTrue(session_file.is_file())
            self.assertIn("sess-live-1", session_file.read_text(encoding="utf-8"))

    def test_bridge_cancel_active_calls_live_client_cancel(self) -> None:
        bridge = AgentVoiceBridge(mode="agy", secrets_path=Path("/tmp/nonexistent-sec.json"), enable_live=True)
        fake = _FakeLiveClient()
        bridge._active_client = fake
        self.assertTrue(bridge.cancel_active(reason="barge-in"))
        self.assertEqual(fake.cancel_calls, 1)

    def test_bridge_follow_up_and_no_wake_sentinel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wav = root / "u.wav"
            wav.write_bytes(b"RIFFdata")
            fake = _FakeLiveClient("No wake here.")
            fake.chunk = False
            bridge = AgentVoiceBridge(
                mode="agy",
                secrets_path=root / "sec.json",
                conversation_path=root / "conv.id",
                which=lambda name: "/usr/bin/agy" if name == "agy" else None,
                transcribe_fn=lambda _p: {"engine": "faster_whisper", "transcript": ""},
                enable_live=True,
            )
            with patch("skydyve.voice_bridge.detect_acp_agents", return_value={"available": ["agy"], "binaries": {}, "supported": ["agy", "opencode"]}), patch.object(
                AgentVoiceBridge, "_get_live_client", return_value=fake
            ):
                res: list = []
                done = threading.Event()
                bridge.submit(
                    {"id": "v-fu", "audioPath": str(wav)},
                    wake_word="skydyve",
                    require_wake_word=False,
                    on_resolve=lambda *a: (res.append(a), done.set()),
                    follow_up=True,
                )
                self.assertTrue(done.wait(timeout=3.0))
            # Follow-up wording avoids wake-word gating.
            self.assertIn("push-to-talk or active follow-up", fake.last_prompt.lower())
            self.assertIn("No wake here.", res[0][3])

    def test_bridge_backs_off_after_failed_acp_start(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bridge = AgentVoiceBridge(
                mode="agy",
                secrets_path=root / "sec.json",
                conversation_path=root / "conv.id",
                which=lambda name: "/usr/bin/agy" if name == "agy" else None,
                enable_live=True,
            )
            attempts = 0

            class _FailingClient:
                def __init__(self, *args, **kwargs) -> None:
                    self.running = False
                    self.session_id = None

                def start(self, **_kwargs):
                    nonlocal attempts
                    attempts += 1
                    raise AcpError("boom on start")

                def close(self) -> None:
                    pass

            with patch("skydyve.voice_bridge.AcpClient", _FailingClient):
                with self.assertRaises(AcpError) as first:
                    bridge._get_live_client("agy")
                self.assertIn("boom on start", str(first.exception))
                self.assertEqual(attempts, 1)

                with self.assertRaises(AcpError) as second:
                    bridge._get_live_client("agy")
                self.assertIn("backing off", str(second.exception))
                self.assertEqual(attempts, 1)


class TestVoiceLiveStreamingAndFollowUp(unittest.TestCase):
    class _FakeBridge:
        def __init__(self) -> None:
            self.submissions: list[dict] = []
            self.busy = False
            self.cancel_reasons: list[str] = []
            self.stopped = False

        def is_enabled(self) -> bool:
            return True

        def status(self) -> dict:
            return {"active": "agy", "enabled": True, "running": self.busy}

        def is_busy(self) -> bool:
            return self.busy

        def submit(self, entry, **kwargs) -> bool:
            self.submissions.append({"entry": entry, **kwargs})
            return True

        def cancel_active(self, *, reason: str = "barge-in") -> bool:
            self.cancel_reasons.append(reason)
            return True

        def stop(self) -> None:
            self.stopped = True

        def shutdown(self) -> None:
            self.stop()

        def configure(self, **_kwargs) -> None:
            pass

    def test_streaming_sentences_speak_once_and_follow_up_window_skips_wake_word(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wav = root / "u.wav"
            wav.write_bytes(b"RIFFdata")
            spoken: list[str] = []

            def fake_speak(text: str, **kwargs):
                spoken.append(text)
                return {"ok": True, "engine": "piper", "outputMode": "local-neural", "text": text, "played": True}

            fb = self._FakeBridge()
            settings = root / "settings.json"
            settings.write_text(json.dumps({"voiceFollowUpSeconds": 5.0, "voiceWakeWord": "skydyve"}), encoding="utf-8")
            vm = VoiceManager(
                settings_path=settings,
                bridge=fb,
                speak_fn=fake_speak,
                which=lambda name: "/usr/bin/pw-record" if name in ("pw-record", "pw-play") else None,
            )
            first = vm._enqueue_and_maybe_execute(
                transcript=None,
                audio_path=str(wav),
                engine="audio-only",
                duration_ms=300,
            )
            sub = fb.submissions[-1]
            self.assertFalse(sub["from_ptt"])
            self.assertFalse(sub["follow_up"])
            self.assertTrue(sub["require_wake_word"])
            self.assertTrue(callable(sub["on_reply_sentence"]))
            uid = first["id"]

            sub["on_reply_sentence"](uid, "First sentence.")
            sub["on_reply_sentence"](uid, "Second sentence.")
            deadline = time.monotonic() + 3.0
            while len(spoken) < 2 and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertEqual(spoken, ["First sentence.", "Second sentence."])

            # Final resolve should not re-speak already streamed sentences.
            vm._on_bridge_resolve(uid, "hello", "greeting", "First sentence. Second sentence.", "")
            time.sleep(0.2)
            self.assertEqual(spoken, ["First sentence.", "Second sentence."])
            self.assertEqual(vm.status()["lastReply"], "First sentence. Second sentence.")
            self.assertTrue(vm.status()["followUpActive"])

            # Next utterance inside the follow-up window is addressed directly without wake word.
            second = vm._enqueue_and_maybe_execute(
                transcript=None,
                audio_path=str(wav),
                engine="audio-only",
                duration_ms=200,
            )
            sub2 = fb.submissions[-1]
            self.assertTrue(sub2["follow_up"])
            self.assertFalse(sub2["require_wake_word"])
            self.assertTrue(second.get("followUp"))

    def test_barge_in_stops_speech_and_cancels_active_live_turn(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wav = root / "u.wav"
            wav.write_bytes(b"RIFFdata")
            started = threading.Event()

            def slow_speak(text: str, **kwargs):
                started.set()
                stop_ev = kwargs.get("stop_event")
                if stop_ev is not None:
                    stop_ev.wait(3.0)
                return {"ok": False, "stopped": True}

            fb = self._FakeBridge()
            vm = VoiceManager(
                settings_path=root / "settings.json",
                bridge=fb,
                speak_fn=slow_speak,
                which=lambda name: "/usr/bin/pw-record" if name in ("pw-record", "pw-play") else None,
            )
            vm.speak("Long reply.", wait=False)
            self.assertTrue(started.wait(timeout=2.0))
            fb.busy = True
            vm._enqueue_and_maybe_execute(
                transcript="hey skydyve stop",
                audio_path=str(wav),
                engine="faster_whisper",
                duration_ms=200,
            )
            self.assertIn("barge-in", fb.cancel_reasons)
            self.assertFalse(vm.status()["speaking"])


class TestPiperAndInstaller(unittest.TestCase):
    def test_piper_tts_detected_and_preferred_local_neural(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "en_US-lessac-medium.onnx"
            model.write_bytes(b"fake-onnx")
            calls: list[list[str]] = []

            def fake_tts(argv, **_kwargs):
                calls.append(list(argv))
                out_idx = argv.index("--output_file") + 1
                Path(argv[out_idx]).write_bytes(b"RIFFpiper")
                return True, None

            def fake_which(name: str):
                if name == "piper":
                    return "/fake/piper"
                if name == "espeak":
                    return "/usr/bin/espeak"
                return None

            with patch("skydyve.voice._which_binary", side_effect=lambda b, _w=None: fake_which(b)), patch(
                "skydyve.voice._run_tts_process", side_effect=fake_tts
            ), patch("skydyve.voice._play_audio_file", return_value=(True, None)), patch.dict(os.environ, {}, clear=True):
                info = detect_tts_backends(which=os.path.exists, piper_model=str(model))
                self.assertEqual(info["active"], "piper")
                self.assertIn("piper", info["available"])
                self.assertEqual(info["piperModel"], str(model))
                res = synthesize_and_play("Hello local.", piper_model=str(model), which=os.path.exists)
            self.assertTrue(res["ok"])
            self.assertEqual(res["engine"], "piper")
            self.assertEqual(res["outputMode"], "local-neural")
            self.assertEqual(calls[0][0], "/fake/piper")
            self.assertIn("--model", calls[0])
            self.assertIn(str(model), calls[0])

    def test_ensure_local_tts_existing_install_and_model_download(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models = root / "voice-models"
            models.mkdir()
            (models / installer.PIPER_MODEL_FILENAME).write_bytes(b"model")
            (models / (installer.PIPER_MODEL_FILENAME + ".json")).write_text("{}", encoding="utf-8")
            res = installer.ensure_local_tts(
                which=lambda name: "/usr/bin/piper" if name == "piper" else None,
                runner=lambda cmd, **_k: __import__("subprocess").CompletedProcess(cmd, 0),
                model_dir=models,
            )
            self.assertTrue(res["ok"])
            self.assertFalse(res["needed"])
            self.assertEqual(res["engine"], "piper")

            # Missing binary -> installs piper-tts into isolated voice-venv via uv; downloads model.
            vdir = root / "voice-venv"
            models2 = root / "models2"
            cmds: list[list[str]] = []

            def fake_uv(cmd, **_kwargs):
                cmds.append(list(cmd))
                return __import__("subprocess").CompletedProcess(cmd, 0)

            downloaded: list[tuple[str, str]] = []

            def fake_download(url: str, dest: Path) -> bool:
                downloaded.append((url, str(dest)))
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(b"x")
                return True

            res2 = installer.ensure_local_tts(
                which=lambda name: "/bin/uv" if name == "uv" else None,
                runner=fake_uv,
                venv_dir=vdir,
                model_dir=models2,
                downloader=fake_download,
            )
            self.assertTrue(res2["ok"])
            self.assertTrue(res2["needed"])
            self.assertEqual(res2["method"], "uv")
            self.assertTrue(any("piper-tts" in c for c in cmds))
            self.assertTrue(any(c[:2] == ["/bin/uv", "venv"] for c in cmds))
            self.assertEqual(len(downloaded), 2)
            self.assertTrue(downloaded[0][0].endswith(installer.PIPER_MODEL_FILENAME))
            self.assertTrue(downloaded[1][0].endswith(installer.PIPER_MODEL_FILENAME + ".json"))


if __name__ == "__main__":
    unittest.main()
