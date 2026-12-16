# SPDX-License-Identifier: GPL-3.0-or-later
"""Optional remote control: report progress to a server and accept a few commands.

Off unless a `remote_config.json` file sits in the data folder, next to
game.log (see remote_config.example.json). Uses only the standard library.
The app side (state and commands) is gui_v2/remote.py.

The client always connects out to the server, so the bot PC needs no open
ports. Two background threads run:
  * sync: POSTs the current state plus queued events/log lines to /api/agent/sync
  * commands: long-polls /api/agent/commands and hands each command to the app

Protocol (JSON over HTTPS, `Authorization: Bearer <token>` on every request):
  POST /api/agent/sync                   {agent_id, name, version, state, events: [...]}
  GET  /api/agent/commands?agent_id=&wait=25  -> {commands: [{id, type, args}]}
  POST /api/agent/commands/<id>/result   {agent_id, ok, message}
Command types: start {runs?}, stop, set_runs {runs}; runs is an int or "ALL".
"""

import collections
import json
import logging
import os
import re
import socket
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

CONFIG_FILE = "remote_config.json"
SYNC_INTERVAL = 2.0          # seconds between event flushes while there is something to send
HEARTBEAT_INTERVAL = 10.0    # seconds between state updates when nothing happens
POLL_WAIT = 25               # long-poll length; the server caps it at 30
MAX_BATCH = 200
MAX_QUEUE = 5000

_log = logging.getLogger("remote_control")
_client = None
_handler = None


def _print(message):
    # logging may go to a NullHandler, so status messages also go to the console.
    print(f"[remote] {message}")


def _agent_id_from(name):
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "-", name).strip("-.")
    return (cleaned or "workerbee")[:64]


class RemoteConfig:
    def __init__(self, data, base_dir):
        self.server_url = str(data.get("server_url", "")).strip().rstrip("/")
        self.token = str(data.get("token", "")).strip()
        name = str(data.get("agent_name") or socket.gethostname()).strip()
        self.agent_name = name[:64]
        self.agent_id = _agent_id_from(str(data.get("agent_id") or name))
        ca_file = str(data.get("ca_file", "") or "").strip()
        if ca_file and not os.path.isabs(ca_file):
            ca_file = os.path.join(base_dir, ca_file)
        self.ca_file = ca_file or None
        self.verify_tls = bool(data.get("verify_tls", True))
        self.send_log_lines = bool(data.get("send_log_lines", True))
        self.enabled = bool(data.get("enabled", True))

    def problems(self):
        problems = []
        parsed = urllib.parse.urlsplit(self.server_url)
        if parsed.scheme != "https" or not parsed.netloc:
            problems.append("server_url must be an https:// URL")
        if len(self.token) < 16:
            problems.append("token is missing or too short")
        if self.ca_file and not os.path.isfile(self.ca_file):
            problems.append(f"ca_file not found: {self.ca_file}")
        return problems


def load_config(base_dir):
    path = os.path.join(base_dir, CONFIG_FILE)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as error:
        _print(f"Could not read {path}: {error}")
        return None
    config = RemoteConfig(data, base_dir)
    if not config.enabled:
        return None
    problems = config.problems()
    if problems:
        _print(f"{path} is not usable: " + "; ".join(problems))
        return None
    return config


class RemoteClient:
    """Talks to the server. `state_provider()` returns a dict describing the app,
    `command_handler(type, args)` runs a command and returns (ok, message)."""

    def __init__(self, config, version, state_provider, command_handler):
        self.config = config
        self.version = version
        self.state_provider = state_provider
        self.command_handler = command_handler
        self._events = collections.deque(maxlen=MAX_QUEUE)
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._threads = []
        self._ssl = self._make_ssl_context()
        self._connected = None

    def _make_ssl_context(self):
        if not self.config.verify_tls:
            _print("TLS verification is OFF (verify_tls=false); only use this for testing.")
            return ssl._create_unverified_context()
        ctx = ssl.create_default_context(cafile=self.config.ca_file)
        return ctx

    # public -----------------------------------------------------------------
    def start(self):
        for target, name in ((self._sync_loop, "remote-sync"), (self._command_loop, "remote-commands")):
            thread = threading.Thread(target=target, name=name, daemon=True)
            thread.start()
            self._threads.append(thread)
        _print(f"Reporting to {self.config.server_url} as '{self.config.agent_name}'")

    def stop(self):
        self._stop.set()
        self._wake.set()

    def push(self, event):
        with self._lock:
            self._events.append(event)

    def request_sync(self):
        self._wake.set()

    # http -------------------------------------------------------------------
    def _request(self, method, path, body=None, timeout=15):
        url = self.config.server_url + path
        data = None if body is None else json.dumps(body).encode("utf-8")
        req = urllib.request.Request(url, data=data, method=method, headers={
            "Authorization": f"Bearer {self.config.token}",
            "Content-Type": "application/json",
            "User-Agent": f"WorkerBee/{self.version}",
        })
        with urllib.request.urlopen(req, timeout=timeout, context=self._ssl) as res:
            raw = res.read()
        return json.loads(raw) if raw else {}

    def _report_connection(self, ok, error=None):
        if ok and self._connected is not True:
            _print("Connected to server.")
        elif not ok and self._connected is not False:
            _print(f"Server unreachable: {error}")
        self._connected = ok

    def _describe_error(self, error):
        if isinstance(error, urllib.error.HTTPError):
            if error.code == 401:
                return "HTTP 401: token was rejected"
            return f"HTTP {error.code}"
        if isinstance(error, urllib.error.URLError):
            return str(error.reason)
        return str(error)

    # loops ------------------------------------------------------------------
    def _snapshot_state(self):
        try:
            return self.state_provider() or {}
        except Exception as error:
            return {"state_error": str(error)}

    def _sync_loop(self):
        backoff = 1.0
        last_sent = 0.0
        while not self._stop.is_set():
            with self._lock:
                batch = [self._events.popleft() for _ in range(min(MAX_BATCH, len(self._events)))]
            due = time.time() - last_sent >= HEARTBEAT_INTERVAL
            if batch or due:
                try:
                    self._request("POST", "/api/agent/sync", {
                        "agent_id": self.config.agent_id,
                        "name": self.config.agent_name,
                        "version": self.version,
                        "state": self._snapshot_state(),
                        "events": batch,
                    })
                    last_sent = time.time()
                    backoff = 1.0
                    self._report_connection(True)
                except Exception as error:
                    with self._lock:  # put the batch back, oldest first
                        self._events.extendleft(reversed(batch))
                    self._report_connection(False, self._describe_error(error))
                    if self._stop.wait(backoff):
                        return
                    backoff = min(backoff * 2, 60.0)
                    continue
                with self._lock:
                    more = len(self._events) > 0
                if more:
                    continue
            self._wake.wait(SYNC_INTERVAL if self._events else HEARTBEAT_INTERVAL)
            self._wake.clear()
            # small pause so a burst of log lines goes out as one request
            if self._stop.wait(0.3):
                return

    def _command_loop(self):
        backoff = 1.0
        query = urllib.parse.urlencode({"agent_id": self.config.agent_id, "wait": POLL_WAIT})
        while not self._stop.is_set():
            try:
                reply = self._request("GET", f"/api/agent/commands?{query}", timeout=POLL_WAIT + 15)
                backoff = 1.0
            except Exception as error:
                self._report_connection(False, self._describe_error(error))
                if self._stop.wait(backoff):
                    return
                backoff = min(backoff * 2, 60.0)
                continue

            for command in reply.get("commands", []):
                ok, message = self._run_command(command)
                self.push({"kind": "event", "ts": time.time(), "name": "Remote command",
                           "value": f"{command.get('type')} {'ok' if ok else 'failed'}", "message": message})
                self.request_sync()
                try:
                    self._request("POST", f"/api/agent/commands/{int(command['id'])}/result",
                                  {"agent_id": self.config.agent_id, "ok": ok, "message": message})
                except Exception as error:
                    _print(f"Could not report command result: {self._describe_error(error)}")

    def _run_command(self, command):
        ctype = command.get("type")
        args = command.get("args") or {}
        _print(f"Command received: {ctype} {args or ''}".rstrip())
        try:
            ok, message = self.command_handler(ctype, args)
        except Exception as error:
            logging.exception("Remote command failed")
            ok, message = False, f"error: {error}"
        return bool(ok), str(message or "")


class LogForwarder(logging.Handler):
    """Sends every log line to the server, when send_log_lines is on."""

    def __init__(self, client):
        super().__init__(logging.INFO)
        self.remote = client

    def emit(self, record):
        if record.name == _log.name or not self.remote.config.send_log_lines:
            return
        try:
            message = record.getMessage().strip()
            if message:
                self.remote.push({"kind": "log", "ts": record.created,
                                  "level": record.levelname, "message": message})
                self.remote.request_sync()
        except Exception:
            self.handleError(record)


def push_event(name, value, message="", **data):
    """Queue a run event (shown on the dashboard, used for notifications)."""
    if _client is None:
        return
    _client.push({"kind": "event", "ts": time.time(), "name": name, "value": value,
                  "message": message, "data": data})
    _client.request_sync()


def start(base_dir, version, state_provider, command_handler):
    """Start the client if remote_config.json exists in base_dir. Returns the client or None."""
    global _client, _handler
    if _client is not None:
        return _client
    config = load_config(base_dir)
    if config is None:
        return None
    _client = RemoteClient(config, version, state_provider, command_handler)
    _handler = LogForwarder(_client)
    _client.start()
    attach_log_handler()
    return _client


def attach_log_handler():
    """(Re)attach the log forwarder to the root logger, if logging setup replaced it."""
    if _handler is None:
        return
    root = logging.getLogger()
    if _handler not in root.handlers:
        root.addHandler(_handler)


def stop():
    if _client is not None:
        _client.stop()
