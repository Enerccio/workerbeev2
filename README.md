# WorkerBee v2

Automated assistant for LC.

Download page: https://bonkier.github.io/workerbeev2/

Latest release: https://github.com/Bonkier/workerbeev2/releases/latest

Community: Discord, DM `@bnkir` for an invite.

---

## Requirements

- Windows 10/11
- Limbus Company in **1920x1080** windowed mode on the primary monitor
- The Microsoft Edge WebView2 Runtime. Windows 11 and current Windows 10 have
  it already; without it WorkerBee opens its older window
- If you're building from source: Python **3.11 / 3.12 / 3.13** and the
  Microsoft Build Tools (SDK + Desktop C++ + MSVC 14.x):
  https://visualstudio.microsoft.com/downloads/?q=build+tools

## Install (released build)

1. Download `WorkerBee_v2.zip` from the
   [latest release](https://github.com/Bonkier/workerbeev2/releases/latest).
2. Extract anywhere on disk.
3. Run `WorkerBee_v2.exe`. Settings live in `%LOCALAPPDATA%\WorkerBee\` and
   survive updates.

## Build from source

```
git clone https://github.com/Bonkier/workerbeev2.git
cd workerbeev2
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python v2_launcher.py
```

To produce a distributable bundle:

```
pyinstaller WorkerBee_v2.spec
```

The build drops at `dist/WorkerBee_v2/`.

## Remote control (optional)

WorkerBee can report its progress to a server you host and take a few commands
from it, so you can check on runs from another device. It is off unless a
`remote_config.json` file sits in the data folder (`%LOCALAPPDATA%\WorkerBee\`
for the released build, the repository root when run from source); copy
`remote_config.example.json` to start:

| Key | Meaning |
|-----|---------|
| `server_url` | `https://` address of the server |
| `token` | One of the tokens from the server's config |
| `agent_name` | How this PC is shown on the server (default: computer name) |
| `ca_file` | The server's certificate, when it is self-signed (path relative to the config file). Leave empty for a certificate from a public CA |
| `verify_tls` | Keep `true`. `false` turns off certificate checks and is for testing only |
| `send_log_lines` | Also send every log line, not only run events |

The PC connects out to the server, so it needs no open ports. From the server
you can **start** a Mirror Dungeon session, **stop** it, and **set the number of
runs**, also while it is running. A remote start goes through the usual
10-second countdown; the game must be open and its window in front on that PC.

It can also change Mirror Dungeon settings, as if they were changed on the
Mirror Dungeon page (they are saved there): Normal or Hard, Spring Cultivation
BokGak per team, Close Limbus when finished and Enkephalin Boxes / session. The
last two can change during a run and apply to it; the others only while idle.
Teams, the SAIKAI custom run and everything else stay local.

The client only uses the Python standard library. The protocol is described at
the top of `src/remote_control.py`, so any server that implements those three
endpoints works.

## Attribution

The automation backend is derived from **[Charge-Grinder](https://github.com/Walpth/Charge-Grinder)**
by **Walpth**, used under the terms of the GNU General Public License v3.0.
The user interface, scheduler, in-app updater, theming system, build
pipeline, and image set are original work on top of that backend.

The title fonts Jacquard 12, Jacquard 24, Jersey 15 and Jersey 25 are by The
Soft Type Project Authors, used under the
[SIL Open Font License 1.1](https://openfontlicense.org).

This project is distributed under the GNU GPL v3 (see [LICENSE](LICENSE)).
That means the source must remain open and any redistribution, modified or
not, must preserve the same license.

## Disclaimer

WorkerBee automates input against the live LC client. Project
Moon has not endorsed it. The license imposes no warranty; use of any game
automation tool may violate the game's Terms of Service. Use it on accounts
you accept the risk of losing.
