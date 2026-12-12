# dexter-rs

Experimental [Dexter-1](https://github.com/Steelman-Labs/dexter) port: Rust model and HTTP server, native MLX/Metal inference, Swift screen capture and input. No Python inference runtime. Full upstream parity and reliable general GUI control are not established.

## Run

Apple Silicon, macOS 26+, Rust 1.88+ and Xcode Command Line Tools. Run from the repository root:

```sh
sh scripts/setup.sh
sh scripts/cargo-mlx.sh build --release --features mlx --locked
swiftc -parse-as-library -O scripts/live-desktop.swift -o .native/live-desktop
./target/release/dexter-rs serve
```

Setup downloads pinned native dependencies and ~4.46 GB of model files locally; no global installation. Setup uses macOS tools (`curl`, `plutil`, `shasum`, `unzip`), verifies file sizes/hashes and resumes `.part` files. No Python required for setup or runtime. Grant **Screen Recording** and **Accessibility** to the launching terminal.

Desktop requests can capture the real screen, move the pointer and scroll. Clicks require `--allow-clicks`; typing and key combinations require `--allow-keyboard`.

## Agent tools (MCP)

`serve` is an [MCP](https://modelcontextprotocol.io) server over Streamable HTTP at `http://127.0.0.1:8765/mcp`. Tool results carry the screenshot as image content, so one call both acts and shows the outcome. Claude Code:

```sh
claude mcp add --transport http dexter http://127.0.0.1:8765/mcp
```

- `elements` — buttons, fields, links and menu items of the focused window from the Accessibility tree, as text lines with centre points. Cheapest way to find a target.
- `input` — a batch of up to 20 actions (`click`, `type`, `key`, `scroll`, `wait`), then waits until the screen stops changing and returns one screenshot.
- `screenshot` — the screen, or a `crop` `[x, y, width, height]` of it.
- `locate` — one Dexter model pass on the current screen without moving the mouse; returns the point and a zoomed crop with a marker.
- `drive` — the Dexter model moves the real pointer in a closed loop (the former `/act`). Slowest.

Coordinates are screenshot pixels. One desktop tool runs at a time; a second call gets a "busy" tool error, and the MCP `notifications/cancelled` stops `input`/`drive` between steps. `GET /health` reports model state.

Keep loopback; use an SSH tunnel remotely. `DEXTER_TOKEN` enables bearer authentication (`Authorization: Bearer <token>`); non-loopback binds require a token of at least 16 characters. Requests with a non-local `Origin` header or without `Content-Type: application/json` are rejected.

[Dexter computer use](skills/dexter-computer-use/SKILL.md) — a short skill with the working strategy for agents that read skills.
