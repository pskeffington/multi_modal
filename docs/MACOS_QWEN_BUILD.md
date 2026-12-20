# Build specification: launch multi_modal on macOS and connect to Qwen

## Scope and source map

Implement Phase 1 from the existing Linux application, not a second router. Target Apple Silicon macOS with Python 3.11+ (native arm64) and optional Tk for the window. Qwen runs on the existing Linux service. A private authenticated operator-owned route makes that service available on Mac loopback; the model host and the Mac retain separate roles. No cluster rollout is part of this change.

| Current file | Reuse or preserve |
| --- | --- |
| [client.py](../src/multi_modal/client.py) | Model catalog and exact/unique ID resolution, exact chat-token count, prompt budget and Qwen completion |
| [worker.py](../src/multi_modal/worker.py) | Existing serialized task lifecycle and user-visible state transitions |
| [store.py](../src/multi_modal/store.py) | SQLite tasks, ordered turns and events; no second history store |
| [app.py](../src/multi_modal/app.py) | Keep Linux GTK entrypoint; reference the process lock and conversation flow without importing GTK in the new client |
| [launch.sh](../scripts/launch.sh) and [Makefile](../Makefile) | Preserve Linux defaults; existing baseline: `make check` and `make test` |

## Phase 1: smallest launchable macOS client

1. **Add a shared Mac controller** in `src/multi_modal/mac_controller.py`. It initializes the existing store, takes a single-owner lock for the data root, starts one worker, resolves the configured Qwen ID, submits only direct-Qwen tasks, and exposes status, history and follow-up without importing GTK. Keep reused state transitions compatible with Linux. Ensure state can be read while generation runs. At startup handle interrupted in-flight work as interrupted/blocked under the process lock, retaining the submission and never automatically replaying a generation whose outcome is unknown. If a model requests web research, decline it without network activity; do not leave a task waiting for an unavailable action.
2. **Add CLI and window entrypoints** in `src/multi_modal/mac_cli.py` and `src/multi_modal/mac_ui.py`. The CLI supports `doctor`, `ask --prompt TEXT`, `status TASK_ID`, and `follow-up TASK_ID --prompt TEXT`. Print the task ID at submission (before waiting); print a nonempty answer only on successful completion; nonzero on blocked/failed/timeout, preserving its history. Support a bounded wait and leave unknown completion explicit. The Tk window shows connection status and resolved Qwen ID, recent conversations, transcript, composer, Send/Follow-up and errors; never block the UI thread on HTTP, SQLite waits, or worker shutdown. Show offline state without closing the app. No Git context, web lookup, patch application, GPU benchmark, or systemd repair actions in this Mac pilot. Text-only is the acceptance slice; image/audio transport is not implied by the name.
3. **Add `scripts/launch-macos.sh` and Make targets `run-macos` and `test-macos`**. The shell launcher resolves the checkout independent of the current directory, explicitly chooses `MULTI_MODAL_PYTHON` or `python3`, sets checkout `src` on the import path, and uses `exec` with literal arguments. With no arguments launch Tk; with a CLI subcommand do not require Tk. Check for interpreter support and show a useful error if Tk is absent. Do not install dependencies, auto-start a tunnel/service, or add a startup agent. A signed/notarized .app is out of scope; the launch artifact is the script and functioning window.
4. **Persist privately.** Use `~/Library/Application Support/multi_modal` by default on Mac and an explicit test/data override via `XDG_DATA_HOME`; the Linux location remains unchanged. Create user-only application directories and private files, including SQLite sidecars, and keep history outside the checkout. No credentials or prompt/reply text in diagnostic logs. Never put a writable queue database on SMB, sync storage, or a shared volume.
5. **Keep the inference boundary narrow.** Connect only to an explicit literal loopback HTTP address and port in the Mac path; reject credentials, paths, query/fragment, redirects, and proxy fallback. Reuse configured `MULTI_MODAL_ROUTER_URL`, `MULTI_MODAL_QWEN_MODEL`, and `MULTI_MODAL_CONTEXT_TOKENS` (set to the serving profile, not assumed). Use `/v1/models` (existing compatible `/models` fallback), `/v1/chat/completions/input_tokens` and `/v1/chat/completions`. Do not approximate the token count or bypass the current token limit if tokenization is missing; report an incompatible backend. A catalog response or an open socket is not proof of generation. Distinguish offline/connection timeout, missing or ambiguous model, token-budget or tokenizer failure, malformed/empty completion, and successful answer. No silent fallback to another model, provider, or local Mac inference.

### Expected operator flow after implementation

On the approved Linux serving side first verify the actual endpoint, serving model ID, context size and inference capacity. For SSH, an approved existing SSH host must already be able to reach the verified Qwen endpoint on its own loopback. Run this on the Mac in a separate terminal; set the two shell variables to verified values. Use normal host-key verification and the supplied account; do not relax SSH trust checks.

```sh
ssh -N -o ExitOnForwardFailure=yes \
  -L "127.0.0.1:19931:127.0.0.1:${LINUX_QWEN_PORT:?set the verified Qwen port}" \
  "${APPROVED_SSH_HOST_ALIAS:?set the approved SSH host alias}"
```

If the service is cluster-only, the authorized Linux-side cluster operator establishes the existing private loopback binding first. Do not target a guessed ClusterIP, expose a Service publicly, or provision kubeconfig on the Mac. If the tunnel operator or endpoint is unknown, stop at offline tests and record the missing prerequisite. Coordinate the direct smoke so no other producer is submitting inference to the shared service at the same time.

In a second Mac terminal, from the checkout (commands below are the deliverable, not present on the baseline):

```sh
export MULTI_MODAL_ROUTER_URL=http://127.0.0.1:19931
export MULTI_MODAL_QWEN_MODEL='<EXACT_ADVERTISED_MODEL_ID>'
export MULTI_MODAL_CONTEXT_TOKENS='<VERIFIED_CONTEXT_TOKENS>'
sh scripts/launch-macos.sh doctor
sh scripts/launch-macos.sh ask --prompt 'What is 17 plus 25? Reply with the number.'
sh scripts/launch-macos.sh
```

The doctor reports interpreter architecture/version, optional Tk availability, local data root, connection, resolved model and tokenizer check without printing conversation content. Open the Mac window after the CLI worker exits. Send the same harmless test through the window, verify the answer is 42, then follow up with “Add 8 to that result” and verify 50 and the same model/thread. Quit and relaunch to verify the two turns persist. For the disconnect check, stop the Mac forward; confirm a new request visibly blocks without producing a fabricated answer or invoking a repair. Re-establish the forward and submit an explicit fresh request. Do not reuse task content in committed evidence.

## Acceptance and evidence

| Gate | Required evidence |
| --- | --- |
| Offline contract | Local mock proves configured model ID is sent, token count precedes generation, success/follow-up persist, wrong/ambiguous model and missing tokenizer block, malformed/empty responses fail, redirect and non-loopback values are rejected, no automatic resend, lock excludes a second process. Test in a temporary XDG root; no external service required. |
| Shell and UI | `sh -n scripts/launch-macos.sh`, `make test-macos`, actual Mac CLI startup and native Tk window launch from a clean arm64 checkout; also verify launching from a different working directory and useful failure if Tk is unavailable. |
| Live Mac → Qwen | Approved forward, catalog and tokenizer, successful nonempty Qwen answers through the app, persisted follow-up after relaunch, controlled disconnect/reconnect; tie the receipt to exact code SHA and deployed model ID. |
| Linux regression | `make check` and `make test` on Linux plus GTK launch smoke, with target/version/results and skipped checks identified. |
| Privacy and review | No secrets/private addresses/conversation dumps in Git. No behavior changes to Linux apply/review safety. Record implementation, offline checks, actual Mac smoke and live inference separately. |

Report exact SHA, Python/OS versions, timestamps, deltas, and redacted results. If directly comparing throughput, record prompt/context, generated token count, model/profile, warm-up and repeated runs with comparable inputs. API round-trip latency is not decoding tokens/sec.

## Phase 2: backend coding queue, separate from the pilot

After Phase 1 acceptance, implement the [private queue architecture](https://github.com/pskeffington/network_security/pull/15) only against a reviewed contract. One durable Linux queue owns submit/status/result; both clients authenticate, results are scoped to the submitting identity, and one worker calls the same Qwen service. Persist idempotency keys bound to requester and payload; fence stale leases; cap attempts; publish at most one result per logical job. For the first job type, generate a proposed diff from an explicitly approved, bounded source snapshot; never execute it, auto-apply it, commit, push, or deploy. Validate terminal states by submitting from Mac and Linux, dropping the Mac connection, reconnecting, retrying the same idempotency key, and checking that unauthorized access and stale writes are rejected. Disable the direct Mac worker in queue mode so it cannot contend with the authoritative worker. No shared writable SQLite and no cluster credentials on the Mac.
