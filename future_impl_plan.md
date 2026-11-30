# Future Implementation Plan: Astraea as a Connected GitHub App

## 1. Goal

Astraea now runs through three GitHub Actions workflow files: `.github/workflows/pr-review.yml`, `.github/workflows/pr-chat.yml`, and `.github/workflows/periodic-review.yml`. Each target repository must copy those workflow files and store its own API keys or cloud credentials.

This plan describes how to convert Astraea into a connected GitHub App, similar to CodeRabbit. Repository owners install the app from GitHub, grant access to selected repositories, and receive automated reviews from `astraea[bot]` with no workflow files or secrets in their repositories.

## 2. Current Model vs. Connected GitHub App

| Aspect | Current Workflow Model | Connected GitHub App |
| :--- | :--- | :--- |
| Repository setup | Copy three YAML files and add secrets | Click Install on the GitHub App |
| Trigger source | GitHub Actions events inside target repo | Signed GitHub webhooks to Astraea server |
| GitHub authentication | Repository `GITHUB_TOKEN` (`github-actions[bot]`) | App private key, JWT, and 1-hour installation token (`astraea[bot]`) |
| AI credentials | Stored in each repository | Stored once in Astraea server and workers |
| Compute environment | GitHub-hosted runner per workflow run | Job queue and isolated worker containers |
| Index and LLM cache | Ephemeral per run (except `.astraea_baseline.json`) | Persistent per-repository index and SQLite `symbol_summaries` cache |

## 3. Target Architecture

Astraea already provides the four-layer indexer and review engine in `src/indexer/`, `src/storage/hybrid_store.py`, `src/mcp_server/code_index_server.py`, and `src/pr_bot/`. To operate as a GitHub App, add four components around that core.

### 3.1 GitHub App Registration

Register a GitHub App with these repository permissions:

- `Pull requests`: Read and write, to read PR metadata and post reviews or inline comments.
- `Issues`: Read and write, to reply to PR conversation comments.
- `Contents`: Read-only, to fetch base and head commits.
- `Checks`: Read and write, to publish status check runs such as pass or risk summaries.
- `Metadata`: Read-only.

Subscribe to these webhook events:

- `pull_request`: `opened`, `synchronize`, `reopened`, and `ready_for_review`.
- `issue_comment`: `created`, filtered to pull requests that contain `@astraea` or `/astraea`.
- `pull_request_review_comment`: `created`, filtered to inline threads that contain `@astraea` or `/astraea`.
- `installation` and `installation_repositories`: track installed, removed, and added repositories.

### 3.2 Webhook Ingress Service

GitHub requires a webhook response within 10 seconds, while Astraea compiles and indexes code. Run a lightweight HTTP service (for example with FastAPI) to accept events quickly:

1. Verify the `X-Hub-Signature-256` HMAC-SHA256 header with the webhook secret.
2. Check `X-GitHub-Delivery` against Redis or Postgres to drop duplicate deliveries.
3. Ignore bot comments and comments that contain `<!-- astraea-pr-review -->` or `<!-- astraea-pr-reply -->`.
4. Post an immediate acknowledgment (`eyes` reaction or a `queued` Check Run).
5. Push a job keyed by `(installation_id, repo_id, pr_number)` onto a queue and cancel older queued runs on new `synchronize` events.

### 3.3 GitHub App Client (`src/pr_bot/github_client.py`)

Move the GitHub API calls out of `.github/workflows/pr-review.yml` and `.github/workflows/pr-chat.yml` into a Python client module:

1. Sign a short-lived RS256 JWT (maximum 10 minutes) using the App ID and private key.
2. Exchange the JWT for an installation access token via `POST /app/installations/{installation_id}/access_tokens`.
3. Cache the installation token for about 50 minutes because each token expires after 60 minutes.
4. Submit atomic pull request reviews with `POST /repos/{owner}/{repo}/pulls/{pr_number}/reviews` instead of looping over individual inline comment calls.
5. Minimize or update older `<!-- astraea-pr-review -->` comments when new commits arrive.

### 3.4 Sandboxed Worker Containers

Astraea runs `clang-18` and `rustc` in `LLVMIRPass` (`src/indexer/llvm_ir_pass.py`) and `BinaryLifter` (`src/indexer/binary_lifter.py`). Even with `sanitize_compile_flags` and per-process limits, compiling untrusted PR code must not run inside the API server process.

Run each job in an ephemeral isolated worker container (for example Kubernetes Jobs with gVisor or Kata, Cloud Run Jobs, Fly Machines, or Firecracker) with Python 3.11, `git`, `clang-18`, `rustc`, and `astraea-code-indexer`:

1. Fetch only the needed `base_sha` and `head_sha` commits into a temporary workspace using `x-access-token:<token>` and `--filter=blob:none`.
2. Drop the GitHub token before running analysis and disable outbound network access during compilation and indexing.
3. Set `ASTRAEA_ALLOWED_ROOTS` to the temporary checkout directory and run as a non-root user with strict CPU, memory, disk, and timeout limits.
4. Execute `analyze_git_pr` (`src/pr_bot/analyzer.py`) to build `PRReviewReport`.
5. Run `generate_vertex_gemini_review` or `generate_pr_reply` and `verify_review_claims` (`src/pr_bot/gemini_reviewer.py`) with service-managed credentials.
6. Post the review, inline comments, and Check Run result through `github_client.py`, then destroy the temporary workspace.

## 4. Existing Codebase Gaps to Fix

Four adjustments in the current codebase will make the connected app fast and reliable:

1. **Pass persistent storage to Stage 4 helper classification:** `analyze_pr_directories` (`src/pr_bot/analyzer.py`) currently creates in-memory `CodeIndexPipeline()` instances, and `generate_vertex_gemini_review` (`src/pr_bot/gemini_reviewer.py`) calls `classify_custom_guard_helpers` without `store`. Wire a persistent `HybridCodeStore` (`src/storage/hybrid_store.py`) so the SQLite `symbol_summaries` cache reuses helper classifications across PRs.
2. **Scope or cache indexing on large repositories:** `analyze_pr_directories` indexes both full `base_dir` and `head_dir` worktrees on every PR. Persist base-branch `CodeIndexPipeline` snapshots per repository and run incremental updates on `head_dir`, or fall back to changed-file plus 1-hop CPG scoping above a repository size threshold.
3. **Decouple workspace checkout from the CLI:** `src/pr_bot/cli.py` assumes `--repo` already points to a checked-out local git tree. Add a checkout helper that fetches `base_sha` and `pull/{pr_number}/head` for fork PRs without executing repository hooks or workflows.
4. **Add per-repository configuration (`.astraea.yaml`):** Read an optional `.astraea.yaml` file in the target repository to configure ignored paths, `complexity_threshold`, draft PR handling, auto-review triggers, and preferred model.

## 5. Rollout Phases

1. **Phase 1: Extract the GitHub Client.** Create `src/pr_bot/github_client.py`, switch PR inline reviews to the atomic GitHub Pull Request Review API, and pass a persistent `HybridCodeStore` to `classify_custom_guard_helpers`.
2. **Phase 2: Single-Tenant Beta App.** Add `src/server/` with a FastAPI webhook handler, a Redis job queue, a worker container `Dockerfile` (`python:3.11`, `clang-18`, `rustc`), and `.astraea.yaml` parsing. Install the GitHub App on selected repositories to test `pull_request` and `@astraea` replies end to end.
3. **Phase 3: Multi-Tenant Production App.** Add Postgres for installation state, delivery deduplication, and per-tenant quotas. Move worker execution to network-isolated microVMs or sandboxed Kubernetes Jobs, persist encrypted per-repository index snapshots in object storage, and add a web UI for GitHub App setup and repository settings.
