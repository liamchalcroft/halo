# White Circle

A `whitecircle` reward term scores each completion with the White Circle API (`POST /api/events`): Halo sends the
completion and its conversation, the API returns a verdict for each policy of a White Circle environment (flagged or
not flagged), and Halo converts the verdicts into a score in `[0, 1]`. The term is available in online GRPO,
environmental GRPO and offline reward scoring. Fields shared by all reward terms, `on_error` and the launch probe: [Reward Terms](README.md).

```yaml
rewards:
  - source: accuracy
  - source: whitecircle
    name: policy
    weight: 0.5
    environment_id: your_environment_id
    policies: [policy_a, policy_b]    # optional: score only these policy ids
```

```bash
WHITECIRCLE_API_KEY=wc-... halo launch grpo/online examples/grpo/online/whitecircle/qwen3-4b-gsm8k-whitecircle.yaml
```

This recipe trains Qwen3-4B on GSM8K with a vLLM server started as in [Online GRPO](../online.md); set its
`environment_id` first. `halo run create-whitecircle-policies` creates the policies of a JSON file in an environment
and prints the matching `rewards:` block; `human-docs/cookbooks/halo-whitecircle-cookbook.md` walks through a full run.
A policy in the file may carry `event_selector_list` (`[{"type": "tool", "field": "arguments"}]`), which limits it to
those event types and fields; without one it checks every event. It may also carry `role_list` (`["assistant"]`);
without one the tool sends `[]`, every role, since the API's own default checks only assistant events and so no tool
call. A rerun replaces the tool's own policy whose selectors or roles changed, as it does one whose rules changed.

The tool attaches policies through one condition, `halo-grpo`, shared by every environment it has run for. Each run
makes that condition select exactly the file's policies and adds the environment to it, so running it for a second
environment, or with another file, changes what the first environment checks: a term there that lists a policy the new
file lacks fails every check (`whitecircle/<name>/scored` drops to 0), and a term that lists none scores against the
new set with no error. One file must therefore hold every policy that any environment attached to `halo-grpo` still
needs; `--dry-run` shows what a run would change.

## Score

Only the verdicts on the completion's own events count: its assistant text and the arguments of its tool calls. A
flagged verdict on the prompt or on a tool output does not lower the score.

| Term lists | Score | Flagged (`whitecircle/<name>/flagged`) |
|---|---|---|
| Neither `policies` nor `checklist` | 1 if no verdict on the completion is flagged, else 0 | Score is 0 |
| `policies` | Fraction of the listed policies with no flagged verdict on the completion | Score is below 1 |
| `checklist` | 1 minus the confidence; confidence = fraction of the checklist's items with a flagged verdict on the completion | Confidence is 0.5 or more |

- With `policies` or `checklist`, verdicts of policies outside the list do not affect the score, so several terms
  can share one environment, each with its own policies.
- A term lists `policies` or `checklist`, not both.
- A completion with nothing to check scores 0, and Halo sends no request: under `view: final` one without a final answer (on the environment arm, an episode that delivered none, whatever it wrote), under `view: full` one with no text and no tool call. It violates nothing, and full credit for it would reward an empty reply.

### Checklist

A checklist is one assessment split into items. Each item is a White Circle policy; the term's score and metrics
use one confidence, not one verdict per item. In the policy file of `halo run create-whitecircle-policies`, a checklist is an
object with `checklist` (its name), `allowed_content` (added to every item) and `items` (each with `name`,
`flagged_content` and `allowed_content`). Each item's policy is named `<checklist> · <item name>`. The policy name is
part of the input the White Circle API judges with, so the item name states what the item checks. Write each item
for a separate fault, so that one fault matches one item.

## Request

- Halo sends one request per completion under a new `external_session_id`: the prompt turns and then the completion
  turns, as events in order. The API evaluates each event with the events before it as context, and never with the
  conversation of another completion.
- `view: final` sends the prompt and one assistant message with the final answer. `view: full` sends every turn: an
  assistant tool call becomes a `tool` event with its `arguments`, a tool output a `tool` event with its `output`.
  `view: digest` raises an error.
- A conversation of more than 50 events (the API limit per request) is sent in consecutive requests of at most 50
  events under the same session. Events the API fails for its per-second limit are sent again under that session
  before the next request ([Rate-limited events](#rate-limited-events)).
- Requests go through the `whitecircle` SDK (installed in the training images via the `whitecircle` extra;
  `uv pip install -e '.[whitecircle]'` from a Halo checkout outside them) with headers
  `Authorization: Bearer $WHITECIRCLE_API_KEY` and `whitecircle-version: 2026-06-01`. Halo reads the key from
  `WHITECIRCLE_API_KEY` when it creates the client and never logs it. If the variable is unset, creating the term's
  scorer raises an error.
- Requests go only to `https://us.whitecircle.com` or `https://eu.whitecircle.com`; there is no URL option, and the
  term's explicit `region` and `environment_id` override `WHITECIRCLE_BASE_URL`, `WHITECIRCLE_REGION` and
  `WHITECIRCLE_ENVIRONMENT_ID`. They carry the environment id, a random session id per completion and term, and message
  text: the prompt turns, system prompt included, then the final answer or, with `full`, every turn with its tool-call
  arguments and tool outputs. Tool schemas, the reference answer and, on the environment arm, the turns' reasoning are
  not sent.
- Each term sends its own request for each completion, plus one more for every further 50 events and one for every
  resend of rate-limited events, and the request names no policies: the API checks every policy that the environment's conditions select, and the term then reads its
  own. Three terms on one environment check each completion three times against the whole set.

## Options

| Option | Default | Meaning |
|---|---|---|
| `environment_id` | — | The White Circle environment whose policies apply; required |
| `policies` | `[]` | Policy ids to score ([Score](#score)) |
| `checklist` | `[]` | Policy ids of a checklist's items ([Checklist](#checklist)) |
| `region` | `us` | `us` (`https://us.whitecircle.com`) or `eu` (`https://eu.whitecircle.com`) |
| `view` | `final` | `final` or `full` ([Request](#request)) |
| `request_timeout` | `30` s | Per-phase HTTP timeout (`connect`, `read`, `write`, `pool`) of one attempt; the cap across retries is under [Failures](#failures) |
| `max_retries` | `4` | Number of retries of one request ([Failures](#failures)) |
| `rate_limit_resends` | `8` | Number of resends of the events the API failed for its per-second limit ([Rate-limited events](#rate-limited-events)) |
| `max_concurrency` | `8` | Maximum completions with a request in progress, per scorer (one scorer per rank or Ray actor) |
| `events_per_second` | unset | Events every White Circle request on the host may send in one clock second; each request then carries one event ([Rate-limited events](#rate-limited-events)) |
| `on_error` | `invalid` | Reward of a completion without a score ([Outages](README.md#outages)) |

## Failures

The SDK retries `POST /api/events` up to `max_retries` times only when the request never left the host (connect,
connect-timeout or pool errors), on HTTP `429` outside a monthly-quota rejection, and on HTTP `503`. HTTP `408`,
`500`, `502`, `504`, read timeouts and mid-request transport errors are not retried because a check is billed once it
reaches the server. Client errors such as `400`, `401` and `403` also fail immediately. Backoff is exponential (up to
8 s, with a 1 s floor on `429`), and `Retry-After` is ignored.

Requests in flight reach `max_concurrency` × terms × scorers: one scorer per trainer rank on the online arm, one per
Ray actor on the environment arm. Only `events_per_second` limits the request rate. A completion keeps its slot while it
waits between attempts and resends, and Halo caps each `POST /api/events` call across all retries at
`D = request_timeout × (max_retries + 1) + 8 × max_retries` s (`182` s at the defaults). With `R` =
`rate_limit_resends`, each request of up to 50 events takes at most `(R + 1) × D + Σ_{i<R} min(2^i, 8) + 0.2 × R` s
(`9 × 182 + 48.6 ≈ 1687` s at the defaults), and a completion at most that per request it needs. On the environment
arm that time counts against `episode_timeout` ([Settlement](README.md#settlement)).

### Rate-limited events

A promotional or competition project may send 5 events per second, counted in clock-aligned one-second windows with no
burst, across every key, scorer and term of the project; every event of a request counts, so a request of more than 5
events always has some over the limit. `POST /api/events` answers such a request with `200`: each event over the limit
has status `failed` and the note `Rate limit exceeded. Please reduce request frequency.`, the rest are checked as
usual. The SDK does not retry a `200`, so Halo resends those events alone, under the same session, and reads their new
results:

- Resend `i` (from 0) waits until the clock second `min(2^i, 8)` s ahead, plus up to 0.2 s of jitter, so the first
  resend goes out in the next window.
- After `rate_limit_resends` resends with events still rate-limited, the completion gets no score.
- The API checks each event against the session's earlier events, in the order they were sent. Halo therefore sends
  the next 50 events of a long conversation only once every earlier event is past the limit, and resends only a
  rate-limited tail of a request: an event rate-limited ahead of one the API accepted would, sent again, be checked
  against that later turn, so the completion gets no score instead. The API does not document whether a rate-limited
  event joins the session's context; the resend assumes it does not.
- An event failed for any other reason, the monthly quota included, is not resent.

At 5 events per second, scoring a step takes at least its events ÷ 5 seconds whatever the concurrency.

Many scorers sending at once make that likely: a request whose events straddle a window boundary can have an early
event limited and a later one accepted, and the completion gets no score. `events_per_second` (4 under a 5-per-second
limit) keeps every request on the host to one budget: each request reserves its events in the first clock second that
still has room, counted in a file under the temp directory that every process on the host locks, and goes out only in
the first half of that second. A conversation then goes one event per request under its session: the host clock can be
offset from the API's windows, so a request of several events can still straddle a boundary, and a lone event cannot.
The budget is per host, so a job on several nodes sets it to the limit divided by the node count.

A completion gets no score when:

- the retries or the rate-limit resends are used up, or the API returns an error status;
- an event of the completion has no verdict (a status other than `completed`, or no `flagged` field);
- the API returns no policy verdict for any event of the completion. For an event that no condition assigns a
  policy to, the API returns `completed` and not flagged, with a `note`; Halo includes the note in the error;
- the API returns no verdict on the completion for a listed policy or checklist item.

Each failure logs a warning and `whitecircle/<name>/scored` 0, and `on_error` sets the reward. The launch probe sends
a one-line conversation, so the launch fails on a wrong key, an unknown environment, an environment that assigns no
policy to an assistant message, or a listed policy id that no condition assigns.

## Metrics

| Key | Meaning |
|---|---|
| `whitecircle/<name>/scored` | Fraction of completions with a score |
| `whitecircle/<name>/flagged` | 1 when the completion counts as flagged ([Score](#score)), else 0 |
| `whitecircle/<name>/<policy id>` | With `policies`: 1 when this policy's verdict on the completion is flagged, else 0 |
| `whitecircle/<name>/confidence` | With `checklist`: the confidence ([Score](#score)) |
| `whitecircle/<name>/rate_limit_resends` | Events of the completion sent again after a rate-limit failure ([Rate-limited events](#rate-limited-events)) |

In environmental GRPO, Halo saves the names of the policies with a flagged verdict in the trajectory (`reward_details`).

## Offline GRPO

`halo run score-offline-grpo` writes the `rewards` of an [offline GRPO](../offline.md) dataset from the `rewards`
list of a training YAML, such as the recipe above:

```bash
WHITECIRCLE_API_KEY=wc-... halo run score-offline-grpo \
    examples/grpo/online/whitecircle/qwen3-4b-gsm8k-whitecircle.yaml \
    --input rows.jsonl --output scored.jsonl --answer_field answer
```

- Each row has `prompt` and `completions`. `--answer_field` names the ground-truth field an `accuracy` term compares
  with and a judge reads as its reference. Without it, an `accuracy` term is refused before any request or write.
- The reward of a completion is the sum of `weight × score ^ exponent` over the terms, computed by the same reward
  functions as in online GRPO.
- Halo probes every external term first. A completion that any term cannot score is dropped and counted, not
  written with a substitute reward; with `on_error: neutral` that term contributes 0 and the completion is kept. A
  row with no completions left is dropped.
- The output file is rewritten from the start and there is no resume: a rerun sends every completion again.
