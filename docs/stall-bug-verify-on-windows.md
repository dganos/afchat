# Verifying the "answer just stops" fix on the real Windows machine

The fix makes every stop VISIBLE. You should no longer get a bubble that ends
with only the thinking, or half a sentence, and no message. Now you get either a
full answer or a red error box under the bubble that says why it stopped. The
English text in brackets in that box tells you which cause it was.

## 1. Install and open the logs
1. Build and install this branch the usual way (`build-windows-on-windows.ps1`), or run `npm run dev`.
2. Open the app and wait for the model to load.
3. Open the logs panel at the bottom of the window. Every line from the API starts
   with `[api]` and every line from the model server starts with `[llama-chat]` / `[llama-embed]`.
   In dev mode the same lines also show in the terminal.

## 2. What to ask
Ask each of these in a NEW conversation (Settings → clear history between them):
- A plain lookup, e.g. `מה המשקל המרבי של המסוק?` You should get a normal answer.
- A question that makes the model think for a long time and write a long answer,
  e.g. `סכם את כל נהלי החירום במסמכים, כולל כל המספרים והמגבלות, בפירוט מלא.`
  This is the question most likely to hit the output limit (`num_predict` = 2048 tokens).
- A question that needs several searches, e.g. one that compares values from two
  different documents.
- Repeat the questions that failed for you before. If you still have them, ask
  them word for word.

Try at least 10 questions. The bug was intermittent.

## 3. How to tell which cause it was
If an answer stops, read the red box and the `[api]` lines just before
`[api] response stream complete`:

| What you see | Cause | What it means |
|---|---|---|
| Box: `truncated: done_reason=length ...` and log `[api] chat: answer truncated by the output limit` | The answer hit `num_predict` | The model ran out of output tokens in the middle of the answer. If you see this often, `num_predict` (in the agent package) is too low. |
| Box: `no answer: done_reason=length ...` | The model hit `num_predict` before writing any answer | The same limit, hit before any answer text was emitted. |
| Box: `no answer: done_reason=stop, thinking=N chars, answer=0` | The model ended its turn without writing anything, two times in a row | This is model behaviour. The recovery nudge was tried and also came back empty. |
| Box: `llama-server stream ended without a done marker` | The connection to `llama-server` was cut, or the server crashed | Look for an error or a crash in the `[llama-chat]` lines at that moment, and check free RAM/VRAM. |
| Box: `llama-server error mid-stream: ...` | `llama-server` reported an error after it had started answering | The server's own text is in the box. |
| Box: `llama-server idle timeout: no bytes for 1200000 ms` | `llama-server` sent nothing for 20 minutes | The server is stuck, or still reading a very long prompt. |
| Box: `החיבור לשרת נקטע לפני סוף התשובה` | The UI's own connection to the API was cut | This one is rare and needs a closer look. Send the logs. |

Before this fix, the first five rows all ended silently. Separately, a prompt that
took the model server more than 300 s to read (a long conversation, or the first question
after Compact) failed inside Node's `fetch` with `fetch failed`. That 300 s limit is gone now.
If a log line says `transient llama-server connection drop, retrying`, that is still
the normal, harmless quick retry when a connection is reset.

## 4. Send back
- How many questions you asked, and how many stopped early.
- The text in the red box and about 30 log lines around it for each stop.
- If it was the `length` case: the `thinking=` and `answer=` numbers.

## Optional: a shorter idle timeout for testing
To check that the idle-timeout path works on the real machine, start the app with
`set ARISTO_LLAMA_IDLE_TIMEOUT_MS=5000`, then ask a question that needs several
searches. You should see the idle-timeout box instead of a freeze. Remove the variable afterwards.
