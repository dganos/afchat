// Fake llama-server for tests: speaks the OpenAI-compatible HTTP endpoints that
// api/chat.js calls (/health, /v1/models, /v1/chat/completions SSE, /v1/embeddings),
// with scripted streaming turns so failure modes (thinking-only turns,
// finish_reason "length", cut stream without done, mid-stream error, long silence)
// can be reproduced deterministically without a GPU or real model.

const http = require('http')

const MODEL = 'qwen4-35b-a3b'
const sleep = (ms) => new Promise((r) => setTimeout(r, ms))

function createFakeLlama() {
  let script = []
  const chatRequests = []   // bodies of streaming /v1/chat/completions requests
  const closedEarly = []    // indexes of streaming requests the CLIENT closed early

  const server = http.createServer(async (req, res) => {
    let raw = ''
    for await (const c of req) raw += c
    let body = {}
    try { body = raw ? JSON.parse(raw) : {} } catch { /* ignore */ }
    const json = (code, obj) => { res.writeHead(code, { 'Content-Type': 'application/json' }); res.end(JSON.stringify(obj)) }

    if (req.url === '/health') return json(200, { status: 'ok' })
    if (req.url === '/v1/models') return json(200, { object: 'list', data: [{ id: MODEL, object: 'model' }] })
    if (req.url === '/v1/embeddings') {
      const inputs = Array.isArray(body.input) ? body.input : [body.input || '']
      return json(200, {
        object: 'list',
        data: inputs.map((_, i) => ({ object: 'embedding', index: i, embedding: [1, 0, 0] })),
      })
    }
    if (req.url !== '/v1/chat/completions') return json(404, { error: 'fake: unknown endpoint' })

    if (body.stream === false) {  // warm-up or /compact
      return json(200, {
        id: 'chatcmpl-fake',
        object: 'chat.completion',
        model: MODEL,
        choices: [{ index: 0, message: { role: 'assistant', content: 'hi' }, finish_reason: 'stop' }],
        usage: { prompt_tokens: 10, completion_tokens: 1 },
      })
    }

    const idx = chatRequests.length
    chatRequests.push(body)
    const turn = script.shift() || { chunks: [{ content: '(fake: script exhausted)' }] }
    let finished = false
    res.on('close', () => { if (!finished) closedEarly.push(idx) })

    if (turn.headerDelayMs) await sleep(turn.headerDelayMs)
    if (res.destroyed) return
    res.writeHead(200, { 'Content-Type': 'text/event-stream' })
    const sse = (obj) => res.write(`data: ${JSON.stringify(obj)}\n\n`)
    const base = () => ({ id: `chatcmpl-fake-${idx}`, object: 'chat.completion.chunk', model: MODEL })

    if (turn.raw) {
      for (const piece of turn.raw) { if (res.destroyed) return; res.write(piece); await sleep(turn.chunkDelayMs ?? 5) }
      finished = true
      return res.end()
    }
    for (const ch of turn.chunks || []) {
      if (res.destroyed) return
      if (ch.silenceMs) { await sleep(ch.silenceMs); continue }
      const delta = {}
      if (ch.content) delta.content = ch.content
      if (ch.thinking) delta.reasoning_content = ch.thinking
      if (ch.tool_calls) delta.tool_calls = ch.tool_calls
      sse({ ...base(), choices: [{ index: 0, delta, finish_reason: null }] })
      if (turn.chunkDelayMs) await sleep(turn.chunkDelayMs)
    }
    if (res.destroyed) return
    const end = turn.end || 'done'
    finished = true
    if (end === 'cut') return res.end()
    if (end === 'destroy') { await sleep(30); return res.socket.destroy() }
    if (end === 'error') { sse({ error: { message: turn.errorText || 'fake runner error' } }); return res.end() }
    sse({
      ...base(),
      choices: [{ index: 0, delta: {}, finish_reason: turn.doneReason || 'stop' }],
      usage: { prompt_tokens: 10, completion_tokens: 20 },
    })
    res.write('data: [DONE]\n\n')
    res.end()
  })

  return {
    MODEL,
    listen: (port = 0) => new Promise((r) => server.listen(port, '127.0.0.1', () => r(server.address().port))),
    close: () => new Promise((r) => { server.closeAllConnections?.(); server.close(() => r()) }),
    setScript: (turns) => { script = turns.slice(); chatRequests.length = 0; closedEarly.length = 0 },
    remaining: () => script.length,
    chatRequests,
    closedEarly,
  }
}

module.exports = { createFakeLlama }
