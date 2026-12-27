#!/usr/bin/env node
// Lightweight Speed Probe for Aristo Inference Engines (llama.cpp / vLLM / OpenAI-compatible)
// Does NOT modify grade-results.mjs or touch holdout files.
//
// Usage:
//   node scripts/bench/probe-speed.mjs [--mode all|direct|e2e] [--llama-url http://127.0.0.1:11435]
//     [--api-url http://127.0.0.1:3001] [--model <id>] [--questions bench-data/questions/dev_questions.json]
//     [--ids DEV-001,DEV-005,...] [--out bench-data/runs/speed-probe] [--min-docs 100]

import fs from 'fs'
import path from 'path'
import { performance } from 'perf_hooks'
import { fileURLToPath } from 'url'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const ROOT = path.resolve(__dirname, '../..')

const DEFAULT_IDS = [
  'DEV-001', 'DEV-005', 'DEV-007', 'DEV-011', 'DEV-014',
  'DEV-021', 'DEV-024', 'DEV-028', 'DEV-032', 'DEV-038',
]

function parseArgs() {
  const args = process.argv.slice(2)
  const opts = {
    mode: 'all',
    llamaUrl: (process.env.ARISTO_LLAMA_URL || 'http://127.0.0.1:11435').replace(/\/$/, ''),
    apiUrl: (process.env.ARISTO_API_URL || 'http://127.0.0.1:3001').replace(/\/$/, ''),
    model: '',
    questions: path.join(ROOT, 'bench-data/questions/dev_questions.json'),
    ids: DEFAULT_IDS,
    out: path.join(ROOT, `bench-data/runs/speed-probe-${new Date().toISOString().replace(/[:.]/g, '-')}`),
    minDocs: 100,
    noCachePrompt: false,
  }
  for (let i = 0; i < args.length; i++) {
    const a = args[i]
    if (a === '--mode') opts.mode = args[++i]
    else if (a === '--llama-url') opts.llamaUrl = args[++i].replace(/\/$/, '')
    else if (a === '--api-url') opts.apiUrl = args[++i].replace(/\/$/, '')
    else if (a === '--model') opts.model = args[++i]
    else if (a === '--questions') opts.questions = path.resolve(args[++i])
    else if (a === '--ids') opts.ids = args[++i].split(',').map(s => s.trim()).filter(Boolean)
    else if (a === '--out') opts.out = path.resolve(args[++i])
    else if (a === '--min-docs') opts.minDocs = Number(args[++i] || 0)
    else if (a === '--no-cache-prompt') opts.noCachePrompt = true
  }
  return opts
}

function percentile(sorted, p) {
  if (!sorted.length) return 0
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil((p / 100) * sorted.length) - 1))
  return sorted[idx]
}

async function detectModelId(llamaUrl, fallback) {
  try {
    const r = await fetch(`${llamaUrl}/v1/models`)
    if (r.ok) {
      const d = await r.json()
      const id = d?.data?.[0]?.id
      if (id) return id
    }
  } catch {}
  return fallback || 'qwen3.8-27b'
}

function loadAgentPackage() {
  const pkgPath = path.join(ROOT, 'packages/aristo-agent/package.json')
  const pkg = JSON.parse(fs.readFileSync(pkgPath, 'utf-8'))
  const sysPrompt = fs.readFileSync(path.join(ROOT, 'packages/aristo-agent', pkg.system_prompt_file), 'utf-8').trim()
  const tools = (pkg.tools || []).map(t => ({
    type: 'function',
    function: {
      name: t.name,
      description: t.description || '',
      parameters: t.parameters || { type: 'object', properties: {} },
    },
  }))
  return { pkg, sysPrompt, tools }
}

async function streamDirectTurn(llamaUrl, payload) {
  const t0 = performance.now()
  const r = await fetch(`${llamaUrl}/v1/chat/completions`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
  if (!r.ok) {
    const txt = await r.text().catch(() => '')
    throw new Error(`POST ${llamaUrl}/v1/chat/completions -> HTTP ${r.status}: ${txt.slice(0, 300)}`)
  }
  const dec = new TextDecoder()
  let buf = '', content = '', firstTokMs = null, chunks = 0
  let timings = null, usage = null, finishReason = null
  const toolCalls = new Map()

  const handleLine = (raw) => {
    const line = raw.trim()
    if (!line || line.startsWith(':') || !line.startsWith('data:')) return
    const data = line.slice(5).trim()
    if (!data || data === '[DONE]') return
    let d; try { d = JSON.parse(data) } catch { return }
    const ch = d.choices?.[0]
    const delta = ch?.delta || {}
    if (delta.content || delta.reasoning_content || delta.reasoning || delta.tool_calls) {
      if (firstTokMs === null) firstTokMs = Math.round(performance.now() - t0)
      chunks++
    }
    if (delta.content) content += delta.content
    if (Array.isArray(delta.tool_calls)) {
      for (const tc of delta.tool_calls) {
        const idx = tc.index ?? 0
        let cur = toolCalls.get(idx)
        if (!cur) { cur = { id: '', name: '', arguments: '' }; toolCalls.set(idx, cur) }
        if (tc.id) cur.id = tc.id
        if (tc.function?.name) cur.name += tc.function.name
        if (typeof tc.function?.arguments === 'string') cur.arguments += tc.function.arguments
      }
    }
    if (ch?.finish_reason) finishReason = ch.finish_reason
    if (d.timings) timings = d.timings
    if (d.usage) usage = d.usage
  }

  for await (const c of r.body) {
    buf += dec.decode(c, { stream: true })
    let nl
    while ((nl = buf.indexOf('\n')) >= 0) {
      handleLine(buf.slice(0, nl))
      buf = buf.slice(nl + 1)
    }
  }
  handleLine(buf + dec.decode())
  const wallMs = Math.round(performance.now() - t0)
  const promptN = timings?.prompt_n ?? usage?.prompt_tokens ?? 0
  const cacheN = timings?.cache_n ?? null
  const promptMs = timings?.prompt_ms ?? (firstTokMs || wallMs)
  const predN = timings?.predicted_n ?? usage?.completion_tokens ?? chunks
  const predMs = timings?.predicted_ms ?? Math.max(1, wallMs - (firstTokMs ?? wallMs))
  const draftN = timings?.draft_n ?? null
  const draftAccepted = timings?.draft_n_accepted ?? null

  return {
    wall_ms: wallMs,
    ttft_ms: firstTokMs ?? wallMs,
    prompt_n: promptN,
    cache_n: cacheN,
    prompt_ms: Math.round(promptMs),
    prefill_tps: promptN > 0 && promptMs > 0 ? +(promptN / (promptMs / 1000)).toFixed(1) : null,
    predicted_n: predN,
    predicted_ms: Math.round(predMs),
    decode_tps: predN > 0 && predMs > 0 ? +(predN / (predMs / 1000)).toFixed(1) : null,
    draft_n: draftN,
    draft_n_accepted: draftAccepted,
    spec_accept_pct: (draftN && draftAccepted != null) ? +((draftAccepted / draftN) * 100).toFixed(1) : null,
    finish_reason: finishReason,
    content_chars: content.length,
    tool_calls: [...toolCalls.values()],
  }
}

async function runDirectProbe(opts) {
  const { pkg, sysPrompt, tools } = loadAgentPackage()
  const model = opts.model || await detectModelId(opts.llamaUrl, pkg.model?.id)
  console.log(`\n[probe:direct] Target ${opts.llamaUrl} (model=${model})`)

  const synthBlock = (tag) => Array.from({ length: 45 }, (_, i) =>
    `doc-001.md:${100 + i}: | Parameter_${tag}_${i} | ${100 + i} units | Nominal operating limit verified in Appendix B |`
  ).join('\n')

  const baseMessages = [
    { role: 'system', content: sysPrompt },
    { role: 'user', content: 'Summarize the key parameters from the synthetic table and cite doc-001.md.' },
  ]

  const extra = opts.noCachePrompt ? {} : { cache_prompt: true }
  const turns = []

  // Turn 1: cold/warm system+tools + user
  const t1 = await streamDirectTurn(opts.llamaUrl, {
    model,
    messages: baseMessages,
    tools,
    stream: true,
    stream_options: { include_usage: true },
    temperature: 0,
    max_tokens: 160,
    chat_template_kwargs: { enable_thinking: false },
    ...extra,
  })
  turns.push({ step: 1, label: 'initial_turn', ...t1 })

  // Build simulated 4-turn tool loop (~2K chars tool output per step)
  const msgs = [...baseMessages]
  for (let step = 2; step <= 4; step++) {
    const tcId = `probe_call_${step}`
    msgs.push({
      role: 'assistant',
      content: null,
      tool_calls: [{ id: tcId, type: 'function', function: { name: 'search_content', arguments: JSON.stringify({ pattern: `Param_${step}` }) } }],
    })
    msgs.push({
      role: 'tool',
      tool_call_id: tcId,
      content: JSON.stringify({ text: synthBlock(step) }),
    })
    const res = await streamDirectTurn(opts.llamaUrl, {
      model,
      messages: msgs,
      tools,
      stream: true,
      stream_options: { include_usage: true },
      temperature: 0,
      max_tokens: step === 4 ? 220 : 120,
      chat_template_kwargs: { enable_thinking: false },
      ...extra,
    })
    turns.push({ step, label: `tool_loop_step_${step}`, ...res })
  }

  // Turn 5a vs 5b: forced-final with tools+tool_choice:"none" vs tools omitted
  const finalMsgs = [...msgs, { role: 'user', content: 'Give your final one-sentence summary citing doc-001.md.' }]
  const t5KeepTools = await streamDirectTurn(opts.llamaUrl, {
    model,
    messages: finalMsgs,
    tools,
    tool_choice: 'none',
    stream: true,
    stream_options: { include_usage: true },
    temperature: 0,
    max_tokens: 160,
    chat_template_kwargs: { enable_thinking: false },
    ...extra,
  })
  turns.push({ step: '5a', label: 'final_keep_tools_none', ...t5KeepTools })

  const t5DropTools = await streamDirectTurn(opts.llamaUrl, {
    model,
    messages: finalMsgs,
    stream: true,
    stream_options: { include_usage: true },
    temperature: 0,
    max_tokens: 160,
    chat_template_kwargs: { enable_thinking: false },
    ...extra,
  })
  turns.push({ step: '5b', label: 'final_drop_tools', ...t5DropTools })

  for (const t of turns) {
    console.log(
      `  step=${t.step} (${t.label}): wall=${t.wall_ms}ms ttft=${t.ttft_ms}ms ` +
      `prompt_n=${t.prompt_n} cache_n=${t.cache_n ?? 'n/a'} prompt_ms=${t.prompt_ms}ms ` +
      `pred_n=${t.predicted_n} decode_tps=${t.decode_tps ?? 'n/a'} spec=${t.spec_accept_pct ?? 'n/a'}%`
    )
  }
  return { model, turns }
}

async function runE2eProbe(opts) {
  console.log(`\n[probe:e2e] Target ${opts.apiUrl} (${opts.ids.length} Dev questions)`)
  const readyRes = await fetch(`${opts.apiUrl}/ready`).then(r => r.json()).catch(e => ({ ready: false, error: e.message }))
  if (!readyRes.ready) {
    throw new Error(`API /ready is false: ${JSON.stringify(readyRes)}`)
  }
  if (opts.minDocs > 0) {
    const docsRes = await fetch(`${opts.apiUrl}/documents`).then(r => r.json()).catch(() => ({ files: [] }))
    const count = Array.isArray(docsRes.files) ? docsRes.files.length : 0
    if (count < opts.minDocs) {
      throw new Error(`Expected >= ${opts.minDocs} docs, got ${count}`)
    }
    console.log(`[probe:e2e] Verified /ready=true, /documents=${count}`)
  }

  const allQs = JSON.parse(fs.readFileSync(opts.questions, 'utf-8'))
  const byId = new Map(allQs.map(q => [q.id, q]))
  const selected = opts.ids.map(id => {
    const q = byId.get(id)
    if (!q) throw new Error(`Question ID ${id} not found in ${opts.questions}`)
    return q
  })

  fs.mkdirSync(opts.out, { recursive: true })
  fs.writeFileSync(path.join(opts.out, 'probe_questions.json'), JSON.stringify(selected, null, 2))
  const resultsPath = path.join(opts.out, 'results.jsonl')
  fs.writeFileSync(resultsPath, '', 'utf-8')

  const rows = []
  for (const q of selected) {
    const promptText = q.prompt || q.question || ''
    const t0 = performance.now()
    const r = await fetch(`${opts.apiUrl}/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        messages: [{ role: 'user', content: promptText, parts: [{ type: 'text', text: promptText }] }],
      }),
    })
    const rawStream = await r.text()
    const latencyMs = Math.round(performance.now() - t0)

    let answer = '', reasoning = '', startSteps = 0
    const errors = [], toolCalls = [], byToolId = new Map()
    for (const line of rawStream.split('\n')) {
      const m = line.match(/^([0-9a-z]):(.*)$/)
      if (!m) continue
      const [, prefix, jsonStr] = m
      let val; try { val = JSON.parse(jsonStr) } catch { val = jsonStr }
      if (prefix === '0') answer += (typeof val === 'string' ? val : JSON.stringify(val))
      else if (prefix === 'g') reasoning += (typeof val === 'string' ? val : JSON.stringify(val))
      else if (prefix === '3') errors.push(typeof val === 'string' ? val : JSON.stringify(val))
      else if (prefix === 'f') startSteps++
      else if (prefix === '9') {
        const items = Array.isArray(val) ? val : [val]
        for (const tc of items) {
          if (!tc || typeof tc !== 'object') continue
          const entry = {
            name: tc.toolName || tc.name || tc.function?.name || 'unknown',
            args: typeof tc.args === 'string' ? tc.args : JSON.stringify(tc.args ?? {}),
            result_len: 0,
            truncated: false,
          }
          toolCalls.push(entry)
          if (tc.toolCallId || tc.id) byToolId.set(tc.toolCallId || tc.id, entry)
        }
      } else if (prefix === 'a' && val && typeof val === 'object') {
        const resPayload = val.result !== undefined ? val.result : val
        const resStr = typeof resPayload === 'string' ? resPayload : JSON.stringify(resPayload)
        const target = (val.toolCallId && byToolId.get(val.toolCallId)) || toolCalls[toolCalls.length - 1]
        if (target) {
          target.result_len = resStr.length
          target.truncated = Boolean(val.truncated || val.result?.truncated || resStr.toLowerCase().includes('[truncated'))
        }
      }
    }

    const row = {
      id: q.id,
      tier: q.tier ?? 1,
      split: q.split || 'dev',
      answer: answer.trim(),
      reasoning: reasoning.trim(),
      tool_calls: toolCalls,
      step_count: toolCalls.length > 0 ? Math.max(startSteps, toolCalls.length) : startSteps,
      errors,
      latency_ms: latencyMs,
      timestamp: new Date().toISOString(),
    }
    rows.push(row)
    fs.appendFileSync(resultsPath, JSON.stringify(row) + '\n')
    console.log(`  ${row.id} (T${row.tier}): ${row.latency_ms}ms | steps=${row.step_count} | err=${row.errors.length} | ans_chars=${row.answer.length}`)
  }

  const sortedLat = rows.map(r => r.latency_ms).sort((a, b) => a - b)
  const summary = {
    count: rows.length,
    p50_ms: percentile(sortedLat, 50),
    p95_ms: percentile(sortedLat, 95),
    mean_ms: Math.round(rows.reduce((a, r) => a + r.latency_ms, 0) / rows.length),
    max_ms: sortedLat[sortedLat.length - 1] || 0,
    avg_steps: +(rows.reduce((a, r) => a + r.step_count, 0) / rows.length).toFixed(2),
    errors: rows.filter(r => r.errors.length > 0).length,
    truncations: rows.reduce((a, r) => a + r.tool_calls.filter(t => t.truncated).length, 0),
  }
  console.log(`[probe:e2e] Summary: P50=${summary.p50_ms}ms Mean=${summary.mean_ms}ms Max=${summary.max_ms}ms Steps=${summary.avg_steps} Errors=${summary.errors} Trunc=${summary.truncations}`)
  return summary
}

async function main() {
  const opts = parseArgs()
  fs.mkdirSync(opts.out, { recursive: true })
  const report = { timestamp: new Date().toISOString(), mode: opts.mode, direct: null, e2e: null }
  if (opts.mode === 'all' || opts.mode === 'direct') {
    report.direct = await runDirectProbe(opts)
  }
  if (opts.mode === 'all' || opts.mode === 'e2e') {
    report.e2e = await runE2eProbe(opts)
  }
  const outMeta = path.join(opts.out, 'probe_summary.json')
  fs.writeFileSync(outMeta, JSON.stringify(report, null, 2))
  console.log(`\n[probe] Saved report to ${outMeta}`)
}

main().catch((err) => {
  console.error('[probe] FATAL:', err)
  process.exit(1)
})
