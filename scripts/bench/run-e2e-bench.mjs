#!/usr/bin/env node
// Aristo E2E Benchmark Runner
// Usage:
//   node scripts/bench/run-e2e-bench.mjs --questions <file> --out <dir> [--build-embeddings] [--resume] [--retry-errors] [--on-crash-cmd <cmd>]

import fs from 'fs'
import path from 'path'
import { performance } from 'perf_hooks'
import { execSync } from 'child_process'

const API_URL = (process.env.ARISTO_API_URL || 'http://127.0.0.1:3001').replace(/\/$/, '')
const READY_POLL_MS = Number(process.env.ARISTO_BENCH_READY_POLL_MS || 3000)
const READY_MAX_POLLS = Number(process.env.ARISTO_BENCH_READY_MAX_POLLS || 25)

function parseArgs() {
  const args = process.argv.slice(2)
  const opts = {
    questions: null,
    out: null,
    buildEmbeddings: false,
    resume: false,
    retryErrors: false,
    onCrashCmd: null,
    minDocs: 0
  }
  for (let i = 0; i < args.length; i++) {
    if (args[i] === '--questions') opts.questions = args[++i]
    else if (args[i] === '--out') opts.out = args[++i]
    else if (args[i] === '--build-embeddings') opts.buildEmbeddings = true
    else if (args[i] === '--resume') opts.resume = true
    else if (args[i] === '--retry-errors') { opts.resume = true; opts.retryErrors = true }
    else if (args[i] === '--on-crash-cmd') opts.onCrashCmd = args[++i]
    else if (args[i] === '--min-docs') opts.minDocs = Number(args[++i] || 0)
  }
  return opts
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms))

async function fetchJson(pathname, init) {
  try {
    const r = await fetch(`${API_URL}${pathname}`, init)
    const text = await r.text()
    let data = null
    try { data = JSON.parse(text) } catch { data = text }
    return { status: r.status, ok: r.ok, data }
  } catch (e) {
    return { status: 0, ok: false, data: e.message }
  }
}

const CRASH_ERR_RE = /ECONNREFUSED|ECONNRESET|fetch failed|bad allocation|stream ended without a done marker|connection dropped mid-stream|socket hang up|returned 503|Loading model/i

function isCrashError(errMsg) {
  return CRASH_ERR_RE.test(String(errMsg || ''))
}

function isAlreadyDeadConnError(errMsg) {
  return /ECONNREFUSED|fetch failed|returned 503|Loading model/i.test(String(errMsg || ''))
}

function isLoadingModelError(errMsg) {
  return /returned 503|Loading model/i.test(String(errMsg || ''))
}

async function verifyDocsCount(minDocs) {
  if (!minDocs || minDocs <= 0) return true
  const docsRes = await fetchJson('/documents')
  const count = Array.isArray(docsRes.data?.files) ? docsRes.data.files.length : -1
  if (!docsRes.ok || count < minDocs) {
    console.error(`[bench] CRITICAL DOCS_PATH MISMATCH: expected >= ${minDocs} docs on /documents, got ${count}!`)
    return false
  }
  return true
}

async function recoverServer(onCrashCmd, { forceRestart = false, minDocs = 0 } = {}) {
  if (!forceRestart) {
    const res = await fetchJson('/ready')
    if (res.ok && res.data?.ready) {
      return await verifyDocsCount(minDocs)
    }
    console.warn(`[bench] Server health check not ready:`, res.data)
  }

  if (onCrashCmd) {
    console.log(`[bench] Executing --on-crash-cmd recovery hook: ${onCrashCmd}`)
    try {
      execSync(onCrashCmd, { stdio: 'inherit' })
    } catch (err) {
      console.error(`[bench] Recovery command exited with error:`, err.message)
    }
  } else if (forceRestart) {
    return false
  }

  for (let attempt = 1; attempt <= READY_MAX_POLLS; attempt++) {
    await sleep(READY_POLL_MS)
    const res = await fetchJson('/ready')
    if (res.ok && res.data?.ready) {
      const docsOk = await verifyDocsCount(minDocs)
      if (!docsOk) return false
      console.log(`[bench] Server recovered and ready (attempt ${attempt}/${READY_MAX_POLLS}).`)
      return true
    }
    console.log(`[bench] Waiting for /ready (attempt ${attempt}/${READY_MAX_POLLS})...`)
  }
  return false
}

const TRANSPORT_OR_DEAD_ERR_RE = /ECONNREFUSED|ECONNRESET|fetch failed|Incomplete stream|Stream read error|socket hang up|returned 503|Loading model|connection dropped mid-stream|bad allocation/i

function isCompletedForResume(row, retryErrors = false) {
  if (!row || !row.id) return false
  // Guard against silently truncated/aborted empty streams (0 answer, 0 steps, 0 errors)
  if ((!row.answer || row.answer.trim() === '') && (!row.step_count || row.step_count === 0) && (!row.errors || row.errors.length === 0)) {
    return false
  }
  if (Array.isArray(row.errors) && row.errors.length > 0) {
    if (retryErrors) return false
    // Under plain --resume, always retry dead-server/transport errors, but preserve genuine model failures (e.g. exceed_context_size_error)
    if (row.errors.some(e => TRANSPORT_OR_DEAD_ERR_RE.test(String(e)))) return false
  }
  return true
}

function writeDedupedJsonl(resultsPath, resultsById) {
  const lines = [...resultsById.values()].map(r => JSON.stringify(r)).join('\n')
  fs.writeFileSync(resultsPath, lines ? lines + '\n' : '', 'utf-8')
}

async function runSingleQuestion(q, qid) {
  const promptText = q.prompt || q.question || ''
  const tierVal = q.tier ?? 1
  const splitVal = q.split || 'dev'
  const t0 = performance.now()

  let res
  try {
    res = await fetch(`${API_URL}/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        messages: [{ role: 'user', content: promptText, parts: [{ type: 'text', text: promptText }] }]
      })
    })
  } catch (e) {
    return {
      id: qid,
      tier: tierVal,
      split: splitVal,
      answer: '',
      reasoning: '',
      tool_calls: [],
      step_count: 0,
      errors: [e.message],
      latency_ms: Math.round(performance.now() - t0),
      timestamp: new Date().toISOString()
    }
  }

  if (!res.ok) {
    const errText = await res.text()
    return {
      id: qid,
      tier: tierVal,
      split: splitVal,
      answer: '',
      reasoning: '',
      tool_calls: [],
      step_count: 0,
      errors: [`HTTP ${res.status}: ${errText}`],
      latency_ms: Math.round(performance.now() - t0),
      timestamp: new Date().toISOString()
    }
  }

  let rawStream = ''
  const errors = []
  try {
    for await (const chunk of res.body) {
      rawStream += Buffer.from(chunk).toString('utf-8')
    }
  } catch (e) {
    console.error(`[bench] Stream read error for ${qid}:`, e.message)
    errors.push(`Stream read error: ${e.message}`)
  }

  const latencyMs = Math.round(performance.now() - t0)
  let answerText = ''
  let reasoningText = ''
  const toolCalls = []
  const toolCallsById = new Map()
  let startSteps = 0
  let gotFinishMessage = false

  for (const line of rawStream.split('\n')) {
    const m = line.match(/^([0-9a-z]):(.*)$/)
    if (!m) continue
    const prefix = m[1]
    let val
    try { val = JSON.parse(m[2]) } catch { val = m[2] }

    if (prefix === '0') {
      answerText += (typeof val === 'string' ? val : JSON.stringify(val))
    } else if (prefix === 'g') {
      reasoningText += (typeof val === 'string' ? val : JSON.stringify(val))
    } else if (prefix === '3') {
      errors.push(typeof val === 'string' ? val : JSON.stringify(val))
    } else if (prefix === 'f') {
      startSteps++
    } else if (prefix === 'd') {
      gotFinishMessage = true
    } else if (prefix === '9') {
      const items = Array.isArray(val) ? val : (val?.tool_calls && Array.isArray(val.tool_calls) ? val.tool_calls : [val])
      for (const tc of items) {
        if (!tc || typeof tc !== 'object') continue
        const name = tc.toolName || tc.name || tc.function?.name || 'unknown'
        const rawArgs = tc.args ?? tc.arguments ?? tc.function?.arguments ?? ''
        const args = typeof rawArgs === 'string' ? rawArgs : JSON.stringify(rawArgs)
        const entry = { name, args, result_len: 0, truncated: false }
        toolCalls.push(entry)
        if (tc.toolCallId || tc.id) {
          toolCallsById.set(tc.toolCallId || tc.id, entry)
        }
      }
    } else if (prefix === 'a') {
      if (val && typeof val === 'object') {
        const resPayload = val.result !== undefined ? val.result : val
        const resStr = typeof resPayload === 'string' ? resPayload : JSON.stringify(resPayload)
        const len = resStr.length
        const isTrunc = Boolean(
          val.truncated ||
          val.result?.truncated ||
          resStr.toLowerCase().includes('[truncated') ||
          len > 15000
        )
        const targetTc = (val.toolCallId && toolCallsById.get(val.toolCallId)) || toolCalls[toolCalls.length - 1]
        if (targetTc) {
          targetTc.result_len = len
          targetTc.truncated = isTrunc
        }
      }
    }
  }

  if (!gotFinishMessage && answerText.trim() === '' && errors.length === 0) {
    errors.push('Incomplete stream: empty response without finish_message')
  }

  const stepCount = toolCalls.length > 0 ? Math.max(startSteps, toolCalls.length) : startSteps

  return {
    id: qid,
    tier: tierVal,
    split: splitVal,
    answer: answerText.trim(),
    reasoning: reasoningText.trim(),
    tool_calls: toolCalls,
    step_count: stepCount,
    errors,
    latency_ms: latencyMs,
    timestamp: new Date().toISOString()
  }
}

async function main() {
  const opts = parseArgs()
  if (!opts.questions || !opts.out) {
    console.error('Usage: node scripts/bench/run-e2e-bench.mjs --questions <file> --out <dir> [--build-embeddings] [--resume] [--retry-errors] [--on-crash-cmd <cmd>]')
    process.exit(1)
  }

  const questionsPath = path.resolve(opts.questions)
  const outDir = path.resolve(opts.out)
  fs.mkdirSync(outDir, { recursive: true })

  let embeddingMetrics = { build_duration_s: 0, block_count: 0, error: null }

  if (opts.buildEmbeddings) {
    console.log('[bench] Triggering embedding build via POST /embeddings/build...')
    const tEmbed0 = performance.now()
    const buildRes = await fetchJson('/embeddings/build', { method: 'POST' })
    if (!buildRes.ok) {
      console.warn(`[bench] WARNING: POST /embeddings/build returned status ${buildRes.status}:`, buildRes.data)
    }

    while (true) {
      const st = await fetchJson('/embeddings/status')
      const statusData = st.data
      if (statusData?.status === 'fresh') {
        const dur = (performance.now() - tEmbed0) / 1000
        embeddingMetrics = {
          build_duration_s: +dur.toFixed(2),
          block_count: statusData.blockCount || statusData.count || 0,
          error: null
        }
        console.log(`[bench] Embeddings built successfully in ${dur.toFixed(1)}s (${embeddingMetrics.block_count} blocks).`)
        break
      }
      if (statusData?.status === 'error') {
        const dur = (performance.now() - tEmbed0) / 1000
        embeddingMetrics = {
          build_duration_s: +dur.toFixed(2),
          block_count: 0,
          error: statusData.error || 'Unknown embedding error'
        }
        console.error(`[bench] Embeddings build failed:`, statusData.error)
        break
      }
      await sleep(500)
    }
  }

  // Load questions
  const rawContent = fs.readFileSync(questionsPath, 'utf-8')
  const parsed = JSON.parse(rawContent)
  const questions = Array.isArray(parsed)
    ? parsed
    : (Array.isArray(parsed.questions) ? parsed.questions : rawContent.split('\n').filter(l => l.trim()).map(l => JSON.parse(l)))

  const resultsPath = path.join(outDir, 'results.jsonl')
  const resultsById = new Map()
  const completedIds = new Set()

  if (opts.resume && fs.existsSync(resultsPath)) {
    const lines = fs.readFileSync(resultsPath, 'utf-8').split('\n')
    for (const l of lines) {
      if (!l.trim()) continue
      try {
        const obj = JSON.parse(l)
        // Dedupe by id keeping the last row
        if (obj.id) resultsById.set(obj.id, obj)
      } catch {}
    }
    for (const [id, row] of resultsById.entries()) {
      if (isCompletedForResume(row, opts.retryErrors)) {
        completedIds.add(id)
      }
    }
    // Rewrite clean deduplicated checkpoint before continuing
    writeDedupedJsonl(resultsPath, resultsById)
    console.log(`[bench] Resumed: ${completedIds.size}/${resultsById.size} cleanly completed questions (retrying ${resultsById.size - completedIds.size} errored/incomplete rows).`)
  } else if (fs.existsSync(resultsPath)) {
    // Fresh run without --resume: start clean file so stale rows don't mix
    fs.writeFileSync(resultsPath, '', 'utf-8')
  }

  let consecutiveCrashErrors = 0
  let abortedOnCrash = false

  for (const q of questions) {
    const qid = q.id || q.question_id || `q_${Math.random().toString(36).slice(2, 8)}`
    if (completedIds.has(qid)) {
      console.log(`[bench] Skipping completed question ${qid}`)
      continue
    }

    // Pre-question /ready & /documents check
    const healthy = await recoverServer(opts.onCrashCmd, { forceRestart: false, minDocs: opts.minDocs })
    if (!healthy) {
      console.error(`[bench] CRITICAL: Server /ready or /documents check failed and recovery did not succeed. Aborting fail-fast.`)
      abortedOnCrash = true
      break
    }

    console.log(`[bench] Running question ${qid} (tier ${q.tier ?? 1}, split ${q.split || 'dev'})...`)
    let record = await runSingleQuestion(q, qid)

    const hitCrash = record.errors.some(isCrashError)
    const hitLoading503 = record.errors.length > 0 && record.errors.every(isLoadingModelError)
    const hitAlreadyDead = record.errors.length > 0 && record.errors.every(isAlreadyDeadConnError)

    if (hitCrash) {
      consecutiveCrashErrors++
      console.warn(`[bench] Crash/connection error detected on ${qid} (consecutive=${consecutiveCrashErrors}):`, record.errors.join(' | '))

      if (hitLoading503) {
        // Wait for /ready first without killing an already-loading server; only invoke onCrashCmd if it stays unready
        let recovered = await recoverServer(null, { forceRestart: false, minDocs: opts.minDocs })
        if (!recovered && opts.onCrashCmd) {
          recovered = await recoverServer(opts.onCrashCmd, { forceRestart: true, minDocs: opts.minDocs })
        }
        if (recovered) {
          consecutiveCrashErrors = 0
          console.log(`[bench] Retrying ${qid} once after /ready restored from 503 Loading model...`)
          record = await runSingleQuestion(q, qid)
          if (record.errors.some(isCrashError)) {
            consecutiveCrashErrors++
          }
        } else {
          resultsById.set(qid, record)
          fs.appendFileSync(resultsPath, JSON.stringify(record) + '\n')
          console.error(`[bench] CRITICAL: Server did not become ready after 503 Loading model. Aborting fail-fast.`)
          abortedOnCrash = true
          break
        }
      } else if (opts.onCrashCmd) {
        const recovered = await recoverServer(opts.onCrashCmd, { forceRestart: true, minDocs: opts.minDocs })
        if (recovered) {
          consecutiveCrashErrors = 0
          // Retry once on recovered server if the request never reached a ready model (ECONNREFUSED/fetch failed)
          if (hitAlreadyDead) {
            console.log(`[bench] Retrying ${qid} once after server recovery...`)
            record = await runSingleQuestion(q, qid)
            if (record.errors.some(isCrashError)) {
              consecutiveCrashErrors++
            }
          }
        } else {
          console.error(`[bench] CRITICAL: --on-crash-cmd failed to restore /ready. Aborting fail-fast.`)
          resultsById.set(qid, record)
          fs.appendFileSync(resultsPath, JSON.stringify(record) + '\n')
          abortedOnCrash = true
          break
        }
      } else if (consecutiveCrashErrors >= 2) {
        resultsById.set(qid, record)
        fs.appendFileSync(resultsPath, JSON.stringify(record) + '\n')
        console.error(`[bench] CRITICAL: Aborting fail-fast after ${consecutiveCrashErrors} consecutive crash/ECONNREFUSED errors (no --on-crash-cmd provided).`)
        abortedOnCrash = true
        break
      }
    } else {
      consecutiveCrashErrors = 0
    }

    resultsById.set(qid, record)
    fs.appendFileSync(resultsPath, JSON.stringify(record) + '\n')
  }

  // Final deduplication pass keeping last row per id
  writeDedupedJsonl(resultsPath, resultsById)
  const finalRecords = [...resultsById.values()]

  const validLatencies = finalRecords
    .map(r => r.latency_ms)
    .filter(l => typeof l === 'number' && l > 0)
    .sort((a, b) => a - b)
  const p50 = validLatencies.length > 0 ? validLatencies[Math.floor(validLatencies.length * 0.5)] : 0
  const p95 = validLatencies.length > 0 ? validLatencies[Math.min(validLatencies.length - 1, Math.floor(validLatencies.length * 0.95))] : 0
  const meanLat = validLatencies.length > 0 ? Math.round(validLatencies.reduce((a, b) => a + b, 0) / validLatencies.length) : 0
  const avgSteps = finalRecords.length > 0
    ? +(finalRecords.reduce((a, r) => a + (r.step_count || 0), 0) / finalRecords.length).toFixed(2)
    : 0
  const errorCount = finalRecords.filter(r => r.errors && r.errors.length > 0).length
  const truncationCount = finalRecords.reduce(
    (a, r) => a + (r.tool_calls || []).filter(tc => tc.truncated).length,
    0
  )

  const runMeta = {
    timestamp: new Date().toISOString(),
    question_count: finalRecords.length,
    aborted_on_crash: abortedOnCrash,
    embedding_metrics: embeddingMetrics,
    latency: {
      p50,
      p95,
      mean: meanLat,
      min: validLatencies[0] || 0,
      max: validLatencies[validLatencies.length - 1] || 0
    },
    avg_steps: avgSteps,
    error_count: errorCount,
    truncation_count: truncationCount
  }

  fs.writeFileSync(path.join(outDir, 'run_meta.json'), JSON.stringify(runMeta, null, 2), 'utf-8')
  console.log(`[bench] Benchmark run completed. Results saved to ${outDir}.`)
  console.log(`[bench] Run Meta:`, JSON.stringify(runMeta, null, 2))
  if (abortedOnCrash) process.exit(2)
}

main().catch((e) => {
  console.error('[bench] Fatal error:', e)
  process.exit(1)
})
