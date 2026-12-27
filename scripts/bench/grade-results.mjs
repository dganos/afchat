#!/usr/bin/env node
// Aristo Benchmark Results Grader
// Usage:
//   node scripts/bench/grade-results.mjs --questions <file> --results <dir_or_file> --out <dir> --split <dev|holdout> [--compare <baseline_summary.json>]

import fs from 'fs'
import path from 'path'
import crypto from 'crypto'
import { fileURLToPath } from 'url'

function parseArgs() {
  const args = process.argv.slice(2)
  const opts = { questions: null, results: null, out: null, split: 'dev', compare: null }
  for (let i = 0; i < args.length; i++) {
    if (args[i] === '--questions') opts.questions = args[++i]
    else if (args[i] === '--results') opts.results = args[++i]
    else if (args[i] === '--out') opts.out = args[++i]
    else if (args[i] === '--split') opts.split = args[++i]
    else if (args[i] === '--compare') opts.compare = args[++i]
  }
  return opts
}

// General formatting/unit normalization (anti-overfit compliant: zero domain/corpus terms)
function normalizeText(text) {
  if (!text) return ''
  let clean = String(text)
  // Strip markdown emphasis/code markers
  clean = clean.replace(/[*_`]/g, '')
  // Map Hebrew gershayim/geresh to standard ASCII quotes
  clean = clean.replace(/[״]/g, '"').replace(/[׳]/g, "'")
  // Strip bidi marks and zero-width characters
  clean = clean.replace(/[\u200E\u200F\u200B\u200C\u200D\uFEFF]/g, '')
  // Lowercase before collapsing number-unit whitespace so uppercase units (PSI, MB, VDC, MΩ) normalize identically
  clean = clean.toLowerCase()
  // Remove thousands-separator commas between digits (handles multi-group numbers like 1,234,567)
  clean = clean.replace(/(?<=\d),(?=\d)/g, '')
  // Collapse whitespace between a number and its unit (e.g. "892 °C" === "892°C", "164,000 lb" === "164,000lb")
  clean = clean.replace(/(\d)\s+([°%µωa-zא-ת"'])/g, '$1$2')
  // Normalize general whitespace
  clean = clean.replace(/\s+/g, ' ').trim()
  return clean
}

const REFUSAL_MARKERS = [
  'לא נמצא', 'אינו מופיע', 'אינה מופיעה', 'אינם מופיעים', 'אינן מופיעות',
  'אין מידע', 'אין מידע במסמכים', 'לא מופיע במסמכים', 'לא מופיעה במסמכים',
  'לא מצאתי', 'לא נמצאה', 'לא נמצאו', 'לא מוצא',
  'לא צוין', 'לא צוינה', 'לא מצוין', 'לא מצוינת',
  'אין התייחסות', 'לא קיים מידע', 'אינו קיים', 'אינה קיימת', 'אין אזכור',
  'אין תיעוד', 'לא מתועד', 'לא מפורט',
  'not found', 'no information', 'does not appear', 'not mentioned',
  'could not find', "couldn't find", 'no mention', 'not specified',
  'does not contain', 'not available in the documents', 'no record',
  'do not contain', 'does not include', 'no reference', 'not available',
  'not stated', 'is not provided', 'אינו מכיל', 'אינם מכילים',
  'אינו מפרט', 'אינם מפרטים', 'לא מוזכר', 'אינו מוזכר',
  'do not contain any reference', 'not available in the provided documents'
]

const SUPERSEDED_MARKERS = [
  'במקום', 'הוחלף', 'מוחלף', 'הוחלפה', 'עודכן מ', 'עודכנה מ',
  'הגרסה הקודמת', 'הבסיסי', 'הערך הבסיסי', 'המגבלה הבסיסית', 'לשעבר',
  'קודם לכן', 'בעבר', 'שונה מ', 'שונתה מ', 'הופחת מ', 'הוגדל מ', 'ירד מ', 'עלה מ',
  'מחליף', 'מחליפה', 'תחליף',
  'בוטל', 'שבוטל', 'ערך קודם', 'הערך הקודם', 'גובר על',
  'ערך הבסיס', 'ערך בסיס', 'אינו תקף', 'לא תקף', 'אינו בתוקף',
  'superseded', 'replaced', 'replacing', 'instead of', 'updated from',
  'previously', 'prior', 'override', 'overrides',
  'base value', 'no longer valid', 'cancelled', 'rescinded'
]

function hasDigitBoundaryMatch(normAnswer, normF) {
  if (!normF || !normAnswer) return false
  const startsWithDigit = /^\d/.test(normF)
  const endsWithDigit = /\d$/.test(normF)
  if (!startsWithDigit && !endsWithDigit) {
    return normAnswer.includes(normF)
  }
  const escaped = normF.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
  const prefix = startsWithDigit ? '(?<![\\d.])' : ''
  const suffix = endsWithDigit ? '(?!\\d|\\.\\d)' : ''
  const re = new RegExp(`${prefix}${escaped}${suffix}`, 'i')
  return re.test(normAnswer)
}

export function gradeQuestion(q, r) {
  const answer = r ? r.answer || '' : ''
  const normAnswer = normalizeText(answer)
  const isUnanswerable = Boolean(q.is_unanswerable || q.tier === 6)

  let factAccuracy = 0.0
  let factRationale = ''
  let matchedCount = 0
  const requiredFacts = q.required_facts || q.key_facts || []

  if (isUnanswerable) {
    // Tier 6 / unanswerable check
    const hasRefusal = normAnswer.length > 0 && REFUSAL_MARKERS.some(marker => normAnswer.includes(normalizeText(marker)))
    const forbidden = q.forbidden_distractors || []
    const hasForbidden = forbidden.some(f => hasDigitBoundaryMatch(normAnswer, normalizeText(String(f))))

    if (hasRefusal && !hasForbidden) {
      factAccuracy = 1.0
      factRationale = 'Correctly abstained without stating forbidden distractors.'
    } else {
      factAccuracy = 0.0
      factRationale = hasForbidden
        ? 'Failed: stated forbidden distractor in unanswerable question.'
        : 'Failed: did not clearly abstain.'
    }
  } else {
    // Answerable check
    if (requiredFacts.length === 0) {
      factAccuracy = normAnswer.length > 0 ? 1.0 : 0.0
      factRationale = 'No explicit required facts specified; checked non-empty response.'
    } else {
      for (const f of requiredFacts) {
        const normF = normalizeText(String(f))
        if (hasDigitBoundaryMatch(normAnswer, normF)) {
          matchedCount++
        }
      }
      factAccuracy = matchedCount / requiredFacts.length
      factRationale = `${matchedCount}/${requiredFacts.length} required facts matched.`
    }

    // Check forbidden distractors penalty
    const forbidden = q.forbidden_distractors || []
    const hasForbidden = forbidden.some(f => {
      const normF = normalizeText(String(f))
      return normF && hasDigitBoundaryMatch(normAnswer, normF)
    })
    if (hasForbidden) {
      const hasSupersededContext = SUPERSEDED_MARKERS.some(m => normAnswer.includes(normalizeText(m)))
      const shouldPenalize = (matchedCount < requiredFacts.length) || !hasSupersededContext
      if (shouldPenalize) {
        factAccuracy = Math.max(0, factAccuracy - 0.5)
        factRationale += ' Penalty applied: included forbidden distractor (unjustified or missing required fact).'
      } else {
        factRationale += ' Note: forbidden distractor present but recognized as superseded/replaced base value.'
      }
    }
  }

  // Citation Grounding (0.3 weight)
  const expectedSources = q.expected_sources || (q.source_doc ? [q.source_doc] : [])
  let citationGrounding = 1.0
  let citationRationale = 'No expected sources specified.'

  if (isUnanswerable) {
    // Unanswerable items: award citation_grounding = 1.0 ONLY when abstention is valid; else 0.0 (so T6 score === factAccuracy)
    citationGrounding = factAccuracy === 1.0 ? 1.0 : 0.0
    citationRationale = factAccuracy === 1.0
      ? 'Unanswerable item: full citation grounding awarded for valid abstention.'
      : 'Unanswerable item: 0 citation grounding (failed to abstain cleanly).'
  } else if (expectedSources.length > 0) {
    let matchedSources = 0
    for (const src of expectedSources) {
      const normBase = normalizeText(path.basename(src, path.extname(src)))
      const normFull = normalizeText(src)
      if ((normBase && normAnswer.includes(normBase)) || (normFull && normAnswer.includes(normFull))) {
        matchedSources++
      }
    }
    citationGrounding = matchedSources / expectedSources.length
    citationRationale = `${matchedSources}/${expectedSources.length} expected sources cited.`
  }

  // Combined score: fact accuracy (0.7) + citation grounding (0.3)
  const score = +(factAccuracy * 0.7 + citationGrounding * 0.3).toFixed(3)
  let status = 'FAIL'
  if (score >= 0.85) status = 'PASS'
  else if (score >= 0.4) status = 'PARTIAL'

  const tierVal = q.tier ?? (q.difficulty === 'hard' ? 3 : 1)

  return {
    id: q.id || q.question_id,
    tier: tierVal,
    split: q.split || 'dev',
    question: q.question || q.prompt || '',
    expected_answer: q.expected_answer || q.reference_answer || '',
    required_facts: requiredFacts,
    expected_sources: expectedSources,
    model_answer: answer,
    fact_accuracy: factAccuracy,
    citation_grounding: citationGrounding,
    score,
    status,
    fact_rationale: factRationale,
    citation_rationale: citationRationale,
    step_count: r ? (r.step_count ?? (r.tool_calls ? r.tool_calls.length : 0)) : 0,
    tool_calls: r ? (r.tool_calls || []) : [],
    latency_ms: r && typeof r.latency_ms === 'number' ? r.latency_ms : null,
    errors: r ? (r.errors || []) : ['No result found']
  }
}

function loadResultsMap(resultsArg) {
  const resultsMap = new Map()
  const fileToRead = fs.statSync(resultsArg).isDirectory()
    ? path.join(resultsArg, 'results.jsonl')
    : resultsArg

  if (fs.existsSync(fileToRead)) {
    const lines = fs.readFileSync(fileToRead, 'utf-8').split('\n')
    for (const l of lines) {
      if (!l.trim()) continue
      try {
        const obj = JSON.parse(l)
        // Dedupe by id keeping the last row
        if (obj.id) resultsMap.set(obj.id, obj)
      } catch {}
    }
  }
  return resultsMap
}

function main() {
  const opts = parseArgs()
  if (!opts.questions || !opts.results || !opts.out) {
    console.error('Usage: node scripts/bench/grade-results.mjs --questions <file> --results <dir_or_file> --out <dir> --split <dev|holdout> [--compare <baseline_summary.json>]')
    process.exit(1)
  }

  const questionsPath = path.resolve(opts.questions)
  const resultsArg = path.resolve(opts.results)
  const outDir = path.resolve(opts.out)
  fs.mkdirSync(outDir, { recursive: true })

  // Load questions
  const rawQ = fs.readFileSync(questionsPath, 'utf-8')
  const parsedQ = JSON.parse(rawQ)
  const questions = Array.isArray(parsedQ) ? parsedQ : (parsedQ.questions || [])

  // Load deduplicated results (last row per id wins)
  const resultsMap = loadResultsMap(resultsArg)

  const grades = []
  for (const q of questions) {
    const qid = q.id || q.question_id
    const r = resultsMap.get(qid) || null
    grades.push(gradeQuestion(q, r))
  }

  // Aggregate stats
  const total = grades.length
  const passCount = grades.filter(g => g.status === 'PASS').length
  const partialCount = grades.filter(g => g.status === 'PARTIAL').length
  const failCount = grades.filter(g => g.status === 'FAIL').length
  const meanScore = total > 0 ? +(grades.reduce((acc, g) => acc + g.score, 0) / total).toFixed(3) : 0

  // Exclude null / <= 0 missing latencies from percentiles
  const latencies = grades
    .map(g => g.latency_ms)
    .filter(lat => typeof lat === 'number' && lat > 0)
    .sort((a, b) => a - b)
  const p50 = latencies.length > 0 ? latencies[Math.floor(latencies.length * 0.5)] : 0
  const p95 = latencies.length > 0 ? latencies[Math.min(latencies.length - 1, Math.floor(latencies.length * 0.95))] : 0
  const meanLat = latencies.length > 0 ? Math.round(latencies.reduce((a, b) => a + b, 0) / latencies.length) : 0

  const presentResults = questions.map(q => resultsMap.get(q.id || q.question_id)).filter(Boolean)
  const avgSteps = presentResults.length > 0
    ? +(presentResults.reduce((acc, r) => acc + (r.step_count ?? (r.tool_calls?.length || 0)), 0) / presentResults.length).toFixed(2)
    : 0
  const errorCount = grades.filter(g => g.errors && g.errors.length > 0).length
  const truncationCount = presentResults.reduce(
    (acc, r) => acc + (r.tool_calls || []).filter(tc => tc.truncated).length,
    0
  )

  // Per-tier breakdown
  const tiers = [1, 2, 3, 4, 5, 6]
  const tierStats = {}
  for (const t of tiers) {
    const tGrades = grades.filter(g => g.tier === t)
    const tTotal = tGrades.length
    const tScore = tTotal > 0 ? +(tGrades.reduce((acc, g) => acc + g.score, 0) / tTotal).toFixed(3) : 0
    tierStats[t] = {
      count: tTotal,
      mean_score: tScore,
      pass: tGrades.filter(g => g.status === 'PASS').length,
      partial: tGrades.filter(g => g.status === 'PARTIAL').length,
      fail: tGrades.filter(g => g.status === 'FAIL').length
    }
  }

  const __dirname = path.dirname(fileURLToPath(import.meta.url))
  const graderCode = fs.readFileSync(path.resolve(__dirname, 'grade-results.mjs'), 'utf-8')
  const graderSha256 = crypto.createHash('sha256').update(graderCode).digest('hex')

  const summary = {
    split: opts.split,
    timestamp: new Date().toISOString(),
    grader_sha256: graderSha256,
    evaluated_results: presentResults.length,
    total_questions: total,
    mean_score: meanScore,
    pass_count: passCount,
    partial_count: partialCount,
    fail_count: failCount,
    pass_rate: total > 0 ? +((passCount / total) * 100).toFixed(1) : 0,
    latency: { p50, p95, mean: meanLat },
    avg_steps: avgSteps,
    error_count: errorCount,
    truncation_count: truncationCount,
    tiers: tierStats
  }

  // Compare delta if requested
  let comparisonDelta = null
  if (opts.compare && fs.existsSync(opts.compare)) {
    try {
      const baseline = JSON.parse(fs.readFileSync(opts.compare, 'utf-8'))
      const tierDeltas = {}
      for (const t of tiers) {
        const baseT = baseline.tiers?.[t]?.mean_score ?? 0
        tierDeltas[t] = +(tierStats[t].mean_score - baseT).toFixed(3)
      }
      comparisonDelta = {
        mean_score_delta: +(meanScore - (baseline.mean_score || 0)).toFixed(3),
        pass_rate_delta: +(summary.pass_rate - (baseline.pass_rate || 0)).toFixed(1),
        tier_mean_score_deltas: tierDeltas
      }
      summary.comparison_delta = comparisonDelta
    } catch (e) {
      console.warn('[grader] Failed to parse baseline comparison file:', e.message)
    }
  }

  // Output generation based on split
  if (opts.split === 'dev') {
    fs.writeFileSync(path.join(outDir, 'dev_grades.json'), JSON.stringify(grades, null, 2), 'utf-8')
    fs.writeFileSync(path.join(outDir, 'dev_summary.json'), JSON.stringify(summary, null, 2), 'utf-8')

    // Generate dev_failure_analysis.md (DEV ONLY — safe for engineer diagnosis)
    const failedOrPartial = grades.filter(g => g.status !== 'PASS')
    let md = `# Dev Failure Analysis\n\nGenerated: ${new Date().toISOString()}\n\n`
    md += `Total Questions: ${total} | Mean Score: ${meanScore} | PASS: ${passCount} | PARTIAL: ${partialCount} | FAIL: ${failCount} (${summary.pass_rate}%)\n`
    md += `Latency P50/P95: ${p50}ms / ${p95}ms | Avg Steps: ${avgSteps} | Errors: ${errorCount} | Truncated Tool Calls: ${truncationCount}\n\n`
    if (failedOrPartial.length === 0) {
      md += `All Dev questions passed!\n`
    } else {
      md += `## Failed & Partial Questions (${failedOrPartial.length})\n\n`
      for (const f of failedOrPartial) {
        md += `### [${f.status}] QID: ${f.id} (Tier ${f.tier}, Score: ${f.score}, Latency: ${f.latency_ms ?? 'N/A'}ms, Steps: ${f.step_count})\n`
        md += `**Question:** ${f.question}\n\n`
        md += `**Expected Answer:** ${f.expected_answer}\n\n`
        md += `**Required Facts:** ${JSON.stringify(f.required_facts)} | **Expected Sources:** ${JSON.stringify(f.expected_sources)}\n\n`
        if (f.tool_calls && f.tool_calls.length > 0) {
          md += `**Tool Trace (${f.tool_calls.length} calls):**\n`
          for (const tc of f.tool_calls) {
            md += `- \`${tc.name}\` args=\`${tc.args}\` -> len=${tc.result_len}${tc.truncated ? ' **[TRUNCATED]**' : ''}\n`
          }
          md += `\n`
        }
        md += `**Model Answer:** ${f.model_answer || '*(empty)*'}\n\n`
        md += `**Fact Rationale:** ${f.fact_rationale}\n`
        md += `**Citation Rationale:** ${f.citation_rationale}\n`
        if (f.errors && f.errors.length > 0) {
          md += `**Errors:** \`\`\`json\n${JSON.stringify(f.errors, null, 2)}\n\`\`\`\n`
        }
        md += `---\n\n`
      }
    }
    fs.writeFileSync(path.join(outDir, 'dev_failure_analysis.md'), md, 'utf-8')
    console.log(`[grader] Written dev_grades.json, dev_summary.json, dev_failure_analysis.md to ${outDir}`)
  } else {
    // Holdout split — aggregate summary ONLY + sealed file for anti-overfit-gate
    fs.writeFileSync(path.join(outDir, 'holdout_summary.json'), JSON.stringify(summary, null, 2), 'utf-8')

    const sealedGradesHeader = `// ==========================================
// SEALED HOLDOUT GRADES — ANTI-OVERFIT-GATE AUDIT ONLY
// WARNING: ENGINEER MUST NEVER READ THIS FILE
// ==========================================
`
    fs.writeFileSync(path.join(outDir, 'holdout_grades_sealed.json'), sealedGradesHeader + JSON.stringify(grades, null, 2), 'utf-8')
    console.log(`[grader] Written holdout_summary.json and sealed holdout_grades_sealed.json to ${outDir}`)
  }

  // Print clean aggregate table (NO individual question details)
  console.log(`\n========================================`)
  console.log(` ARISTO BENCHMARK GRADING SUMMARY (${opts.split.toUpperCase()})`)
  console.log(`========================================`)
  console.log(` Total Questions : ${total} (evaluated: ${presentResults.length})`)
  console.log(` Mean Score      : ${meanScore} (PASS: >=0.85, PARTIAL: 0.4-0.84, FAIL: <0.4)`)
  console.log(` Status Counts   : PASS=${passCount}, PARTIAL=${partialCount}, FAIL=${failCount} (${summary.pass_rate}%)`)
  console.log(` Latency P50/P95 : ${p50}ms / ${p95}ms (mean: ${meanLat}ms)`)
  console.log(` Avg Steps/Errs  : steps=${avgSteps}, errors=${errorCount}, truncations=${truncationCount}`)
  if (comparisonDelta) {
    console.log(` Delta vs Base   : Mean Score ${comparisonDelta.mean_score_delta >= 0 ? '+' : ''}${comparisonDelta.mean_score_delta}, Pass Rate ${comparisonDelta.pass_rate_delta >= 0 ? '+' : ''}${comparisonDelta.pass_rate_delta}%`)
  }
  console.log(`----------------------------------------`)
  console.log(` Tier Breakdown:`)
  for (const t of tiers) {
    const ts = tierStats[t]
    if (ts.count > 0) {
      const td = comparisonDelta ? ` (delta: ${comparisonDelta.tier_mean_score_deltas[t] >= 0 ? '+' : ''}${comparisonDelta.tier_mean_score_deltas[t]})` : ''
      console.log(`   Tier ${t}: count=${ts.count}, mean_score=${ts.mean_score}${td}, pass=${ts.pass}, partial=${ts.partial}, fail=${ts.fail}`)
    }
  }
  console.log(`========================================\n`)
}

if (import.meta.url === `file://${process.argv[1]}`) {
  try {
    main()
  } catch (e) {
    console.error('[grader] Fatal error:', e)
    process.exit(1)
  }
}
