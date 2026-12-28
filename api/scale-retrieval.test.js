// Synthetic scale & retrieval tests (no bench-data reads, no real llama-server).
// Covers: docCache invalidation, 100+ doc compact/filtered list_directory catalog,
// read_text_file start_line/end_line ranges, quote-stripped & BM25-ranked search,
// atomic Float32Array binary embedding cache at 75K-vector scale,
// ARISTO_DISABLE_EMBEDDINGS toggle, and pre-flight context-window pruning.
//
// Run: node --test api/scale-retrieval.test.js

const test = require('node:test')
const assert = require('node:assert')
const fs = require('fs')
const os = require('os')
const path = require('path')
const { spawn } = require('child_process')
const { createFakeLlama } = require('./test-support/fake-llama')

const {
  createDocCache,
  corpusCatalog,
  readTextRange,
  grepCorpus,
  isEmbeddingsDisabled,
  normalizeIntoFloat32,
  normalizeVector,
  writeBinaryVecCacheAtomic,
  readBinaryVecCache,
  dotTopK,
} = require('./retrieval')

function makeTmpDir(prefix) {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix))
}

test('docCache caches parsed docs and invalidates on file change', async () => {
  const dir = makeTmpDir('aristo-cache-')
  try {
    const file = path.join(dir, 'sample.md')
    fs.writeFileSync(file, '# Title One\n\n## Alpha\nValue 10\n', 'utf-8')
    const cache = createDocCache()
    const d1 = await cache.getDoc(file)
    const d2 = await cache.getDoc(file)
    assert.strictEqual(d1, d2, 'second read with unchanged size/mtime should hit cache')
    assert.strictEqual(d1.title, 'Title One')
    assert.deepStrictEqual(d1.headings, ['Alpha'])

    fs.writeFileSync(file, '# Title Two\n\n## Beta\nValue 2000\n', 'utf-8')
    const d3 = await cache.getDoc(file)
    assert.notStrictEqual(d3, d1, 'modified file must invalidate cache')
    assert.strictEqual(d3.title, 'Title Two')
    assert.deepStrictEqual(d3.headings, ['Beta'])
  } finally {
    fs.rmSync(dir, { recursive: true, force: true })
  }
})

test('corpusCatalog fits 105 docs cleanly inside 8000 chars and supports filter/pagination', async () => {
  const dir = makeTmpDir('aristo-cat-')
  try {
    for (let i = 1; i <= 105; i++) {
      const id = String(i).padStart(3, '0')
      const headings = Array.from({ length: 8 }, (_, h) => `## Section ${h + 1} Topic ${id}`).join('\nBody line.\n')
      fs.writeFileSync(
        path.join(dir, `doc-${id}-synthetic.md`),
        `# Synthetic Manual ${id}\n\n${headings}\n`,
        'utf-8'
      )
    }

    const full = await corpusCatalog(dir, { maxChars: 7500 })
    assert.ok(full.length <= 7500, `expected catalog <= 7500 chars, got ${full.length}`)
    assert.ok(full.includes('doc-001-synthetic.md'))
    assert.ok(full.includes('doc-105-synthetic.md'), 'last doc must remain visible in compact catalog')
    assert.ok(full.includes('Compact catalog'), 'must announce compact mode')

    const filtered = await corpusCatalog(dir, { filter: 'Manual 099', maxChars: 7500 })
    assert.ok(filtered.includes('doc-099-synthetic.md'))
    assert.ok(filtered.includes('Section 1 Topic 099'), 'filtered catalog should include full headings')
    assert.ok(!filtered.includes('doc-001-synthetic.md'))

    const paged = await corpusCatalog(dir, { offset: 100, limit: 3, maxChars: 7500 })
    assert.ok(paged.includes('doc-101-synthetic.md'))
    assert.ok(paged.includes('doc-103-synthetic.md'))
    assert.ok(!paged.includes('doc-104-synthetic.md'))
    assert.ok(paged.includes('offset=103'))
  } finally {
    fs.rmSync(dir, { recursive: true, force: true })
  }
})

test('readTextRange supports start_line/end_line, tail, and clean line-boundary truncation', async () => {
  const dir = makeTmpDir('aristo-range-')
  try {
    const lines = Array.from({ length: 600 }, (_, i) => `Line number ${i + 1} synthetic content payload.`)
    fs.writeFileSync(path.join(dir, 'long.md'), lines.join('\n'), 'utf-8')

    const r1 = await readTextRange(dir, { path: 'long.md', start_line: 450, end_line: 470 }, 8000)
    assert.strictEqual(r1.truncated, false)
    assert.strictEqual(r1.startLine, 450)
    assert.strictEqual(r1.endLine, 470)
    assert.ok(r1.content.includes('450: Line number 450'))
    assert.ok(r1.content.includes('470: Line number 470'))
    assert.ok(!r1.content.includes('449: '))

    const r2 = await readTextRange(dir, { path: 'long.md', start_line: 1, end_line: 500 }, 1200)
    assert.strictEqual(r2.truncated, true)
    assert.ok(r2.content.length <= 1450)
    assert.match(r2.content, /\[TRUNCATED:.*start_line=/)

    const r3 = await readTextRange(dir, { path: 'long.md', tail: 5 }, 8000)
    assert.ok(r3.content.includes('596: Line number 596'))
    assert.ok(r3.content.includes('600: Line number 600'))
  } finally {
    fs.rmSync(dir, { recursive: true, force: true })
  }
})

test('grepCorpus strips quotes, ranks deep multi-term blocks above early single-term hits, and shows full scoped TOC', async () => {
  const dir = makeTmpDir('aristo-grep-')
  try {
    for (let i = 1; i <= 6; i++) {
      fs.writeFileSync(path.join(dir, `doc-${i}.md`), `# Doc ${i}\n\n## Intro\nUnrelated text.\n`, 'utf-8')
    }
    const targetLines = ['# Target Manual']
    for (let s = 1; s <= 65; s++) {
      targetLines.push(`## Chapter ${s}`)
      if (s <= 10) targetLines.push('alpha only mention here')
      else targetLines.push('filler line')
    }
    // Deep multi-term match past the old perFileCap=3 cutoff
    targetLines.push('## Appendix Z')
    targetLines.push('| Metric | Value |')
    targetLines.push('| --- | --- |')
    targetLines.push('| alpha omega | 999 units |')
    fs.writeFileSync(path.join(dir, 'doc-deep.md'), targetLines.join('\n'), 'utf-8')

    // Quoted search term must still match
    const quoted = await grepCorpus(dir, { pattern: '"omega"', path: 'doc-deep.md' })
    assert.ok(quoted.text.includes('999 units'), 'quoted term should strip outer quotes and match')

    // Wide multi-term search must collect deep block and rank it #1
    const wide = await grepCorpus(dir, { pattern: ['alpha', 'omega'] })
    const firstBlock = wide.text.split('\n\n')[0]
    assert.ok(firstBlock.includes('999 units'), 'multi-term deep block must outrank early single-term hits')

    // Scoped multi-term search must also rank multi-term block #1
    const scoped = await grepCorpus(dir, { pattern: ['alpha', 'omega'], path: 'doc-deep.md' })
    assert.ok(scoped.text.split('\n\n')[0].includes('999 units'))

    // Scoped TOC must return >40 headings
    const toc = await grepCorpus(dir, { pattern: '## ', path: 'doc-deep.md', context: 0 })
    assert.ok(toc.text.includes('Chapter 65'), 'scoped TOC should include headings past 40')
    assert.ok(toc.text.includes('Appendix Z'))
  } finally {
    fs.rmSync(dir, { recursive: true, force: true })
  }
})

test('atomic binary Float32Array cache handles 75K vectors cleanly and invalidates safely', () => {
  const dir = makeTmpDir('aristo-vec-')
  try {
    const count = 75000
    const dim = 64
    const rawVecs = new Array(count)
    const blocks = new Array(count)
    for (let i = 0; i < count; i++) {
      const v = new Float32Array(dim)
      v[0] = (i === 42424) ? 10 : 0.05
      v[1] = (i === 42424) ? 0 : (1 + (i % 7) * 0.1)
      rawVecs[i] = v
      blocks[i] = { file: i % 2 === 0 ? 'a.md' : 'b.md', line: i + 1, raw: `block ${i}` }
    }
    const flat = normalizeIntoFloat32(rawVecs, count, dim)
    const metaFile = path.join(dir, 'cache.meta.json')
    const binFile = path.join(dir, 'cache.bin')

    writeBinaryVecCacheAtomic(metaFile, binFile, {
      model: 'synthetic-embed',
      sig: 'sig-123',
      dim,
      count,
      flat,
    })

    const loaded = readBinaryVecCache(metaFile, binFile, {
      model: 'synthetic-embed',
      sig: 'sig-123',
      expectedCount: count,
    })
    assert.ok(loaded, 'binary cache must load cleanly')
    assert.strictEqual(loaded.count, count)
    assert.strictEqual(loaded.dim, dim)

    const q = new Float32Array(dim)
    q[0] = 1
    const picks = dotTopK(loaded.vecs, dim, blocks, normalizeVector(q), null, 3, 0.45)
    assert.strictEqual(picks[0].i, 42424)

    // Invalidation checks
    assert.strictEqual(readBinaryVecCache(metaFile, binFile, { model: 'other', sig: 'sig-123', expectedCount: count }), null)
    assert.strictEqual(readBinaryVecCache(metaFile, binFile, { model: 'synthetic-embed', sig: 'wrong', expectedCount: count }), null)
    assert.strictEqual(readBinaryVecCache(metaFile, binFile, { model: 'synthetic-embed', sig: 'sig-123', expectedCount: count + 1 }), null)

    // Corrupt .bin falls back safely to null without throwing
    fs.writeFileSync(binFile, Buffer.from([1, 2, 3]))
    assert.strictEqual(readBinaryVecCache(metaFile, binFile, { model: 'synthetic-embed', sig: 'sig-123', expectedCount: count }), null)
  } finally {
    fs.rmSync(dir, { recursive: true, force: true })
  }
})

test('ARISTO_DISABLE_EMBEDDINGS and pre-flight context guard work end-to-end against /chat', async () => {
  const prev = process.env.ARISTO_DISABLE_EMBEDDINGS
  process.env.ARISTO_DISABLE_EMBEDDINGS = '1'
  assert.strictEqual(isEmbeddingsDisabled(), true)
  if (prev === undefined) delete process.env.ARISTO_DISABLE_EMBEDDINGS
  else process.env.ARISTO_DISABLE_EMBEDDINGS = prev

  const fake = createFakeLlama()
  const llamaPort = await fake.listen()
  const freePort = () => new Promise((resolve) => {
    const s = require('net').createServer().listen(0, '127.0.0.1', () => { const p = s.address().port; s.close(() => resolve(p)) })
  })
  const apiPort = await freePort()
  const tmp = makeTmpDir('aristo-ctxguard-')
  const docs = path.join(tmp, 'docs'); fs.mkdirSync(docs)
  // Build a file with ~7500 chars of matching lines so each read_text_file returns ~7800 chars
  const bigLines = ['# Big Doc', '## Section 1']
  for (let i = 0; i < 120; i++) bigLines.push(`Row ${i}: ` + 'אבגדהוז '.repeat(12))
  fs.writeFileSync(path.join(docs, 'big.md'), bigLines.join('\n'), 'utf-8')

  let child
  try {
    child = spawn(process.execPath, [path.join(__dirname, 'chat.js')], {
      env: {
        ...process.env,
        ARISTO_LLAMA_PORT: String(llamaPort),
        ARISTO_LLAMA_EMBED_PORT: String(llamaPort),
        ARISTO_API_PORT: String(apiPort),
        ARISTO_DISABLE_EMBEDDINGS: '1',
        DOCS_PATH: docs,
        ARISTO_DATA_DIR: path.join(tmp, 'data'),
      },
      stdio: ['ignore', 'pipe', 'pipe'],
    })
    let ready = false
    for (let i = 0; i < 100; i++) {
      try {
        const r = await (await fetch(`http://127.0.0.1:${apiPort}/ready`)).json()
        if (r.ready) { ready = true; break }
      } catch {}
      await new Promise((r) => setTimeout(r, 100))
    }
    assert.ok(ready, 'chat.js must become ready')

    const embStatus = await (await fetch(`http://127.0.0.1:${apiPort}/embeddings/status`)).json()
    assert.strictEqual(embStatus.status, 'disabled')

    // Script 7 tool-call steps each requesting 2 parallel big reads (~15,600 chars/step = ~109K chars total)
    // which would vastly exceed 32K tokens without the pre-flight context guard.
    const turns = []
    for (let s = 0; s < 7; s++) {
      turns.push({
        chunks: [{
          tool_calls: [
            { index: 0, id: `c_${s}_a`, type: 'function', function: { name: 'read_text_file', arguments: JSON.stringify({ path: 'big.md', start_line: 1, end_line: 120 }) } },
            { index: 1, id: `c_${s}_b`, type: 'function', function: { name: 'read_text_file', arguments: JSON.stringify({ path: 'big.md', start_line: 1, end_line: 120 }) } },
          ],
        }],
        doneReason: 'tool_calls',
      })
    }
    turns.push({ chunks: [{ content: 'Bounded OK.' }] })
    fake.setScript(turns)

    const r = await fetch(`http://127.0.0.1:${apiPort}/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ messages: [{ role: 'user', content: 'Test?', parts: [{ type: 'text', text: 'Test?' }] }] }),
    })
    assert.strictEqual(r.status, 200)
    const body = await r.text()
    assert.ok(body.includes('Bounded OK.'))

    const lastReq = fake.chatRequests[fake.chatRequests.length - 1]
    const prunedCount = lastReq.messages.filter(m => m.role === 'tool' && m.content === '[earlier tool result pruned to fit context]').length
    assert.ok(prunedCount >= 8, `expected context guard to prune older tool results, pruned=${prunedCount}`)
    const totalReqChars = JSON.stringify(lastReq.messages).length
    assert.ok(totalReqChars < 55000, `expected bounded prompt size, got ${totalReqChars} chars`)
  } finally {
    child?.kill()
    await fake.close()
    fs.rmSync(tmp, { recursive: true, force: true })
  }
})

test('binary embedding build and search_content preserve semantic supplement within RESULT_CAP', async () => {
  const fake = createFakeLlama()
  const llamaPort = await fake.listen()
  const freePort = () => new Promise((resolve) => {
    const s = require('net').createServer().listen(0, '127.0.0.1', () => { const p = s.address().port; s.close(() => resolve(p)) })
  })
  const apiPort = await freePort()
  const tmp = makeTmpDir('aristo-emb-e2e-')
  const docs = path.join(tmp, 'docs'); fs.mkdirSync(docs)
  const lines = ['# Synthetic Handbook', '## Lots of Matches']
  for (let i = 0; i < 60; i++) {
    lines.push(`Line ${i}: keyword match payload ` + 'x'.repeat(160))
  }
  fs.writeFileSync(path.join(docs, 'handbook.md'), lines.join('\n'), 'utf-8')

  let child
  try {
    child = spawn(process.execPath, [path.join(__dirname, 'chat.js')], {
      env: {
        ...process.env,
        ARISTO_LLAMA_PORT: String(llamaPort),
        ARISTO_LLAMA_EMBED_PORT: String(llamaPort),
        ARISTO_API_PORT: String(apiPort),
        ARISTO_DISABLE_EMBEDDINGS: '0',
        DOCS_PATH: docs,
        ARISTO_DATA_DIR: path.join(tmp, 'data'),
      },
      stdio: ['ignore', 'pipe', 'pipe'],
    })
    let ready = false
    for (let i = 0; i < 100; i++) {
      try {
        const r = await (await fetch(`http://127.0.0.1:${apiPort}/ready`)).json()
        if (r.ready) { ready = true; break }
      } catch {}
      await new Promise((r) => setTimeout(r, 100))
    }
    assert.ok(ready)

    const buildRes = await (await fetch(`http://127.0.0.1:${apiPort}/embeddings/build`, { method: 'POST' })).json()
    assert.strictEqual(buildRes.started, true)

    let embStatus
    for (let i = 0; i < 50; i++) {
      embStatus = await (await fetch(`http://127.0.0.1:${apiPort}/embeddings/status`)).json()
      if (embStatus.status === 'fresh') break
      await new Promise((r) => setTimeout(r, 50))
    }
    assert.strictEqual(embStatus.status, 'fresh')
    assert.ok(fs.existsSync(path.join(tmp, '.embed_cache_docs_bge-m3.bin')), 'binary .bin cache should exist')
    assert.ok(fs.existsSync(path.join(tmp, '.embed_cache_docs_bge-m3.meta.json')), 'meta json cache should exist')
    assert.ok(!fs.existsSync(path.join(tmp, '.embed_cache_docs_bge-m3.json')), 'legacy monolithic json cache must not exist')

    fake.setScript([
      {
        chunks: [{
          tool_calls: [{
            index: 0, id: 'c_search', type: 'function',
            function: { name: 'search_content', arguments: JSON.stringify({ pattern: 'keyword', path: 'handbook.md', context: 0 }) },
          }],
        }],
        doneReason: 'tool_calls',
      },
      { chunks: [{ content: 'Done.' }] },
    ])

    const r = await fetch(`http://127.0.0.1:${apiPort}/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ messages: [{ role: 'user', content: 'Find semantic?', parts: [{ type: 'text', text: 'Find semantic?' }] }] }),
    })
    assert.strictEqual(r.status, 200)
    await r.text()
    const toolMsg = fake.chatRequests[1].messages.find(m => m.role === 'tool')
    const parsed = JSON.parse(toolMsg.content)
    assert.ok(parsed.text.includes('[Related passages by MEANING'), 'semantic supplement must not be truncated off')
    assert.ok(parsed.text.length <= 8200, `expected tool text within RESULT_CAP, got ${parsed.text.length}`)
  } finally {
    child?.kill()
    await fake.close()
    fs.rmSync(tmp, { recursive: true, force: true })
  }
})

test('semanticSupplement caps payload (~2400 chars) so long semantic blocks never starve lexical matches', async () => {
  const fake = createFakeLlama()
  const llamaPort = await fake.listen()
  const freePort = () => new Promise((resolve) => {
    const s = require('net').createServer().listen(0, '127.0.0.1', () => { const p = s.address().port; s.close(() => resolve(p)) })
  })
  const apiPort = await freePort()
  const tmp = makeTmpDir('aristo-semcap-')
  const docs = path.join(tmp, 'docs'); fs.mkdirSync(docs)
  // Build 3 large paragraph blocks (~1500 chars each) plus 60 short keyword lines
  const lines = ['# Synthetic Cap Test']
  for (let b = 0; b < 3; b++) {
    lines.push(`## Big Block ${b}`)
    lines.push(Array.from({ length: 12 }, (_, k) => `Long semantic block ${b} line ${k}: ` + 'z'.repeat(100)).join('\n'))
    lines.push('')
  }
  lines.push('## Lexical Table')
  for (let i = 0; i < 60; i++) {
    lines.push(`row_${i} target_token value_${i} ` + 'y'.repeat(90))
  }
  fs.writeFileSync(path.join(docs, 'cap.md'), lines.join('\n'), 'utf-8')

  let child
  try {
    child = spawn(process.execPath, [path.join(__dirname, 'chat.js')], {
      env: {
        ...process.env,
        ARISTO_LLAMA_PORT: String(llamaPort),
        ARISTO_LLAMA_EMBED_PORT: String(llamaPort),
        ARISTO_API_PORT: String(apiPort),
        ARISTO_DISABLE_EMBEDDINGS: '0',
        DOCS_PATH: docs,
        ARISTO_DATA_DIR: path.join(tmp, 'data'),
      },
      stdio: ['ignore', 'pipe', 'pipe'],
    })
    let ready = false
    for (let i = 0; i < 100; i++) {
      try {
        const r = await (await fetch(`http://127.0.0.1:${apiPort}/ready`)).json()
        if (r.ready) { ready = true; break }
      } catch {}
      await new Promise((r) => setTimeout(r, 100))
    }
    assert.ok(ready)
    await fetch(`http://127.0.0.1:${apiPort}/embeddings/build`, { method: 'POST' })
    for (let i = 0; i < 50; i++) {
      const s = await (await fetch(`http://127.0.0.1:${apiPort}/embeddings/status`)).json()
      if (s.status === 'fresh') break
      await new Promise((r) => setTimeout(r, 50))
    }

    fake.setScript([
      {
        chunks: [{
          tool_calls: [{
            index: 0, id: 'c_cap', type: 'function',
            function: { name: 'search_content', arguments: JSON.stringify({ pattern: 'target_token', path: 'cap.md', context: 0 }) },
          }],
        }],
        doneReason: 'tool_calls',
      },
      { chunks: [{ content: 'OK.' }] },
    ])
    const r = await fetch(`http://127.0.0.1:${apiPort}/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ messages: [{ role: 'user', content: 'Q?', parts: [{ type: 'text', text: 'Q?' }] }] }),
    })
    assert.strictEqual(r.status, 200)
    await r.text()
    const toolMsg = fake.chatRequests[1].messages.find(m => m.role === 'tool')
    const parsed = JSON.parse(toolMsg.content)
    const marker = '[Related passages by MEANING'
    const idx = parsed.text.indexOf(marker)
    assert.ok(idx > 0, 'semantic supplement should be present')
    const lexicalLen = idx
    const supLen = parsed.text.length - idx
    assert.ok(supLen <= 2450, `semantic supplement must be capped near 2400 chars, got ${supLen}`)
    assert.ok(lexicalLen >= 5000, `lexical portion must keep >=5000 chars headroom, got ${lexicalLen}`)
  } finally {
    child?.kill()
    await fake.close()
    fs.rmSync(tmp, { recursive: true, force: true })
  }
})

test('forced-final turn retries on raw <tool_call> XML and strips leftover markup', async () => {
  const fake = createFakeLlama()
  const llamaPort = await fake.listen()
  const freePort = () => new Promise((resolve) => {
    const s = require('net').createServer().listen(0, '127.0.0.1', () => { const p = s.address().port; s.close(() => resolve(p)) })
  })
  const apiPort = await freePort()
  const tmp = makeTmpDir('aristo-xmlguard-')
  const docs = path.join(tmp, 'docs'); fs.mkdirSync(docs)
  fs.writeFileSync(path.join(docs, 'doc.md'), '# Doc\n\n## Sec\nValue 42 units.\n', 'utf-8')

  let child
  try {
    child = spawn(process.execPath, [path.join(__dirname, 'chat.js')], {
      env: {
        ...process.env,
        ARISTO_LLAMA_PORT: String(llamaPort),
        ARISTO_LLAMA_EMBED_PORT: String(llamaPort),
        ARISTO_API_PORT: String(apiPort),
        ARISTO_DISABLE_EMBEDDINGS: '1',
        DOCS_PATH: docs,
        ARISTO_DATA_DIR: path.join(tmp, 'data'),
      },
      stdio: ['ignore', 'pipe', 'pipe'],
    })
    for (let i = 0; i < 100; i++) {
      try {
        const r = await (await fetch(`http://127.0.0.1:${apiPort}/ready`)).json()
        if (r.ready) break
      } catch {}
      await new Promise((r) => setTimeout(r, 100))
    }

    // 8 tool-call steps (exhausting max_steps=8), then forced-final emits raw <tool_call>,
    // then retry turn returns clean plain-text answer.
    const eightToolSteps = Array.from({ length: 8 }, (_, s) => ({
      chunks: [{
        tool_calls: [{
          index: 0, id: `c_${s}`, type: 'function',
          function: { name: 'list_directory', arguments: '{"path":"."}' },
        }],
      }],
      doneReason: 'tool_calls',
    }))
    fake.setScript([
      ...eightToolSteps,
      { chunks: [{ content: '<tool_call>\n{"name":"search_content","arguments":{"pattern":"42"}}\n</tool_call>' }] },
      { chunks: [{ content: 'The value is 42 units (doc.md).' }] },
    ])

    const r1 = await fetch(`http://127.0.0.1:${apiPort}/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ messages: [{ role: 'user', content: 'Value?', parts: [{ type: 'text', text: 'Value?' }] }] }),
    })
    assert.strictEqual(r1.status, 200)
    const raw1 = await r1.text()
    let text1 = ''
    for (const line of raw1.split('\n')) {
      const m = line.match(/^0:(.*)$/)
      if (m) text1 += JSON.parse(m[1])
    }
    assert.strictEqual(text1, 'The value is 42 units (doc.md).')
    assert.ok(!text1.includes('<tool_call>'), 'raw <tool_call> XML must never leak into streamed answer')
    assert.strictEqual(fake.chatRequests.length, 10, 'expected 8 tool turns + 1 forced-final + 1 XML-guard retry')
    assert.strictEqual(fake.chatRequests[0].cache_prompt, true, 'cache_prompt should be enabled by default')
    assert.strictEqual(fake.chatRequests[9].tool_choice, 'none', 'forced-final retry must pass tool_choice=none')
    assert.deepStrictEqual(fake.chatRequests[9].tools, fake.chatRequests[0].tools, 'tools array must stay identical to preserve KV prefix')

    // Case 2: if retry STILL contains trailing <tool_call> markup, strip it cleanly
    fake.setScript([
      ...eightToolSteps,
      { chunks: [{ content: '<tool_call>{"name":"read_text_file","arguments":{"path":"doc.md"}}</tool_call>' }] },
      { chunks: [{ content: 'Clean answer 42 (doc.md).<tool_call>{"name":"x"}</tool_call>' }] },
    ])
    const r2 = await fetch(`http://127.0.0.1:${apiPort}/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ messages: [{ role: 'user', content: 'Value?', parts: [{ type: 'text', text: 'Value?' }] }] }),
    })
    assert.strictEqual(r2.status, 200)
    const raw2 = await r2.text()
    let text2 = ''
    for (const line of raw2.split('\n')) {
      const m = line.match(/^0:(.*)$/)
      if (m) text2 += JSON.parse(m[1])
    }
    assert.strictEqual(text2, 'Clean answer 42 (doc.md).')
  } finally {
    child?.kill()
    await fake.close()
    fs.rmSync(tmp, { recursive: true, force: true })
  }
})

test('GET /ready checks live llama-server health and llama-launcher passes -np 1 --cache-ram 4096 + MTP flags', async () => {
  const { startLlamaServers, buildChatServerArgs } = require('./llama-launcher')
  const tmp = makeTmpDir('aristo-ready-launch-')
  try {
    // 0. Pure buildChatServerArgs unit checks
    const defArgs = buildChatServerArgs({ chatModelPath: 'm.gguf' })
    assert.ok(defArgs.includes('--cache-ram') && defArgs[defArgs.indexOf('--cache-ram') + 1] === '4096')
    assert.ok(defArgs.includes('--spec-type') && defArgs[defArgs.indexOf('--spec-type') + 1] === 'draft-mtp,ngram-mod')
    assert.ok(defArgs.includes('--spec-draft-n-max') && defArgs[defArgs.indexOf('--spec-draft-n-max') + 1] === '3')
    assert.ok(defArgs.includes('--spec-ngram-mod-n-min') && defArgs[defArgs.indexOf('--spec-ngram-mod-n-min') + 1] === '4')
    assert.ok(defArgs.includes('--spec-ngram-mod-n-max') && defArgs[defArgs.indexOf('--spec-ngram-mod-n-max') + 1] === '24')

    const noSpecArgs = buildChatServerArgs({ chatModelPath: 'm.gguf', specType: 'none' })
    assert.ok(!noSpecArgs.includes('--spec-type'))
    const disabledMtpArgs = buildChatServerArgs({ chatModelPath: 'm.gguf', disableMtp: true })
    assert.ok(!disabledMtpArgs.includes('--spec-type'))
    const mtpOnlyArgs = buildChatServerArgs({ chatModelPath: 'm.gguf', specType: 'draft-mtp' })
    assert.ok(mtpOnlyArgs.includes('--spec-draft-n-max'))
    assert.ok(!mtpOnlyArgs.includes('--spec-ngram-mod-n-min'))

    // 1. Verify llama-launcher spawns chatProc with -np 1 --cache-ram 4096 + MTP flags and honors ARISTO_ENGINE=qwen4-lite
    const modelsDir = path.join(tmp, 'models'); fs.mkdirSync(modelsDir)
    const chatGguf = path.join(modelsDir, 'Qwen3.8-27B-UD-Q4_K_S.gguf')
    const embedGguf = path.join(modelsDir, 'bge-m3-Q8_0.gguf')
    fs.writeFileSync(chatGguf, 'fake-gguf')
    fs.writeFileSync(embedGguf, 'fake-embed')
    const argsOut = path.join(tmp, 'args.txt')
    const fakeBin = path.join(tmp, 'fake-llama.sh')
    fs.writeFileSync(fakeBin, `#!/bin/sh\necho "$@" >> "${argsOut}"\nsleep 5\n`, { mode: 0o755 })

    const prevBin = process.env.ARISTO_LLAMA_BIN
    const prevDis = process.env.ARISTO_DISABLE_EMBEDDINGS
    const prevEng = process.env.ARISTO_ENGINE
    process.env.ARISTO_LLAMA_BIN = fakeBin
    process.env.ARISTO_DISABLE_EMBEDDINGS = '1'
    delete process.env.ARISTO_ENGINE
    const launched = startLlamaServers({
      llamaDir: tmp,
      modelsDir,
      agentPackagePath: path.join(__dirname, '../packages/aristo-agent'),
      chatPort: '19435',
      embedPort: '19436',
    })
    assert.ok(launched.chatProc, 'chatProc should spawn')
    assert.strictEqual(launched.embedProc, null, 'embedProc must be skipped when ARISTO_DISABLE_EMBEDDINGS=1')
    for (let i = 0; i < 20 && !fs.existsSync(argsOut); i++) await new Promise(r => setTimeout(r, 50))
    launched.stop()

    // Test ARISTO_ENGINE=qwen4-lite skips chatProc while keeping embedProc
    process.env.ARISTO_ENGINE = 'qwen4-lite'
    process.env.ARISTO_DISABLE_EMBEDDINGS = '0'
    const launchedQ4 = startLlamaServers({
      llamaDir: tmp,
      modelsDir,
      agentPackagePath: path.join(__dirname, '../packages/aristo-agent'),
      chatPort: '19435',
      embedPort: '19436',
    })
    assert.strictEqual(launchedQ4.chatProc, null, 'chatProc must be skipped when ARISTO_ENGINE=qwen4-lite')
    assert.ok(launchedQ4.embedProc, 'embedProc must still spawn under ARISTO_ENGINE=qwen4-lite')
    launchedQ4.stop()

    if (prevBin === undefined) delete process.env.ARISTO_LLAMA_BIN
    else process.env.ARISTO_LLAMA_BIN = prevBin
    if (prevDis === undefined) delete process.env.ARISTO_DISABLE_EMBEDDINGS
    else process.env.ARISTO_DISABLE_EMBEDDINGS = prevDis
    if (prevEng === undefined) delete process.env.ARISTO_ENGINE
    else process.env.ARISTO_ENGINE = prevEng

    const recorded = fs.readFileSync(argsOut, 'utf-8')
    assert.ok(recorded.includes('-np 1'), `expected -np 1 in llama-chat args, got: ${recorded}`)
    assert.ok(recorded.includes('--cache-ram 4096'), `expected --cache-ram 4096 in llama-chat args, got: ${recorded}`)
    assert.ok(recorded.includes('--spec-type draft-mtp,ngram-mod'), `expected --spec-type draft-mtp,ngram-mod, got: ${recorded}`)

    // 2. Verify GET /ready reflects live llama-server health (not stale cached true)
    const fake = createFakeLlama()
    const llamaPort = await fake.listen()
    const freePort = () => new Promise((resolve) => {
      const s = require('net').createServer().listen(0, '127.0.0.1', () => { const p = s.address().port; s.close(() => resolve(p)) })
    })
    const apiPort = await freePort()
    const docs = path.join(tmp, 'docs'); fs.mkdirSync(docs)
    fs.writeFileSync(path.join(docs, 'd.md'), '# D\nText\n')
    let child
    try {
      child = spawn(process.execPath, [path.join(__dirname, 'chat.js')], {
        env: {
          ...process.env,
          ARISTO_LLAMA_PORT: String(llamaPort),
          ARISTO_LLAMA_EMBED_PORT: String(llamaPort),
          ARISTO_API_PORT: String(apiPort),
          ARISTO_DISABLE_EMBEDDINGS: '1',
          DOCS_PATH: docs,
          ARISTO_DATA_DIR: path.join(tmp, 'data'),
        },
        stdio: ['ignore', 'pipe', 'pipe'],
      })
      for (let i = 0; i < 100; i++) {
        try {
          const r = await (await fetch(`http://127.0.0.1:${apiPort}/ready`)).json()
          if (r.ready) break
        } catch {}
        await new Promise((r) => setTimeout(r, 100))
      }
      const rUp = await (await fetch(`http://127.0.0.1:${apiPort}/ready`)).json()
      assert.strictEqual(rUp.ready, true)

      await fake.close()
      const rDown = await (await fetch(`http://127.0.0.1:${apiPort}/ready`)).json()
      assert.strictEqual(rDown.ready, false, 'GET /ready must return false when llama-server is dead')

      await fake.listen(llamaPort)
      const rRecovered = await (await fetch(`http://127.0.0.1:${apiPort}/ready`)).json()
      assert.strictEqual(rRecovered.ready, true, 'GET /ready must recover once llama-server /health returns 200')
    } finally {
      child?.kill()
      await fake.close()
    }
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true })
  }
})


