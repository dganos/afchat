// Unit + integration tests for recursive split ("halbana") model discovery,
// streaming SHA-256 auto-assembly, caching, corruption rejection, and live
// switching through api/chat.js (/models, /ready, /models/select).

const assert = require('assert')
const crypto = require('crypto')
const fs = require('fs')
const http = require('http')
const net = require('net')
const os = require('os')
const path = require('path')
const { test } = require('node:test')

const {
  scanModelsCatalog,
  pickDefaultModel,
  ensureModelAssembled,
  ensureEmbedAssembled,
} = require('./model-catalog')
const { createModelManager } = require('./llama-launcher')

function sha256(buf) {
  return crypto.createHash('sha256').update(buf).digest('hex')
}

function makeTmpDir(prefix = 'aristo-mc-') {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix))
}

function writeSplitFile(dirs, baseName, data, chunkSize) {
  const parts = []
  let idx = 0
  for (let off = 0; off < data.length; off += chunkSize) {
    const slice = data.subarray(off, Math.min(data.length, off + chunkSize))
    const name = `${baseName}.part${String(idx).padStart(2, '0')}`
    const dir = dirs[idx % dirs.length]
    fs.mkdirSync(dir, { recursive: true })
    fs.writeFileSync(path.join(dir, name), slice)
    parts.push(name)
    idx++
  }
  return parts
}

function freePort() {
  return new Promise((resolve) => {
    const s = net.createServer().listen(0, '127.0.0.1', () => {
      const p = s.address().port
      s.close(() => resolve(p))
    })
  })
}

function httpReq(port, method, urlPath, body) {
  return new Promise((resolve, reject) => {
    const payload = body ? JSON.stringify(body) : null
    const req = http.request({
      hostname: '127.0.0.1',
      port,
      method,
      path: urlPath,
      headers: payload ? { 'Content-Type': 'application/json', 'Content-Length': Buffer.byteLength(payload) } : {},
    }, (res) => {
      let data = ''
      res.on('data', (c) => { data += c })
      res.on('end', () => {
        let json = null
        try { json = JSON.parse(data) } catch {}
        resolve({ status: res.statusCode, text: data, json })
      })
    })
    req.on('error', reject)
    if (payload) req.write(payload)
    req.end()
  })
}

test('scanModelsCatalog discovers split Qwen4, split Qwen3.8, assembled Gemma4, and split bge-m3', () => {
  const tmp = makeTmpDir()
  try {
    const modelsDir = path.join(tmp, 'models')
    const q4Root = path.join(modelsDir, 'qwen4')
    const b1 = path.join(q4Root, 'batch_01')
    const b2 = path.join(q4Root, 'batch_02')
    const q38Root = path.join(modelsDir, 'qwen3.8')
    const q38b1 = path.join(q38Root, 'batch_01')
    const q38b2 = path.join(q38Root, 'batch_02')
    const engDir = path.join(tmp, 'engine')
    const assembleDir = path.join(tmp, 'assembled')
    fs.mkdirSync(engDir, { recursive: true })

    const wData = Buffer.from('QWEN4_WEIGHTS_CONTENT_0123456789')
    const tData = Buffer.from('QWEN4_TABLES_CONTENT_ABCDEFGH')
    const dfData = Buffer.from('DFLASH2_DATA')
    const wParts = writeSplitFile([b1, b2], 'tiles-v1-lite-20g.q4w', wData, 12)
    const tParts = writeSplitFile([b1, b2], 'tiles-v1.q4t', tData, 15)
    fs.writeFileSync(path.join(b2, 'dflash2-i4-lm4.q4df'), dfData)
    fs.writeFileSync(path.join(b2, 'tiktoken.model'), 'tok')
    fs.writeFileSync(path.join(b2, 'tokenizer_config.json'), '{}')
    fs.writeFileSync(path.join(b2, 'encoding_qwen4.py'), '# enc')
    fs.writeFileSync(path.join(b2, 'libq4gpu.so'), 'ELF-fake-so')
    fs.writeFileSync(path.join(b2, 'manifest.json'), JSON.stringify({
      mode: 'qwen4',
      models: [
        { kind: 'weights', filename: 'tiles-v1-lite-20g.q4w', size: wData.length, sha256: sha256(wData), parts: wParts },
        { kind: 'tables', filename: 'tiles-v1.q4t', size: tData.length, sha256: sha256(tData), parts: tParts },
      ],
    }))

    // Split Qwen3.8 GGUF (MTP-capable)
    const q38Data = Buffer.from('QWEN38_UD_Q4_K_S_FAKE_BYTES')
    writeSplitFile([q38b1, q38b2], 'Qwen3.8-27B-UD-Q4_K_S.gguf', q38Data, 10)

    // Assembled Gemma4 GGUF (non-MTP)
    fs.writeFileSync(path.join(modelsDir, 'gemma-4-E4B-it.gguf'), 'GEMMA4_FAKE')

    // Split bge-m3 embedding GGUF inside qwen4 batch_02
    const embData = Buffer.from('BGE_M3_FAKE_EMBED_DATA')
    writeSplitFile([b1, b2], 'bge-m3-Q8_0.gguf', embData, 11)

    const fakeLlama = path.join(tmp, 'llama-server')
    fs.writeFileSync(fakeLlama, '#!/bin/sh\n', { mode: 0o755 })

    const cat = scanModelsCatalog({
      modelsDir,
      engineDir: engDir,
      llamaBin: fakeLlama,
      assembleDir,
      env: {},
      platform: 'linux',
    })

    // Priority order: qwen4-35b-a3b -> qwen3.8-27b -> gemma-4-e4b
    assert.deepStrictEqual(cat.models.map((m) => m.id), ['qwen4-35b-a3b', 'qwen3.8-27b', 'gemma-4-e4b'])
    const q4 = cat.models[0]
    assert.strictEqual(q4.engine, 'qwen4-lite')
    assert.strictEqual(q4.sourceMode, 'split')
    assert.strictEqual(q4.assembled, false)
    assert.strictEqual(q4.available, true)
    assert.strictEqual(q4.hasDflash2, true)
    assert.strictEqual(q4.totalBytes, wData.length + tData.length + dfData.length + 3 + 2 + 5)

    const q38 = cat.models[1]
    assert.strictEqual(q38.engine, 'llama')
    assert.strictEqual(q38.sourceMode, 'split')
    assert.strictEqual(q38.supportsMtp, true)
    assert.strictEqual(q38.available, true)

    const g4 = cat.models[2]
    assert.strictEqual(g4.engine, 'llama')
    assert.strictEqual(g4.sourceMode, 'assembled')
    assert.strictEqual(g4.supportsMtp, false)
    assert.strictEqual(g4.available, true)

    assert.ok(cat.embed)
    assert.strictEqual(cat.embed.sourceMode, 'split')

    const chosen = pickDefaultModel(cat, { pkgModelId: 'qwen4-35b-a3b' })
    assert.strictEqual(chosen.id, 'qwen4-35b-a3b')
    const chosenSaved = pickDefaultModel(cat, { savedModelId: 'gemma-4-e4b', pkgModelId: 'qwen4-35b-a3b' })
    assert.strictEqual(chosenSaved.id, 'gemma-4-e4b')
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true })
  }
})

test('ensureModelAssembled verifies SHA-256, caches via .ready.json, keeps originals, and rejects corruption', async () => {
  const tmp = makeTmpDir()
  try {
    const modelsDir = path.join(tmp, 'models')
    const b1 = path.join(modelsDir, 'batch_01')
    const b2 = path.join(modelsDir, 'batch_02')
    const assembleDir = path.join(tmp, 'assembled')
    const wData = Buffer.from('A'.repeat(2048) + 'B'.repeat(2048))
    const tData = Buffer.from('C'.repeat(3000))
    const wParts = writeSplitFile([b1, b2], 'tiles-v1-lite-20g.q4w', wData, 1000)
    const tParts = writeSplitFile([b1, b2], 'tiles-v1.q4t', tData, 1200)
    fs.writeFileSync(path.join(b2, 'libq4gpu.so'), 'ELF-so')
    fs.writeFileSync(path.join(b2, 'manifest.json'), JSON.stringify({
      mode: 'qwen4',
      models: [
        { kind: 'weights', filename: 'tiles-v1-lite-20g.q4w', size: wData.length, sha256: sha256(wData), parts: wParts },
        { kind: 'tables', filename: 'tiles-v1.q4t', size: tData.length, sha256: sha256(tData), parts: tParts },
      ],
    }))

    const cat = scanModelsCatalog({ modelsDir, engineDir: tmp, assembleDir, env: {}, platform: 'linux' })
    const q4 = cat.models[0]
    const seenPct = []
    const res1 = await ensureModelAssembled(q4, { assembleDir, onProgress: (pct) => seenPct.push(pct) })
    assert.strictEqual(fs.readFileSync(res1.weightsPath).equals(wData), true)
    assert.strictEqual(fs.readFileSync(res1.tablesPath).equals(tData), true)
    assert.strictEqual(fs.existsSync(res1.libraryPath), true)
    assert.ok(seenPct.includes(100), 'expected progress to reach 100%')

    // Originals remain untouched
    assert.strictEqual(fs.existsSync(path.join(b1, wParts[0])), true)

    // Second scan recognizes assembled cache immediately
    const cat2 = scanModelsCatalog({ modelsDir, engineDir: tmp, assembleDir, env: {}, platform: 'linux' })
    assert.strictEqual(cat2.models[0].assembled, true)

    // Corrupt a part and ensure SHA-256 verification fails cleanly (no stale target left)
    const badModels = path.join(tmp, 'bad-models')
    const bb = path.join(badModels, 'batch_01')
    const gData = Buffer.from('GOOD_MODEL_BYTES')
    const gParts = writeSplitFile([bb], 'test.gguf', gData, 8)
    fs.writeFileSync(path.join(bb, 'manifest.json'), JSON.stringify({
      models: [{ kind: 'chat', filename: 'test.gguf', size: gData.length, sha256: sha256(gData), parts: gParts }],
    }))
    fs.writeFileSync(path.join(bb, gParts[0]), 'BAD_BYTE')
    const badCat = scanModelsCatalog({ modelsDir: badModels, engineDir: tmp, assembleDir, env: {}, platform: 'linux' })
    await assert.rejects(
      () => ensureModelAssembled(badCat.models[0], { assembleDir }),
      /SHA-256 mismatch/
    )
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true })
  }
})

test('ensureEmbedAssembled handles split bge-m3 and preserves original parts', async () => {
  const tmp = makeTmpDir()
  try {
    const modelsDir = path.join(tmp, 'models')
    const b1 = path.join(modelsDir, 'batch_01')
    const assembleDir = path.join(tmp, 'assembled')
    const emb = Buffer.from('EMBEDDING_BYTES_1234567890')
    writeSplitFile([b1], 'bge-m3-Q8_0.gguf', emb, 10)
    const cat = scanModelsCatalog({ modelsDir, engineDir: tmp, assembleDir, env: {}, platform: 'linux' })
    const out = await ensureEmbedAssembled(cat.embed, { assembleDir })
    assert.strictEqual(fs.readFileSync(out).equals(emb), true)
    assert.strictEqual(fs.existsSync(path.join(b1, 'bge-m3-Q8_0.gguf.part00')), true)
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true })
  }
})

test('createModelManager + api/chat.js support GET /models, /ready progress, and live POST /models/select', async () => {
  const tmp = makeTmpDir()
  const prevManager = global.__aristoModelManager
  const prevEnv = {
    ARISTO_API_PORT: process.env.ARISTO_API_PORT,
    ARISTO_LLAMA_PORT: process.env.ARISTO_LLAMA_PORT,
    ARISTO_MODELS_DIR: process.env.ARISTO_MODELS_DIR,
    ARISTO_DATA_DIR: process.env.ARISTO_DATA_DIR,
    DOCS_PATH: process.env.DOCS_PATH,
    ARISTO_DISABLE_EMBEDDINGS: process.env.ARISTO_DISABLE_EMBEDDINGS,
    ARISTO_QWEN4_PYTHON: process.env.ARISTO_QWEN4_PYTHON,
    ARISTO_LLAMA_BIN: process.env.ARISTO_LLAMA_BIN,
    ARISTO_ENGINE: process.env.ARISTO_ENGINE,
  }

  // Minimal HTTP fake backend responding to /health and /v1/chat/completions
  const chatBackend = http.createServer((req, res) => {
    if (req.url === '/health') { res.writeHead(200); res.end('{"status":"ok"}'); return }
    if (req.url === '/v1/chat/completions') {
      res.writeHead(200, { 'Content-Type': 'application/json' })
      res.end(JSON.stringify({ choices: [{ message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }] }))
      return
    }
    res.writeHead(404); res.end()
  })
  await new Promise((r) => chatBackend.listen(0, '127.0.0.1', r))
  const llamaPort = chatBackend.address().port
  const apiPort = await freePort()

  const modelsDir = path.join(tmp, 'models')
  const q4Dir = path.join(modelsDir, 'qwen4')
  const dataDir = path.join(tmp, 'data')
  const docsDir = path.join(tmp, 'docs')
  fs.mkdirSync(path.join(q4Dir, 'batch_01'), { recursive: true })
  fs.mkdirSync(dataDir, { recursive: true })
  fs.mkdirSync(docsDir, { recursive: true })
  fs.writeFileSync(path.join(docsDir, 'doc.md'), '# Doc\nHello\n')

  writeSplitFile([path.join(q4Dir, 'batch_01')], 'tiles-v1-lite-20g.q4w', Buffer.from('W123456'), 4)
  writeSplitFile([path.join(q4Dir, 'batch_01')], 'tiles-v1.q4t', Buffer.from('T123456'), 4)
  fs.writeFileSync(path.join(q4Dir, 'batch_01', 'libq4gpu.so'), 'ELF')
  fs.writeFileSync(path.join(modelsDir, 'Qwen3.8-27B-UD-Q4_K_S.gguf'), 'GGUF')

  const launchLog = path.join(tmp, 'launches.log')
  const fakePy = path.join(tmp, 'fake-py.sh')
  const fakeLlama = path.join(tmp, 'fake-llama.sh')
  fs.writeFileSync(fakePy, `#!/bin/sh\necho "PY $@" >> "${launchLog}"\nsleep 30\n`, { mode: 0o755 })
  fs.writeFileSync(fakeLlama, `#!/bin/sh\necho "LLAMA $@" >> "${launchLog}"\nsleep 30\n`, { mode: 0o755 })

  const { spawn } = require('child_process')
  const bootstrap = path.join(tmp, 'boot.js')
  fs.writeFileSync(bootstrap, `
    const { createModelManager } = require(${JSON.stringify(path.join(__dirname, 'llama-launcher.js'))})
    const m = createModelManager({
      llamaDir: ${JSON.stringify(tmp)},
      modelsDir: ${JSON.stringify(modelsDir)},
      agentPackagePath: ${JSON.stringify(path.join(__dirname, '../packages/aristo-agent'))},
      engineDir: ${JSON.stringify(tmp)},
      dataDir: ${JSON.stringify(dataDir)},
      chatPort: ${JSON.stringify(String(llamaPort))},
    })
    global.__aristoModelManager = m
    m.startInitial()
    require(${JSON.stringify(path.join(__dirname, 'chat.js'))})
    process.on('SIGTERM', () => { m.stop(); process.exit(0) })
  `)

  let child = null
  try {
    child = spawn(process.execPath, [bootstrap], {
      env: {
        ...process.env,
        ARISTO_API_PORT: String(apiPort),
        ARISTO_LLAMA_PORT: String(llamaPort),
        ARISTO_MODELS_DIR: modelsDir,
        ARISTO_DATA_DIR: dataDir,
        DOCS_PATH: docsDir,
        ARISTO_DISABLE_EMBEDDINGS: '1',
        ARISTO_QWEN4_PYTHON: fakePy,
        ARISTO_LLAMA_BIN: fakeLlama,
      },
      stdio: 'ignore',
    })

    // Wait for warm-up
    let readyRes = null
    for (let i = 0; i < 60; i++) {
      try {
        readyRes = await httpReq(apiPort, 'GET', '/ready')
        if (readyRes.json?.ready) break
      } catch {}
      await new Promise((r) => setTimeout(r, 100))
    }
    assert.ok(readyRes?.json?.ready === true, `expected ready=true, got ${JSON.stringify(readyRes?.json)}`)
    assert.strictEqual(readyRes.json.model, 'qwen4-35b-a3b')
    assert.strictEqual(readyRes.json.phase, 'ready')

    // qwen4-lite weights live in GPU memory, so the RAM meter must not count them
    const memRes = await httpReq(apiPort, 'GET', '/memory')
    assert.strictEqual(memRes.json.loaded, 0)

    const modelsRes = await httpReq(apiPort, 'GET', '/models')
    assert.strictEqual(modelsRes.status, 200)
    assert.strictEqual(modelsRes.json.activeModelId, 'qwen4-35b-a3b')
    assert.deepStrictEqual(modelsRes.json.models.map((m) => m.id), ['qwen4-35b-a3b', 'qwen3.8-27b'])

    // Unknown model -> 404
    const missingRes = await httpReq(apiPort, 'POST', '/models/select', { id: 'no-such-model' })
    assert.strictEqual(missingRes.status, 404)

    // Live switch to qwen3.8-27b -> persists selected-model.json and becomes ready
    const sw = await httpReq(apiPort, 'POST', '/models/select', { id: 'qwen3.8-27b' })
    assert.strictEqual(sw.status, 200)
    assert.strictEqual(sw.json.switching, true)

    let after = null
    for (let i = 0; i < 60; i++) {
      after = await httpReq(apiPort, 'GET', '/ready')
      if (after.json?.ready && after.json?.model === 'qwen3.8-27b') break
      await new Promise((r) => setTimeout(r, 100))
    }
    assert.strictEqual(after.json.ready, true)
    assert.strictEqual(after.json.model, 'qwen3.8-27b')
    const saved = JSON.parse(fs.readFileSync(path.join(dataDir, 'selected-model.json'), 'utf-8'))
    assert.strictEqual(saved.id, 'qwen3.8-27b')

    const logText = fs.readFileSync(launchLog, 'utf-8')
    assert.ok(logText.includes('PY -m server'), `expected qwen4-lite launch in log, got: ${logText}`)
    assert.ok(logText.includes('LLAMA -m '), `expected llama-server launch in log, got: ${logText}`)
    assert.ok(logText.includes('--spec-type draft-mtp,ngram-mod'), `expected MTP flags for UD-Q4_K_S, got: ${logText}`)
  } finally {
    if (child) {
      child.kill('SIGTERM')
      await new Promise((r) => { child.once('exit', r); setTimeout(r, 1500) })
    }
    chatBackend.close()
    fs.rmSync(tmp, { recursive: true, force: true })
  }
})

test('a chat server that dies on start is reported at once', async () => {
  const tmp = makeTmpDir()
  const [apiPort, llamaPort] = [await freePort(), await freePort()]
  const modelsDir = path.join(tmp, 'models')
  const q4Dir = path.join(modelsDir, 'qwen4')
  fs.mkdirSync(q4Dir, { recursive: true })
  fs.mkdirSync(path.join(tmp, 'docs'))
  for (const f of ['tiles-v1-lite-20g.q4w', 'tiles-v1.q4t']) fs.writeFileSync(path.join(q4Dir, f), 'x')
  // Where reassemble.ps1 puts the library: models/dll, no copying into the engine folder needed.
  fs.mkdirSync(path.join(modelsDir, 'dll'))
  fs.writeFileSync(path.join(modelsDir, 'dll', process.platform === 'win32' ? 'q4gpu.dll' : 'libq4gpu.so'), 'LIB')
  const fakePy = path.join(tmp, 'fake-py.sh')
  fs.writeFileSync(fakePy, '#!/bin/sh\nsleep 0.3\nexit 3\n', { mode: 0o755 })

  const bootstrap = path.join(tmp, 'boot.js')
  fs.writeFileSync(bootstrap, `
    const { createModelManager } = require(${JSON.stringify(path.join(__dirname, 'llama-launcher.js'))})
    global.__aristoModelManager = createModelManager({
      llamaDir: ${JSON.stringify(tmp)},
      modelsDir: ${JSON.stringify(modelsDir)},
      agentPackagePath: ${JSON.stringify(path.join(__dirname, '../packages/aristo-agent'))},
      engineDir: ${JSON.stringify(tmp)},
      dataDir: ${JSON.stringify(path.join(tmp, 'data'))},
      chatPort: ${JSON.stringify(String(llamaPort))},
    })
    global.__aristoModelManager.startInitial()
    require(${JSON.stringify(path.join(__dirname, 'chat.js'))})
  `)
  const child = require('child_process').spawn(process.execPath, [bootstrap], {
    env: {
      ...process.env,
      ARISTO_API_PORT: String(apiPort),
      ARISTO_LLAMA_PORT: String(llamaPort),
      ARISTO_MODELS_DIR: modelsDir,
      ARISTO_DATA_DIR: path.join(tmp, 'data'),
      DOCS_PATH: path.join(tmp, 'docs'),
      ARISTO_DISABLE_EMBEDDINGS: '1',
      ARISTO_QWEN4_PYTHON: fakePy,
    },
    stdio: 'ignore',
  })
  try {
    let ready = null
    for (let i = 0; i < 80; i++) {
      try { ready = (await httpReq(apiPort, 'GET', '/ready')).json } catch {}
      if (ready?.phase === 'error') break
      await new Promise((r) => setTimeout(r, 100))
    }
    assert.strictEqual(ready?.phase, 'error', `expected an error within 8s, got ${JSON.stringify(ready)}`)
    assert.strictEqual(ready.ready, false)
    assert.match(ready.error, /code 3/)
  } finally {
    child.kill('SIGKILL')
    await new Promise((r) => { child.once('exit', r); setTimeout(r, 1500) })
    fs.rmSync(tmp, { recursive: true, force: true })
  }
})
