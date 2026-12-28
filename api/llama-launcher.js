// Shared launcher for the bundled llama.cpp server processes (used by both
// main.js in Electron and start-server.js in standalone mode).
//
// Runs up to two private llama-server processes on localhost:
//   1. Chat server  (ARISTO_LLAMA_PORT, default 11435)       — qwen3.8-27b GGUF
//   2. Embed server (ARISTO_LLAMA_EMBED_PORT, default 11436) — bge-m3 GGUF
//
// Never touches a system-installed llama-server unless ARISTO_LLAMA_BIN is set.

const { spawn } = require('child_process')
const fs = require('fs')
const path = require('path')
const { loadPackage, resolveGgufModel } = require('./agent-package')

function defaultKvCacheType() {
  if (process.env.ARISTO_KV_CACHE_TYPE) return process.env.ARISTO_KV_CACHE_TYPE
  return (process.platform === 'darwin' && process.arch === 'arm64') ? 'f16' : 'q8_0'
}

function buildRuntimeEnv(binDir) {
  const env = { ...process.env }
  if (process.platform === 'win32') {
    env.PATH = `${binDir};${env.PATH || ''}`
  } else if (process.platform === 'darwin') {
    env.DYLD_LIBRARY_PATH = env.DYLD_LIBRARY_PATH ? `${binDir}:${env.DYLD_LIBRARY_PATH}` : binDir
  } else {
    env.LD_LIBRARY_PATH = env.LD_LIBRARY_PATH ? `${binDir}:${env.LD_LIBRARY_PATH}` : binDir
  }
  return env
}

function spawnServer(bin, args, label, onLog) {
  const binDir = path.dirname(bin)
  const proc = spawn(bin, args, {
    cwd: binDir,
    env: buildRuntimeEnv(binDir),
  })
  const emit = (chunk) => {
    const text = chunk.toString()
    console.log(`[${label}]`, text.trimEnd())
    if (onLog) onLog('llama', `[${label}] ${text}`)
  }
  proc.stdout.on('data', emit)
  proc.stderr.on('data', emit)
  proc.on('error', (err) => {
    const msg = `[${label}] failed to start: ${err.message}`
    console.error(msg)
    if (onLog) onLog('llama', msg + '\n')
  })
  return proc
}

function buildChatServerArgs({
  chatModelPath,
  chatPort = process.env.ARISTO_LLAMA_PORT || '11435',
  ctxSize = 32768,
  modelAlias = 'qwen3.8-27b',
  kvType = defaultKvCacheType(),
  gpuLayers = process.env.ARISTO_GPU_LAYERS || '99',
  numThread = parseInt(process.env.ARISTO_NUM_THREAD, 10) || 0,
  chatParallel = process.env.ARISTO_LLAMA_PARALLEL || '1',
  chatCacheRam = process.env.ARISTO_LLAMA_CACHE_RAM || '4096',
  specType = process.env.ARISTO_LLAMA_SPEC_TYPE ?? 'draft-mtp,ngram-mod',
  specDraftNMax = process.env.ARISTO_LLAMA_SPEC_DRAFT_N_MAX || '3',
  specNgramMin = process.env.ARISTO_LLAMA_SPEC_NGRAM_MIN || '4',
  specNgramMax = process.env.ARISTO_LLAMA_SPEC_NGRAM_MAX || '24',
  disableMtp = /^(1|true|yes)$/i.test(String(process.env.ARISTO_DISABLE_MTP || '').trim()),
}) {
  const args = [
    '-m', chatModelPath,
    '--host', '127.0.0.1',
    '--port', String(chatPort),
    '-c', String(ctxSize),
    '-np', String(chatParallel),
    '--cache-ram', String(chatCacheRam),
    '--jinja',
    '-fa', 'on',
    '-ctk', kvType,
    '-ctv', kvType,
    '-ngl', String(gpuLayers),
    '--alias', modelAlias,
    '--no-webui',
  ]
  const specClean = String(specType || '').trim()
  if (!disableMtp && specClean && !/^(none|off)$/i.test(specClean)) {
    const specLow = specClean.toLowerCase()
    args.push('--spec-type', specClean)
    if (specLow.includes('draft')) {
      args.push('--spec-draft-n-max', String(specDraftNMax))
    }
    if (specLow.includes('ngram-mod')) {
      args.push('--spec-ngram-mod-n-min', String(specNgramMin), '--spec-ngram-mod-n-max', String(specNgramMax))
    }
  }
  if (numThread > 0) args.push('-t', String(numThread))
  return args
}

function startLlamaServers({
  llamaDir,
  modelsDir,
  agentPackagePath,
  chatPort = process.env.ARISTO_LLAMA_PORT || '11435',
  embedPort = process.env.ARISTO_LLAMA_EMBED_PORT || '11436',
  onLog = null,
}) {
  const binName = process.platform === 'win32' ? 'llama-server.exe' : 'llama-server'
  const bin = process.env.ARISTO_LLAMA_BIN || path.join(llamaDir, binName)
  const engineMode = String(process.env.ARISTO_ENGINE || '').trim().toLowerCase()

  let pkg = null
  try {
    pkg = loadPackage(agentPackagePath)
  } catch (err) {
    const msg = `[llama] FATAL: could not load agent package from ${agentPackagePath}: ${err.message}`
    console.error(msg)
    if (onLog) onLog('llama', msg + '\n')
    return { chatProc: null, embedProc: null, chatModelPath: null, embedModelPath: null, stop: () => {} }
  }

  const chatModelPath = resolveGgufModel({
    modelsDir,
    configuredFile: pkg.model?.file,
    hint: 'qwen3.8',
    excludeHint: 'bge-m3',
    envOverride: process.env.ARISTO_MODEL_PATH,
  })
  const embedModelPath = resolveGgufModel({
    modelsDir,
    configuredFile: pkg.embed_model?.file,
    hint: pkg.embed_model?.id || 'bge-m3',
    envOverride: process.env.ARISTO_EMBED_MODEL_PATH,
  })

  if (!fs.existsSync(bin)) {
    const msg = `[llama] FATAL: bundled runtime not found at ${bin} — cannot start llama-server.`
    console.error(msg)
    if (onLog) onLog('llama', msg + '\n')
    return { chatProc: null, embedProc: null, chatModelPath, embedModelPath, stop: () => {} }
  }

  const kvType = defaultKvCacheType()
  const numThread = parseInt(process.env.ARISTO_NUM_THREAD, 10) || 0
  const embedGpuLayers = process.env.ARISTO_EMBED_GPU_LAYERS || '0'
  const ctxSize = pkg.model?.context_length || 32768

  let chatProc = null
  if (engineMode === 'qwen4-lite') {
    console.log(`[llama-chat] skipped (ARISTO_ENGINE=qwen4-lite; external server expected on 127.0.0.1:${chatPort})`)
  } else if (chatModelPath) {
    const chatArgs = buildChatServerArgs({
      chatModelPath,
      chatPort,
      ctxSize,
      modelAlias: pkg.model?.id || 'qwen3.8-27b',
      kvType,
      numThread,
    })
    console.log(`[llama-chat] starting ${bin} with model ${chatModelPath} on 127.0.0.1:${chatPort}`)
    chatProc = spawnServer(bin, chatArgs, 'llama-chat', onLog)
  } else {
    const expected = pkg.model?.file || 'Qwen3.8-27B-UD-Q4_K_S.gguf'
    const msg = `[llama] FATAL: chat model GGUF not found in ${modelsDir} (expected ${expected}).`
    console.error(msg)
    if (onLog) onLog('llama', msg + '\n')
  }

  const disableEmbeddings = /^(1|true|yes)$/i.test(String(process.env.ARISTO_DISABLE_EMBEDDINGS || '').trim())

  let embedProc = null
  if (disableEmbeddings) {
    console.log('[llama-embed] disabled via ARISTO_DISABLE_EMBEDDINGS')
  } else if (embedModelPath) {
    const embedArgs = [
      '-m', embedModelPath,
      '--host', '127.0.0.1',
      '--port', String(embedPort),
      '--embedding',
      '-c', '2048',
      '-b', '2048',
      '-ub', '2048',
      '-ngl', String(embedGpuLayers),
      '--alias', pkg.embed_model?.id || 'bge-m3',
      '--no-webui',
    ]
    if (numThread > 0) embedArgs.push('-t', String(numThread))
    console.log(`[llama-embed] starting ${bin} with embedding model ${embedModelPath} on 127.0.0.1:${embedPort}`)
    embedProc = spawnServer(bin, embedArgs, 'llama-embed', onLog)
  } else {
    const expected = pkg.embed_model?.file || 'bge-m3-Q8_0.gguf'
    const msg = `[llama] WARNING: embedding model not found in ${modelsDir} (expected ${expected}); semantic search disabled.`
    console.warn(msg)
    if (onLog) onLog('llama', msg + '\n')
  }

  const stop = () => {
    if (chatProc) { try { chatProc.kill() } catch {} chatProc = null }
    if (embedProc) { try { embedProc.kill() } catch {} embedProc = null }
  }

  return { chatProc, embedProc, chatModelPath, embedModelPath, stop }
}

module.exports = { startLlamaServers, buildChatServerArgs, defaultKvCacheType }
