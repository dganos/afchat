// Agent packages: the single source of truth for an agent's inference behaviour —
// MODEL + RUNTIME + TOOL CONTRACTS (name/description/JSON-schema) + SYSTEM PROMPT.
// The SAME package folder is loaded by afchat_lab (Python) and by this app; neither
// holds the prompt, tool descriptions, or runtime knobs internally.
//
//   packages/aristo-agent/package.json     — model, runtime, tools[{name,description,parameters}]
//   packages/aristo-agent/system_prompt.md — the system prompt text
//
// loadPackage() returns the package object with `.system_prompt` and a
// `.toolAllowlist` convenience.

const fs = require('fs')
const path = require('path')

function loadPackage(pkgPath) {
  const jsonPath = fs.statSync(pkgPath).isDirectory() ? path.join(pkgPath, 'package.json') : pkgPath
  const dir = path.dirname(jsonPath)
  const pkg = JSON.parse(fs.readFileSync(jsonPath, 'utf-8'))
  for (const key of ['name', 'model', 'tools', 'system_prompt_file']) {
    if (!pkg[key]) throw new Error(`agent package ${jsonPath} missing required key: ${key}`)
  }
  pkg.system_prompt = fs.readFileSync(path.join(dir, pkg.system_prompt_file), 'utf-8').trim()
  pkg.runtime = pkg.runtime || {}
  pkg.toolAllowlist = pkg.tools.map(t => t.name)
  // Classic-RAG mode block (optional): resolve its prompt file like the main one.
  if (pkg.rag && pkg.rag.system_prompt_file) {
    pkg.rag.system_prompt = fs.readFileSync(path.join(dir, pkg.rag.system_prompt_file), 'utf-8').trim()
  }
  return pkg
}

// Resolve a GGUF file path inside modelsDir for llama-server:
//   1. Explicit envOverride (e.g. ARISTO_MODEL_PATH / ARISTO_EMBED_MODEL_PATH)
//   2. Exact configured filename (pkg.model.file / pkg.embed_model.file)
//   3. Case-insensitive fallback scan of *.gguf in modelsDir matching hint
//      (handles shard 00001-of-NNNNN and quantization suffix variants; skips mmproj).
function resolveGgufModel({ modelsDir, configuredFile, hint, excludeHint, envOverride }) {
  if (envOverride) {
    return fs.existsSync(envOverride) ? envOverride : null
  }
  if (!modelsDir || !fs.existsSync(modelsDir)) return null
  if (configuredFile) {
    const exact = path.join(modelsDir, configuredFile)
    if (fs.existsSync(exact)) return exact
  }
  let entries
  try {
    entries = fs.readdirSync(modelsDir, { withFileTypes: true })
  } catch {
    return null
  }
  const ggufs = entries
    .filter(e => e.isFile() && e.name.toLowerCase().endsWith('.gguf'))
    .map(e => e.name)
    .filter(n => {
      const lc = n.toLowerCase()
      if (lc.includes('mmproj')) return false
      // For multi-shard GGUF files, llama-server takes only shard 00001-of-NNNNN
      const shard = lc.match(/-(\d{5})-of-\d{5}\.gguf$/)
      if (shard && shard[1] !== '00001') return false
      return true
    })
    .sort()

  const hintLc = (hint || '').toLowerCase()
  const excludeLc = (excludeHint || '').toLowerCase()
  const match = ggufs.find(n => {
    const lc = n.toLowerCase()
    if (excludeLc && lc.includes(excludeLc)) return false
    return !hintLc || lc.includes(hintLc)
  })
  return match ? path.join(modelsDir, match) : null
}

// Compute total byte size of a GGUF model (including all shards if split).
function ggufTotalSize(modelPath) {
  if (!modelPath || !fs.existsSync(modelPath)) return 0
  try {
    const dir = path.dirname(modelPath)
    const base = path.basename(modelPath)
    const shard = base.match(/^(.*)-\d{5}-of-(\d{5})\.gguf$/i)
    if (shard) {
      const prefix = shard[1].toLowerCase() + '-'
      return fs.readdirSync(dir)
        .filter(n => n.toLowerCase().startsWith(prefix) && n.toLowerCase().endsWith('.gguf'))
        .reduce((sum, n) => sum + fs.statSync(path.join(dir, n)).size, 0)
    }
    return fs.statSync(modelPath).size
  } catch {
    return 0
  }
}

module.exports = { loadPackage, resolveGgufModel, ggufTotalSize }
