const path = require('path')
const { createModelManager } = require('./api/llama-launcher')

const LLAMA_DIR = path.join(__dirname, 'resources', 'llama')
const PYTHON_DIR = process.env.ARISTO_PYTHON_DIR || path.join(__dirname, 'resources', 'python')
const MODELS_PATH = process.env.ARISTO_MODELS_DIR || path.join(__dirname, 'resources', 'models')
const DOCS_PATH = process.env.DOCS_PATH || path.join(__dirname, 'resources', 'documents')
const AGENT_PKG = process.env.AGENT_PACKAGE || path.join(__dirname, 'packages', 'aristo-agent')
const QWEN4_ENGINE_DIR = process.env.ARISTO_QWEN4_ENGINE_DIR || path.join(__dirname, 'engines', 'qwen4-lite')
const DATA_DIR = process.env.ARISTO_DATA_DIR || path.join(__dirname, '.data')

// Run our OWN local chat (auto-detected from resources/models) and embedding (bge-m3) servers.
const LLAMA_PORT = process.env.ARISTO_LLAMA_PORT || '11435'
const LLAMA_EMBED_PORT = process.env.ARISTO_LLAMA_EMBED_PORT || '11436'

process.env.DOCS_PATH = DOCS_PATH
process.env.ARISTO_MODELS_DIR = MODELS_PATH
process.env.ARISTO_LLAMA_PORT = LLAMA_PORT
process.env.ARISTO_LLAMA_EMBED_PORT = LLAMA_EMBED_PORT
process.env.ARISTO_DATA_DIR = DATA_DIR
if (process.env.ARISTO_DISABLE_EMBEDDINGS) process.env.ARISTO_DISABLE_EMBEDDINGS = process.env.ARISTO_DISABLE_EMBEDDINGS

const isExternal = String(process.env.ARISTO_ENGINE || '').trim().toLowerCase() === 'external'
const modelManager = isExternal ? null : createModelManager({
  llamaDir: LLAMA_DIR,
  modelsDir: MODELS_PATH,
  agentPackagePath: AGENT_PKG,
  engineDir: QWEN4_ENGINE_DIR,
  pythonDir: PYTHON_DIR,
  dataDir: DATA_DIR,
  chatPort: LLAMA_PORT,
  embedPort: LLAMA_EMBED_PORT,
})

if (modelManager) {
  global.__aristoModelManager = modelManager
  // Non-blocking: API starts immediately so the UI shows live discovery / assembly progress.
  modelManager.startInitial()
}

require('./api/chat.js')

// Clean up on exit
process.on('SIGINT', () => { if (modelManager) modelManager.stop(); process.exit() })
process.on('SIGTERM', () => { if (modelManager) modelManager.stop(); process.exit() })
