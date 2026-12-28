const path = require('path')
const { startLlamaServers } = require('./api/llama-launcher')

const LLAMA_DIR = path.join(__dirname, 'resources', 'llama')
const MODELS_PATH = process.env.ARISTO_MODELS_DIR || path.join(__dirname, 'resources', 'models')
const DOCS_PATH = process.env.DOCS_PATH || path.join(__dirname, 'resources', 'documents')
const AGENT_PKG = process.env.AGENT_PACKAGE || path.join(__dirname, 'packages', 'aristo-agent')
const QWEN4_ENGINE_DIR = process.env.ARISTO_QWEN4_ENGINE_DIR || path.join(__dirname, 'engines', 'qwen4-lite')

// Run our OWN local chat (qwen4-lite by default) and embedding (bge-m3) servers on private localhost ports.
const LLAMA_PORT = process.env.ARISTO_LLAMA_PORT || '11435'
const LLAMA_EMBED_PORT = process.env.ARISTO_LLAMA_EMBED_PORT || '11436'

const llamaServers = startLlamaServers({
  llamaDir: LLAMA_DIR,
  modelsDir: MODELS_PATH,
  agentPackagePath: AGENT_PKG,
  engineDir: QWEN4_ENGINE_DIR,
  chatPort: LLAMA_PORT,
  embedPort: LLAMA_EMBED_PORT,
})

// Start API server (pinned to our private llama-server ports)
process.env.DOCS_PATH = DOCS_PATH
process.env.ARISTO_MODELS_DIR = MODELS_PATH
process.env.ARISTO_LLAMA_PORT = LLAMA_PORT
process.env.ARISTO_LLAMA_EMBED_PORT = LLAMA_EMBED_PORT
if (llamaServers.chatModelPath) process.env.ARISTO_MODEL_PATH = llamaServers.chatModelPath
if (llamaServers.embedModelPath) process.env.ARISTO_EMBED_MODEL_PATH = llamaServers.embedModelPath
process.env.ARISTO_DATA_DIR = process.env.ARISTO_DATA_DIR || path.join(__dirname, '.data')
if (process.env.ARISTO_DISABLE_EMBEDDINGS) process.env.ARISTO_DISABLE_EMBEDDINGS = process.env.ARISTO_DISABLE_EMBEDDINGS
require('./api/chat.js')

// Clean up on exit
process.on('SIGINT', () => { llamaServers.stop(); process.exit() })
process.on('SIGTERM', () => { llamaServers.stop(); process.exit() })
