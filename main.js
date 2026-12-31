const { app, BrowserWindow } = require('electron')
const path = require('path')
const fs = require('fs')
const { createModelManager } = require('./api/llama-launcher')
const { importUserDocuments } = require('./api/user-documents')

let llamaServers = null
let mainWindow = null
const earlyLogs = []

// The app runs its OWN bundled llama-server processes on private localhost ports
// and serves models only from resources/models (GGUF files).
const LLAMA_PORT = process.env.ARISTO_LLAMA_PORT || '11435'
const LLAMA_EMBED_PORT = process.env.ARISTO_LLAMA_EMBED_PORT || '11436'

function sendLog(source, text) {
  if (mainWindow && !mainWindow.isDestroyed()) {
    mainWindow.webContents.send('log', source, text)
  } else {
    earlyLogs.push({ source, text })
  }
}

function getResourcePath(subpath) {
  return app.isPackaged
    ? path.join(process.resourcesPath, subpath)
    : path.join(__dirname, 'resources', subpath)
}

async function waitForPort(url, retries = 40, intervalMs = 500) {
  for (let i = 0; i < retries; i++) {
    try {
      await fetch(url)
      return true
    } catch {
      await new Promise(r => setTimeout(r, intervalMs))
    }
  }
  throw new Error(`Service not ready: ${url}`)
}

app.whenReady().then(async () => {
  const modelsDir = process.env.ARISTO_MODELS_DIR || getResourcePath('models')
  const llamaDir = getResourcePath('llama')
  const pythonDir = process.env.ARISTO_PYTHON_DIR || getResourcePath('python')
  const engineDir = process.env.ARISTO_QWEN4_ENGINE_DIR || (
    app.isPackaged ? getResourcePath('qwen4-lite') : path.join(__dirname, 'engines', 'qwen4-lite')
  )
  const agentPkg = process.env.AGENT_PACKAGE || path.join(__dirname, 'packages', 'aristo-agent')

  // Writable dir for user edits (e.g. the system-prompt override, selected model,
  // and reassembled split-model cache) — userData is writable in both dev and packaged builds.
  const dataDir = process.env.ARISTO_DATA_DIR || app.getPath('userData')
  process.env.ARISTO_DATA_DIR = dataDir

  // Pass paths + private server ports to the API server via env.
  // The user's documents live in the data folder: an update deletes the install folder.
  // The installer ships NO documents, so create the folder on first launch.
  process.env.DOCS_PATH = app.isPackaged ? path.join(dataDir, 'documents') : getResourcePath('documents')
  try { fs.mkdirSync(process.env.DOCS_PATH, { recursive: true }) } catch {}
  if (app.isPackaged) {
    try {
      importUserDocuments({
        docsDir: process.env.DOCS_PATH,
        installDir: path.dirname(process.execPath),
        resourcesDir: process.resourcesPath,
        log: (msg) => sendLog('api', `[documents] ${msg}\n`),
      })
    } catch (err) {
      sendLog('api', `[documents] import failed: ${err.message}\n`)
    }
  }
  process.env.ARISTO_MODELS_DIR = modelsDir
  process.env.ARISTO_LLAMA_PORT = LLAMA_PORT
  process.env.ARISTO_LLAMA_EMBED_PORT = LLAMA_EMBED_PORT

  llamaServers = createModelManager({
    llamaDir,
    modelsDir,
    agentPackagePath: agentPkg,
    engineDir,
    pythonDir,
    dataDir,
    chatPort: LLAMA_PORT,
    embedPort: LLAMA_EMBED_PORT,
    onLog: sendLog,
  })
  global.__aristoModelManager = llamaServers
  // Non-blocking: window + API open right away showing live discovery / assembly progress.
  llamaServers.startInitial()

  // Intercept console to capture API logs
  const origLog = console.log
  const origError = console.error
  console.log = (...args) => {
    origLog(...args)
    const text = args.map(a => typeof a === 'string' ? a : JSON.stringify(a)).join(' ')
    if (text.startsWith('[api]')) sendLog('api', text)
  }
  console.error = (...args) => {
    origError(...args)
    const text = args.map(a => typeof a === 'string' ? a : JSON.stringify(a)).join(' ')
    if (text.startsWith('[api]')) sendLog('api', text)
  }

  // Start API server
  require('./api/chat.js')

  const isDev = !app.isPackaged

  // Wait for API server (and in dev, Next dev server). Don't block opening the
  // window on llama-server model loading — the UI shows a boot loader while
  // polling /ready until qwen4-35b-a3b finishes loading into memory.
  const waits = [
    waitForPort('http://localhost:3001/health'),
  ]
  if (isDev) waits.push(waitForPort('http://localhost:3000'))
  try {
    await Promise.all(waits)
  } catch (err) {
    console.error('[main] backend not ready, opening window anyway:', err.message)
  }

  mainWindow = new BrowserWindow({
    width: 1000,
    height: 800,
    webPreferences: {
      nodeIntegration: false,
      contextIsolation: true,
      webSecurity: false,  // Required: allows renderer to call localhost APIs
      preload: path.join(__dirname, 'preload.js')
    }
  })

  if (isDev) {
    // Live next-dev server — HMR works, no rebuild needed for UI edits.
    mainWindow.loadURL('http://localhost:3000')
    mainWindow.webContents.openDevTools({ mode: 'detach' })
  } else {
    // Packaged build serves the static export.
    mainWindow.loadFile(path.join(__dirname, 'out/index.html'))
  }

  // The Learning window: the chat page calls window.open('?view=learning'). Open it
  // as one dedicated window (focus it if already open) with the same web prefs.
  let learningWindow = null
  mainWindow.webContents.setWindowOpenHandler(({ url }) => {
    if (!url.includes('view=learning')) return { action: 'allow' }
    if (learningWindow && !learningWindow.isDestroyed()) {
      learningWindow.focus()
      return { action: 'deny' }
    }
    learningWindow = new BrowserWindow({
      width: 1200,
      height: 860,
      title: 'Aristo — למידה',
      webPreferences: { nodeIntegration: false, contextIsolation: true, webSecurity: false },
    })
    learningWindow.loadURL(url)
    learningWindow.on('closed', () => { learningWindow = null })
    return { action: 'deny' }
  })

  // Flush early logs once page is ready
  mainWindow.webContents.on('did-finish-load', () => {
    earlyLogs.forEach(({ source, text }) => {
      mainWindow.webContents.send('log', source, text)
    })
    earlyLogs.length = 0
  })
})

app.on('before-quit', () => {
  if (llamaServers) llamaServers.stop()
})
