// Unit tests for bundled Python runtime resolution and environment isolation
// for the qwen4-lite server launcher.

const assert = require('assert')
const fs = require('fs')
const os = require('os')
const path = require('path')
const { test } = require('node:test')

const { resolvePythonRuntime, resolvePythonBin, scanModelsCatalog } = require('./model-catalog')
const { buildQwen4Env, resolveQwen4Artifacts } = require('./llama-launcher')

function makeTmpDir(prefix = 'aristo-py-') {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix))
}

function touch(p) {
  fs.mkdirSync(path.dirname(p), { recursive: true })
  fs.writeFileSync(p, '')
  return p
}

test('resolvePythonRuntime prefers ARISTO_QWEN4_PYTHON env override over bundled Python', () => {
  const tmp = makeTmpDir()
  try {
    const pyDir = path.join(tmp, 'python')
    touch(path.join(pyDir, 'python.exe'))
    const res = resolvePythonRuntime({
      engineDir: path.join(tmp, 'engine'),
      pythonDir: pyDir,
      resourcesPath: null,
      repoRoot: tmp,
      env: { ARISTO_QWEN4_PYTHON: 'C:\\custom\\python.exe' },
      platform: 'win32',
    })
    assert.strictEqual(res.pythonBin, 'C:\\custom\\python.exe')
    assert.strictEqual(res.isBundled, false)
    assert.strictEqual(res.source, 'env')
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true })
  }
})

test('resolvePythonRuntime prefers bundled <resourcesPath>/python/python.exe over engine .venv on win32', () => {
  const tmp = makeTmpDir()
  try {
    const resPath = path.join(tmp, 'resources')
    const bundledPy = touch(path.join(resPath, 'python', 'python.exe'))
    const engDir = path.join(tmp, 'engine')
    touch(path.join(engDir, '.venv', 'Scripts', 'python.exe'))

    const res = resolvePythonRuntime({
      engineDir: engDir,
      resourcesPath: resPath,
      repoRoot: tmp,
      env: {},
      platform: 'win32',
    })
    assert.strictEqual(res.pythonBin, bundledPy)
    assert.strictEqual(res.isBundled, true)
    assert.strictEqual(res.source, 'bundled')
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true })
  }
})

test('resolvePythonRuntime resolves dev <repoRoot>/resources/python/python.exe when packaged resourcesPath absent', () => {
  const tmp = makeTmpDir()
  try {
    const devPy = touch(path.join(tmp, 'resources', 'python', 'python.exe'))
    const engDir = path.join(tmp, 'engine')
    touch(path.join(engDir, '.venv', 'Scripts', 'python.exe'))

    const res = resolvePythonRuntime({
      engineDir: engDir,
      resourcesPath: null,
      repoRoot: tmp,
      env: {},
      platform: 'win32',
    })
    assert.strictEqual(res.pythonBin, devPy)
    assert.strictEqual(res.isBundled, true)
    assert.strictEqual(res.source, 'bundled')
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true })
  }
})

test('resolvePythonRuntime falls back to engine .venv then system python/python3', () => {
  const tmp = makeTmpDir()
  try {
    const engDir = path.join(tmp, 'engine')
    const venvWin = touch(path.join(engDir, '.venv', 'Scripts', 'python.exe'))
    const venvRes = resolvePythonRuntime({
      engineDir: engDir,
      resourcesPath: null,
      repoRoot: tmp,
      env: {},
      platform: 'win32',
    })
    assert.strictEqual(venvRes.pythonBin, venvWin)
    assert.strictEqual(venvRes.isBundled, false)
    assert.strictEqual(venvRes.source, 'venv')

    const emptyEng = path.join(tmp, 'empty-engine')
    const sysWin = resolvePythonRuntime({
      engineDir: emptyEng,
      resourcesPath: null,
      repoRoot: tmp,
      env: {},
      platform: 'win32',
    })
    assert.strictEqual(sysWin.pythonBin, 'python')
    assert.strictEqual(sysWin.isBundled, false)
    assert.strictEqual(sysWin.source, 'system')

    const sysPosix = resolvePythonRuntime({
      engineDir: emptyEng,
      resourcesPath: null,
      repoRoot: tmp,
      env: {},
      platform: 'linux',
    })
    assert.strictEqual(sysPosix.pythonBin, 'python3')
    assert.strictEqual(sysPosix.isBundled, false)
    assert.strictEqual(sysPosix.source, 'system')
    assert.strictEqual(resolvePythonBin(emptyEng, {}, 'linux'), 'python3')
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true })
  }
})

test('buildQwen4Env isolates bundled Python (PYTHONNOUSERSITE, PYTHONUTF8, clears PYTHONHOME, discards host PYTHONPATH, prepends PATH and ARISTO_DLL_DIRS)', () => {
  const pyBin = path.join('/fake/resources/python', 'python.exe')
  const llamaDir = 'C:\\Aristo\\resources\\llama'
  const env = buildQwen4Env('/fake/qwen4-lite', {
    pythonBin: pyBin,
    isBundled: true,
    llamaDir,
    platform: 'win32',
    env: {
      PATH: 'C:\\Windows\\System32',
      PYTHONHOME: 'C:\\Python311',
      PYTHONPATH: 'C:\\host-other',
    },
  })
  assert.strictEqual(env.PYTHONNOUSERSITE, '1')
  assert.strictEqual(env.PYTHONUTF8, '1')
  assert.strictEqual(env.PYTHONUNBUFFERED, '1')
  assert.strictEqual(env.PYTHONHOME, undefined)
  assert.strictEqual(env.Q4_MMAP_TABLES, '0')
  assert.strictEqual(env.Q4_POPULATE_TABLES, '0')
  assert.strictEqual(env.PYTHONPATH, '/fake/qwen4-lite')
  assert.strictEqual(env.ARISTO_DLL_DIRS, llamaDir)
  assert.ok(env.PATH.startsWith(`${llamaDir};${path.dirname(pyBin)};`))
})

test('buildQwen4Env preserves host Python env and appends host PYTHONPATH when isBundled is false', () => {
  const env = buildQwen4Env('/fake/qwen4-lite', {
    pythonBin: 'python3',
    isBundled: false,
    platform: 'linux',
    env: {
      PYTHONHOME: '/usr/local',
      PYTHONPATH: '/host/lib',
    },
  })
  assert.strictEqual(env.PYTHONNOUSERSITE, undefined)
  assert.strictEqual(env.PYTHONUTF8, undefined)
  assert.strictEqual(env.PYTHONHOME, '/usr/local')
  assert.strictEqual(env.PYTHONPATH, '/fake/qwen4-lite:/host/lib')
})

test('scanModelsCatalog and resolveQwen4Artifacts propagate bundled pythonBin and pythonIsBundled', () => {
  const tmp = makeTmpDir()
  try {
    const modelsDir = path.join(tmp, 'models')
    const q4Dir = path.join(modelsDir, 'qwen4')
    const pyDir = path.join(tmp, 'python')
    const engDir = path.join(tmp, 'engine')
    const bundledPy = touch(path.join(pyDir, 'python.exe'))
    touch(path.join(q4Dir, 'tiles-v1-lite-20g.q4w'))
    touch(path.join(q4Dir, 'tiles-v1.q4t'))
    touch(path.join(q4Dir, 'q4gpu.dll'))

    const cat = scanModelsCatalog({
      modelsDir,
      engineDir: engDir,
      pythonDir: pyDir,
      resourcesPath: null,
      env: {},
      platform: 'win32',
    })
    assert.strictEqual(cat.models.length, 1)
    assert.strictEqual(cat.models[0].pythonBin, bundledPy)
    assert.strictEqual(cat.models[0].pythonIsBundled, true)

    const art = resolveQwen4Artifacts({
      modelsDir,
      engineDir: engDir,
      pythonDir: pyDir,
      resourcesPath: null,
      pkg: { model: { weights: 'tiles-v1-lite-20g.q4w', tables: 'tiles-v1.q4t' } },
      env: {},
      platform: 'win32',
    })
    assert.strictEqual(art.pythonBin, bundledPy)
    assert.strictEqual(art.pythonIsBundled, true)
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true })
  }
})
