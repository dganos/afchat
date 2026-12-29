// Unit tests for flat GitHub Release halbana asset auto-organization in api/model-catalog.js.

const assert = require('assert')
const fs = require('fs')
const os = require('os')
const path = require('path')
const { test } = require('node:test')

const { organizeFlatHalbanaFiles, scanModelsCatalog } = require('./model-catalog')

function makeTmpDir(prefix = 'aristo-hr-') {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix))
}

test('organizeFlatHalbanaFiles moves prefixed files into <model>/<batch>/<filename> and ignores unrelated files', () => {
  const tmp = makeTmpDir()
  try {
    fs.writeFileSync(path.join(tmp, 'qwen4__batch_01__tiles-v1-lite-20g.q4w.part00'), 'W0')
    fs.writeFileSync(path.join(tmp, 'qwen3.8__batch_02__bge-m3-Q8_0.gguf'), 'BGE')
    fs.writeFileSync(path.join(tmp, 'gemma4__batch_01__gemma-4-E4B-it-Q4_K_M.gguf.part00'), 'G0')
    fs.writeFileSync(path.join(tmp, 'README-ALL-MODELS.txt'), 'readme')
    fs.writeFileSync(path.join(tmp, 'unknown__batch_01__foo.bin'), 'ignored')
    fs.writeFileSync(path.join(tmp, 'qwen4__notabatch__bar.bin'), 'ignored2')

    const res = organizeFlatHalbanaFiles(tmp)
    assert.strictEqual(res.moved, 3)
    assert.strictEqual(res.skipped, 0)

    assert.strictEqual(fs.readFileSync(path.join(tmp, 'qwen4', 'batch_01', 'tiles-v1-lite-20g.q4w.part00'), 'utf8'), 'W0')
    assert.strictEqual(fs.readFileSync(path.join(tmp, 'qwen3.8', 'batch_02', 'bge-m3-Q8_0.gguf'), 'utf8'), 'BGE')
    assert.strictEqual(fs.readFileSync(path.join(tmp, 'gemma4', 'batch_01', 'gemma-4-E4B-it-Q4_K_M.gguf.part00'), 'utf8'), 'G0')
    assert.strictEqual(fs.existsSync(path.join(tmp, 'qwen4__batch_01__tiles-v1-lite-20g.q4w.part00')), false)

    // Unrelated files untouched
    assert.strictEqual(fs.readFileSync(path.join(tmp, 'README-ALL-MODELS.txt'), 'utf8'), 'readme')
    assert.strictEqual(fs.existsSync(path.join(tmp, 'unknown__batch_01__foo.bin')), true)
    assert.strictEqual(fs.existsSync(path.join(tmp, 'qwen4__notabatch__bar.bin')), true)
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true })
  }
})

test('organizeFlatHalbanaFiles is idempotent when destination already exists with matching size', () => {
  const tmp = makeTmpDir()
  try {
    const dstDir = path.join(tmp, 'qwen4', 'batch_01')
    fs.mkdirSync(dstDir, { recursive: true })
    fs.writeFileSync(path.join(dstDir, 'tiles-v1.q4t.part00'), 'SAME')
    fs.writeFileSync(path.join(tmp, 'qwen4__batch_01__tiles-v1.q4t.part00'), 'SAME')

    const res1 = organizeFlatHalbanaFiles(tmp)
    assert.strictEqual(res1.moved, 0)
    assert.strictEqual(res1.skipped, 1)

    // Different size should overwrite
    fs.writeFileSync(path.join(tmp, 'qwen4__batch_01__tiles-v1.q4t.part00'), 'UPDATED_LONGER')
    const res2 = organizeFlatHalbanaFiles(tmp)
    assert.strictEqual(res2.moved, 1)
    assert.strictEqual(res2.skipped, 0)
    assert.strictEqual(fs.readFileSync(path.join(dstDir, 'tiles-v1.q4t.part00'), 'utf8'), 'UPDATED_LONGER')
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true })
  }
})

test('scanModelsCatalog auto-organizes flat halbana files dropped directly into modelsDir', () => {
  const tmp = makeTmpDir()
  try {
    const modelsDir = path.join(tmp, 'models')
    const engDir = path.join(tmp, 'engine')
    fs.mkdirSync(modelsDir, { recursive: true })
    fs.mkdirSync(engDir, { recursive: true })

    fs.writeFileSync(path.join(modelsDir, 'qwen4__batch_01__tiles-v1-lite-20g.q4w.part00'), 'WEIGHTS_0')
    fs.writeFileSync(path.join(modelsDir, 'qwen4__batch_02__tiles-v1.q4t.part00'), 'TABLES_0')
    fs.writeFileSync(path.join(modelsDir, 'qwen4__batch_02__q4gpu.dll'), 'FAKE_DLL')
    fs.writeFileSync(path.join(modelsDir, 'qwen4__batch_02__bge-m3-Q8_0.gguf'), 'FAKE_BGE')

    const cat = scanModelsCatalog({
      modelsDir,
      engineDir: engDir,
      platform: 'win32',
    })
    assert.strictEqual(cat.models.length, 1)
    assert.strictEqual(cat.models[0].id, 'qwen4-35b-a3b')
    assert.strictEqual(cat.models[0].sourceMode, 'split')
    assert.strictEqual(cat.models[0].available, true)
    assert.ok(cat.embed)
    assert.strictEqual(cat.embed.id, 'bge-m3')
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true })
  }
})
