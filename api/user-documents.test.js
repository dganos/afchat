// Unit tests for moving the user's documents out of the install folder.

const assert = require('assert')
const fs = require('fs')
const os = require('os')
const path = require('path')
const { test } = require('node:test')

const { importUserDocuments } = require('./user-documents')

function setup() {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'aristo-docs-'))
  const installDir = path.join(root, 'Programs', 'Aristo')
  const resourcesDir = path.join(installDir, 'resources')
  const docsDir = path.join(root, 'Roaming', 'aristo', 'documents')
  fs.mkdirSync(resourcesDir, { recursive: true })
  return { root, installDir, resourcesDir, docsDir, run: () => importUserDocuments({ installDir, resourcesDir, docsDir }) }
}

function write(file, text, mtime) {
  fs.mkdirSync(path.dirname(file), { recursive: true })
  fs.writeFileSync(file, text)
  if (mtime) fs.utimesSync(file, mtime, mtime)
}

const read = (...p) => fs.readFileSync(path.join(...p), 'utf-8')

test('imports documents from the install folder, with subfolders and modification times', () => {
  const s = setup()
  const when = new Date('2026-01-02T03:04:05Z')
  write(path.join(s.resourcesDir, 'documents', 'נהלים', 'נוהל 1.md'), 'שלום', when)
  write(path.join(s.resourcesDir, 'documents', 'a.txt'), 'a')
  assert.deepStrictEqual(s.run(), { imported: 2, failed: 0 })
  assert.strictEqual(read(s.docsDir, 'נהלים', 'נוהל 1.md'), 'שלום')
  assert.strictEqual(fs.statSync(path.join(s.docsDir, 'נהלים', 'נוהל 1.md')).mtimeMs, when.getTime())
  assert.ok(!fs.existsSync(path.join(s.resourcesDir, 'documents')))
  assert.deepStrictEqual(s.run(), { imported: 0, failed: 0 })
})

test('imports what the installer set aside, with the search index, and removes the folder', () => {
  const s = setup()
  const aside = `${s.installDir}.documents-1`
  write(path.join(aside, 'documents', 'a.txt'), 'a')
  write(path.join(aside, '.embed_cache_x.json'), 'index')
  assert.strictEqual(s.run().imported, 1)
  assert.strictEqual(read(s.docsDir, 'a.txt'), 'a')
  assert.strictEqual(read(path.dirname(s.docsDir), '.embed_cache_x.json'), 'index')
  assert.ok(!fs.existsSync(aside))
})

test('finds the set-aside folder of an old version that was installed somewhere else', () => {
  const s = setup()
  const oldDir = path.join(s.root, 'OtherDrive', 'Aristo')
  write(path.join(`${oldDir}.documents-2`, 'documents', 'a.txt'), 'a')
  fs.writeFileSync(path.join(s.resourcesDir, 'previous-install.txt'), `\uFEFF${oldDir}\r\n\r\n`, 'utf16le')
  assert.strictEqual(s.run().imported, 1)
  assert.strictEqual(read(s.docsDir, 'a.txt'), 'a')
})

test('never overwrites: same content is dropped, different content gets a new name', () => {
  const s = setup()
  write(path.join(s.docsDir, 'same.txt'), 'same')
  write(path.join(s.docsDir, 'report.txt'), 'new')
  write(path.join(s.resourcesDir, 'documents', 'same.txt'), 'same')
  write(path.join(s.resourcesDir, 'documents', 'report.txt'), 'old')
  assert.strictEqual(s.run().imported, 1)
  assert.deepStrictEqual(fs.readdirSync(s.docsDir).sort(), ['report (2).txt', 'report.txt', 'same.txt'])
  assert.strictEqual(read(s.docsDir, 'report.txt'), 'new')
  assert.strictEqual(read(s.docsDir, 'report (2).txt'), 'old')
})

test('a folder that only looks like a set-aside folder is left alone', () => {
  const s = setup()
  write(path.join(`${s.installDir}.documents-backup`, 'documents', 'a.txt'), 'a')
  assert.strictEqual(s.run().imported, 0)
  assert.ok(fs.existsSync(path.join(`${s.installDir}.documents-backup`, 'documents', 'a.txt')))
})

test('a source that cannot be removed is copied once and does not come back after a delete', (t) => {
  const s = setup()
  const src = path.join(s.resourcesDir, 'documents', 'a.txt')
  write(src, 'a')
  const deny = (p) => { if (String(p).startsWith(s.resourcesDir)) throw Object.assign(new Error('denied'), { code: 'EPERM' }) }
  const { renameSync, unlinkSync } = fs
  t.mock.method(fs, 'renameSync', (a, b) => { deny(a); return renameSync(a, b) })
  t.mock.method(fs, 'unlinkSync', (p) => { deny(p); return unlinkSync(p) })
  assert.strictEqual(s.run().imported, 1)
  assert.strictEqual(read(s.docsDir, 'a.txt'), 'a')
  fs.rmSync(path.join(s.docsDir, 'a.txt'))
  assert.strictEqual(s.run().imported, 0)
  assert.ok(!fs.existsSync(path.join(s.docsDir, 'a.txt')))
})
