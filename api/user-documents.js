// Moves the user's documents out of the install folder.
//
// Up to 1.2.2 the documents lived in <install>/resources/documents, which the Windows
// uninstaller deletes on every update. They now live in the app's data folder, which an
// update never touches. On start the app collects documents from the old places:
//   - <install>/resources/documents   (also anything the user drops there by hand)
//   - <install>.documents-N/documents (set aside by the installer before it removes the old version)
// Nothing is overwritten: a different file with the same name is kept under a new name.

const fs = require('fs')
const path = require('path')

const INDEX_RE = /^\.embed_cache_/i

function listFiles(dir, rel = '') {
  let entries
  try { entries = fs.readdirSync(path.join(dir, rel), { withFileTypes: true }) } catch { return [] }
  return entries.flatMap((e) => {
    const r = path.join(rel, e.name)
    if (e.isDirectory()) return listFiles(dir, r)
    return e.isFile() ? [r] : []
  })
}

function sameContent(a, b) {
  return fs.statSync(a).size === fs.statSync(b).size && fs.readFileSync(a).equals(fs.readFileSync(b))
}

function freeName(file) {
  const { dir, name, ext } = path.parse(file)
  for (let n = 2; ; n++) {
    const candidate = path.join(dir, `${name} (${n})${ext}`)
    if (!fs.existsSync(candidate)) return candidate
  }
}

// Returns true when the source is gone, false when it could only be copied.
function moveFile(src, dst) {
  fs.mkdirSync(path.dirname(dst), { recursive: true })
  try {
    fs.renameSync(src, dst)
    return true
  } catch { /* another drive, or a folder the user may only read: copy instead */ }
  const tmp = `${dst}.importing`
  const st = fs.statSync(src)
  fs.copyFileSync(src, tmp)
  fs.utimesSync(tmp, st.atime, st.mtime) // the index is tied to size + modification time
  fs.renameSync(tmp, dst)
  try { fs.unlinkSync(src); return true } catch { return false }
}

function removeEmptyDirs(dir) {
  let entries
  try { entries = fs.readdirSync(dir, { withFileTypes: true }) } catch { return }
  for (const e of entries) if (e.isDirectory()) removeEmptyDirs(path.join(dir, e.name))
  try { fs.rmdirSync(dir) } catch { /* not empty, or not ours to delete */ }
}

function setAsideDirs(installDir) {
  const prefix = `${path.basename(installDir)}.documents-`.toLowerCase()
  const parent = path.dirname(installDir)
  let names
  try { names = fs.readdirSync(parent) } catch { return [] }
  return names
    .filter((n) => n.toLowerCase().startsWith(prefix) && /^\d+$/.test(n.slice(prefix.length)))
    .map((n) => path.join(parent, n))
}

// Written by the installer (UTF-16) when the new version goes to another folder than the old one.
function previousInstallDirs(resourcesDir) {
  try {
    return fs.readFileSync(path.join(resourcesDir, 'previous-install.txt'), 'utf16le')
      .replace(/^\uFEFF/, '').split(/\r?\n/).map((s) => s.trim()).filter(Boolean)
  } catch { return [] }
}

function importUserDocuments({ docsDir, installDir, resourcesDir, log = () => {} }) {
  const result = { imported: 0, failed: 0 }
  fs.mkdirSync(docsDir, { recursive: true })

  // Files we could copy but not remove, so that a document the user deletes later does not come back.
  const recordFile = path.join(path.dirname(docsDir), 'imported-documents.json')
  let copied = {}
  try { copied = JSON.parse(fs.readFileSync(recordFile, 'utf-8')) } catch { /* first run */ }
  let copiedChanged = false

  const aside = [installDir, ...previousInstallDirs(resourcesDir)].flatMap(setAsideDirs)
  const sources = [...new Set([...aside, resourcesDir])]
  for (const source of sources) {
    const from = path.join(source, 'documents')
    if (path.resolve(from) === path.resolve(docsDir)) continue
    for (const rel of listFiles(from)) {
      const src = path.join(from, rel)
      try {
        const st = fs.statSync(src)
        const stamp = `${st.size}:${Math.trunc(st.mtimeMs)}`
        if (copied[src] === stamp) continue
        let dst = path.join(docsDir, rel)
        let gone
        if (fs.existsSync(dst) && sameContent(src, dst)) {
          try { fs.unlinkSync(src); gone = true } catch { gone = false }
        } else {
          if (fs.existsSync(dst)) dst = freeName(dst)
          gone = moveFile(src, dst)
          result.imported++
        }
        if (!gone) { copied[src] = stamp; copiedChanged = true }
      } catch (err) {
        result.failed++
        log(`could not import document ${rel}: ${err.message}`)
      }
    }
    // The search index sits next to the documents folder. Keep it, so it need not be rebuilt.
    let siblings = []
    try { siblings = fs.readdirSync(source) } catch { /* no such folder */ }
    for (const name of siblings.filter((n) => INDEX_RE.test(n))) {
      const dst = path.join(path.dirname(docsDir), name)
      try {
        if (!fs.existsSync(dst)) moveFile(path.join(source, name), dst)
        else if (aside.includes(source)) fs.unlinkSync(path.join(source, name))
      } catch (err) { log(`could not import index file ${name}: ${err.message}`) }
    }
    removeEmptyDirs(aside.includes(source) ? source : from)
  }

  if (copiedChanged) fs.writeFileSync(recordFile, JSON.stringify(copied, null, 2) + '\n', 'utf-8')
  if (result.imported || result.failed) log(`documents imported: ${result.imported}, failed: ${result.failed}`)
  return result
}

module.exports = { importUserDocuments }
