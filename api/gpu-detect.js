// Detect a dedicated NVIDIA GPU and its VRAM at startup, so the app can pick the
// agent package's GPU model (see `gpu_model` in packages/aristo-agent/package.json)
// on machines that have one. Uses nvidia-smi, which ships with the NVIDIA driver.
// Any failure (no NVIDIA GPU, no driver, timeout) means "no GPU": the caller
// keeps the CPU default, so detection can never block or break startup.
const { execFile } = require('child_process')
const fs = require('fs')
const path = require('path')

function nvidiaSmiCandidates() {
  if (process.platform !== 'win32') return ['nvidia-smi']
  const sys = process.env.SystemRoot || 'C:\\Windows'
  const pf = process.env.ProgramFiles || 'C:\\Program Files'
  return [
    path.join(sys, 'System32', 'nvidia-smi.exe'),
    path.join(pf, 'NVIDIA Corporation', 'NVSMI', 'nvidia-smi.exe'),
    'nvidia-smi',
  ].filter(p => p === 'nvidia-smi' || fs.existsSync(p))
}

function runSmi(bin) {
  return new Promise(resolve => {
    execFile(bin, ['--query-gpu=name,memory.total', '--format=csv,noheader,nounits'],
      { timeout: 5000, windowsHide: true },
      (err, stdout) => resolve(err ? null : stdout))
  })
}

// Returns { name, vramGB } for the GPU with the most VRAM, or null if none.
async function detectGpu() {
  for (const bin of nvidiaSmiCandidates()) {
    const out = await runSmi(bin)
    if (!out) continue
    const gpus = out.trim().split(/\r?\n/).map(line => {
      const i = line.lastIndexOf(',')
      const mib = parseFloat(line.slice(i + 1))
      return { name: line.slice(0, i).trim(), vramGB: mib / 1024 }
    }).filter(g => g.vramGB > 0)
    if (gpus.length) return gpus.sort((a, b) => b.vramGB - a.vramGB)[0]
  }
  return null
}

module.exports = { detectGpu }
