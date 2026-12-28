'use client'

import { useState, useEffect, useRef, useCallback } from 'react'
import { Cpu, ChevronDown, Check, RefreshCw, Layers, AlertCircle } from 'lucide-react'

const API = 'http://localhost:3001'

function formatBytes(n) {
  if (!n || n <= 0) return ''
  const gb = n / 1e9
  return gb >= 1 ? `${gb.toFixed(1)} GB` : `${Math.max(1, Math.round(n / 1e6))} MB`
}

export function ModelSelector({ disabled = false, activeModelId = null, ready = false, onModelSwitch }) {
  const [open, setOpen] = useState(false)
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(false)
  const [err, setErr] = useState(null)
  const boxRef = useRef(null)

  const loadModels = useCallback(async (rescan = false) => {
    setLoading(true)
    setErr(null)
    try {
      const r = await fetch(`${API}/models${rescan ? '?rescan=1' : ''}`)
      const json = await r.json()
      if (!r.ok) throw new Error(json?.error || `HTTP ${r.status}`)
      setData(json)
    } catch (e) {
      setErr(e?.message || 'לא ניתן לטעון רשימת מודלים')
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    loadModels(false)
  }, [loadModels, ready, activeModelId])

  useEffect(() => {
    if (!open) return
    const onDocClick = (e) => {
      if (boxRef.current && !boxRef.current.contains(e.target)) setOpen(false)
    }
    const onKey = (e) => { if (e.key === 'Escape') setOpen(false) }
    document.addEventListener('mousedown', onDocClick)
    document.addEventListener('keydown', onKey)
    return () => {
      document.removeEventListener('mousedown', onDocClick)
      document.removeEventListener('keydown', onKey)
    }
  }, [open])

  const selectModel = async (model) => {
    if (!model?.available) return
    if (model.id === currentId && ready) { setOpen(false); return }
    setErr(null)
    try {
      const r = await fetch(`${API}/models/select`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ id: model.id }),
      })
      const json = await r.json()
      if (!r.ok || json.error) throw new Error(json?.error || `HTTP ${r.status}`)
      setOpen(false)
      if (onModelSwitch) onModelSwitch(model)
    } catch (e) {
      setErr(e?.message || 'שגיאה בהחלפת מודל')
    }
  }

  const models = data?.models || []
  const currentId = data?.activeModelId || activeModelId
  const current = models.find((m) => m.id === currentId)
  const displayLabel = current?.label || data?.modelLabel || currentId || 'מודל'

  return (
    <div ref={boxRef} className="relative" dir="rtl">
      <button
        type="button"
        disabled={disabled}
        onClick={() => {
          const next = !open
          setOpen(next)
          if (next) loadModels(false)
        }}
        aria-label="בחירת מודל"
        aria-expanded={open}
        className="flex items-center gap-1.5 px-2.5 min-h-9 max-w-[230px] text-xs text-fg-muted rounded-md border border-border/70 bg-surface-1 hover:bg-surface-2 hover:text-fg transition-colors disabled:opacity-50 disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
      >
        <Cpu className="h-3.5 w-3.5 shrink-0" />
        <span className="truncate font-medium" dir="ltr">{displayLabel}</span>
        <span className={`h-1.5 w-1.5 rounded-full shrink-0 ${ready ? 'bg-emerald-500' : 'bg-amber-500 animate-pulse'}`} />
        <ChevronDown className={`h-3 w-3 shrink-0 transition-transform ${open ? 'rotate-180' : ''}`} />
      </button>

      {open && (
        <div
          className="absolute right-0 mt-1.5 w-80 rounded-lg border border-border bg-background shadow-xl z-50 overflow-hidden"
          role="menu"
        >
          <div className="flex items-center justify-between px-3 py-2 border-b border-border bg-surface-1">
            <span className="text-xs font-medium text-foreground">מודלים זמינים בתיקייה</span>
            <button
              type="button"
              onClick={() => loadModels(true)}
              disabled={loading}
              className="flex items-center gap-1 px-2 py-1 text-[11px] rounded hover:bg-surface-2 text-fg-muted hover:text-fg transition-colors disabled:opacity-50"
            >
              <RefreshCw className={`h-3 w-3 ${loading ? 'animate-spin' : ''}`} />
              רענן תיקייה
            </button>
          </div>

          {err && (
            <div className="flex items-start gap-2 px-3 py-2 text-[11px] text-destructive bg-destructive/10 border-b border-border">
              <AlertCircle className="h-3.5 w-3.5 shrink-0 mt-0.5" />
              <span dir="auto">{err}</span>
            </div>
          )}

          <div className="max-h-72 overflow-y-auto divide-y divide-border/50">
            {models.length === 0 ? (
              <div className="px-3 py-4 text-xs text-muted-foreground text-center">
                {loading ? 'סורק תיקיית מודלים…' : 'לא נמצאו מודלים ב-resources/models'}
              </div>
            ) : (
              models.map((m) => {
                const isActive = m.id === currentId
                const sizeText = formatBytes(m.totalBytes)
                const engineText = m.engine === 'qwen4-lite' ? 'Qwen4' : 'GGUF'
                return (
                  <button
                    key={m.id}
                    type="button"
                    disabled={!m.available}
                    onClick={() => selectModel(m)}
                    className={`w-full text-right px-3 py-2.5 flex flex-col gap-1 transition-colors ${
                      m.available ? 'hover:bg-surface-2 cursor-pointer' : 'opacity-60 cursor-not-allowed'
                    } ${isActive ? 'bg-surface-1' : ''}`}
                    role="menuitem"
                  >
                    <div className="flex items-center gap-2">
                      <span className="text-xs font-medium text-foreground truncate" dir="ltr">{m.label}</span>
                      <span className="px-1.5 py-0.5 text-[10px] rounded bg-surface-2 text-fg-muted shrink-0">
                        {engineText}
                      </span>
                      {sizeText && (
                        <span className="text-[10px] text-muted-foreground font-mono shrink-0" dir="ltr">
                          {sizeText}
                        </span>
                      )}
                      {isActive && <Check className="h-3.5 w-3.5 text-emerald-500 ms-auto shrink-0" />}
                    </div>

                    <div className="flex items-center gap-2 text-[10px] text-muted-foreground">
                      {m.sourceMode === 'split' ? (
                        <span className="flex items-center gap-1">
                          <Layers className="h-3 w-3" />
                          {m.assembled ? `מפורק להלבנה (${m.partCount} חלקים · הורכב)` : `מפורק להלבנה (${m.partCount} חלקים)`}
                        </span>
                      ) : (
                        <span>מוכן להרצה</span>
                      )}
                      {m.hasDflash2 && <span>· DFlash2</span>}
                      {m.supportsMtp && <span>· MTP</span>}
                    </div>

                    {!m.available && m.reason && (
                      <div className="text-[10px] text-destructive flex items-center gap-1">
                        <AlertCircle className="h-3 w-3 shrink-0" />
                        <span>{m.reason}</span>
                      </div>
                    )}
                  </button>
                )
              })
            )}
          </div>

          {data?.embed && (
            <div className="px-3 py-1.5 border-t border-border bg-surface-1 text-[10px] text-muted-foreground flex items-center justify-between">
              <span>חיפוש סמנטי: <span dir="ltr">{data.embed.id}</span></span>
              <span>{data.embed.sourceMode === 'split' ? 'מפורק' : 'מוכן'}</span>
            </div>
          )}
        </div>
      )}
    </div>
  )
}
