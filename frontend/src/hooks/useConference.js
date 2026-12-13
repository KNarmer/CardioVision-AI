// Live case conference: shares notes, patches, pointers and (optionally) the camera
// with everyone who opens the same link. See backend/app/api/routes_conference.py.
import { useCallback, useEffect, useRef } from 'react'
import { wsUrl } from '../api'
import { useStore } from '../store'

export function useConference(roomId, caseId, myName) {
  const wsRef = useRef(null)
  const applyingRemote = useRef(false)

  const send = useCallback((msg) => {
    const ws = wsRef.current
    if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(msg))
  }, [])

  useEffect(() => {
    if (!roomId) return
    const ws = new WebSocket(wsUrl(`/ws/rooms/${encodeURIComponent(roomId)}?case_id=${encodeURIComponent(caseId || '')}`))
    wsRef.current = ws
    const st = useStore.getState
    ws.onopen = () => send({ type: 'hello', name: myName, color: pickColor(myName) })
    ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data)
      switch (msg.type) {
        case 'state':
          st().set({ me: msg.you, annotations: msg.annotations || [] })
          if (msg.patches?.length) { applyingRemote.current = true; st().set({ patches: msg.patches }) }
          if (msg.camera) st().set({ remoteCamera: msg.camera })
          break
        case 'presence':
          st().set({ participants: msg.participants })
          break
        case 'camera':
          st().set({ remoteCamera: { position: msg.position, target: msg.target } })
          break
        case 'pointer':
          st().set({ remotePointers: { ...st().remotePointers, [msg.from]: msg.point } })
          break
        case 'annotation':
          st().set({ annotations: [...st().annotations.filter((a) => a.id !== msg.id), msg] })
          break
        case 'annotation_remove':
          st().set({ annotations: st().annotations.filter((a) => a.id !== msg.id) })
          break
        case 'patches':
          applyingRemote.current = true
          st().set({ patches: msg.patches })
          break
        default:
      }
    }
    ws.onclose = () => st().set({ participants: [], remotePointers: {} })
    return () => ws.close()
  }, [roomId, caseId, myName, send])

  // Broadcast local patch edits (but not edits we just received).
  useEffect(() => useStore.subscribe((s, prev) => {
    if (s.patches === prev.patches) return
    if (applyingRemote.current) { applyingRemote.current = false; return }
    send({ type: 'patches', patches: s.patches })
  }), [send])

  return {
    sendCamera: useCallback((cam) => send({ type: 'camera', ...cam }), [send]),
    sendPointer: useCallback((point) => send({ type: 'pointer', point }), [send]),
    sendAnnotation: useCallback((a) => send({ type: 'annotation', ...a }), [send]),
    removeAnnotation: useCallback((id) => send({ type: 'annotation_remove', id }), [send]),
    connected: !!roomId,
  }
}

function pickColor(name = '') {
  const palette = ['#9384ff', '#ffb020', '#5fd3b4', '#ff7a90', '#7cc4ff', '#d4e157']
  let h = 0
  for (const c of name) h = (h * 31 + c.charCodeAt(0)) >>> 0
  return palette[h % palette.length]
}
