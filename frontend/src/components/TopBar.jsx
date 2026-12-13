// Case picker, view mode, and live conference controls.
import { useState } from 'react'
import { api } from '../api'
import { useStore } from '../store'

export default function TopBar({ onNewCase, room, setRoom, myName, setMyName }) {
  const cases = useStore((s) => s.cases)
  const caseData = useStore((s) => s.caseData)
  const localMesh = useStore((s) => s.localMesh)
  const familyView = useStore((s) => s.familyView)
  const participants = useStore((s) => s.participants)
  const follow = useStore((s) => s.followCamera)
  const st = useStore.getState()
  const [copied, setCopied] = useState(false)

  const open = async (id) => {
    st.set({ busy: 'Opening case…' })
    try { st.openCase(await api.getCase(id)) } catch (e) { st.setError(e) } finally { st.set({ busy: null }) }
  }

  const setFamily = (on) => {
    const visible = { ...st.visible, CONDUCTION_ZONE: !on, UNCERTAIN: !on }
    st.set({ familyView: on, colorMode: on ? 'oxygen' : st.colorMode, visible, tool: 'orbit' })
  }

  const startRoom = () => {
    const id = room || crypto.randomUUID().slice(0, 6)
    setRoom(id)
    const url = new URL(window.location.href)
    url.searchParams.set('room', id)
    if (caseData) url.searchParams.set('case', caseData.meta.id)
    window.history.replaceState(null, '', url)
  }

  const copyLink = async () => {
    await navigator.clipboard?.writeText(window.location.href)
    setCopied(true)
    setTimeout(() => setCopied(false), 1500)
  }

  return (
    <header className="topbar">
      <div className="brand">
        <svg viewBox="0 0 32 32" aria-hidden="true"><path d="M16 25s-8-5-8-11a4.5 4.5 0 0 1 8-2.8A4.5 4.5 0 0 1 24 14c0 6-8 11-8 11z" fill="#efe4cf" /><path d="M9 15h4l1.5-3 2.5 6 1.5-3H23" fill="none" stroke="#9384ff" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" /></svg>
        <span>CardioVision</span>
      </div>

      <div className="case-picker">
        <select aria-label="Case" value={caseData?.meta.id ?? ''} onChange={(e) => e.target.value && open(e.target.value)}>
          {!caseData && <option value="">{localMesh ? localMesh.name : 'Choose a case'}</option>}
          {cases.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
        </select>
        <button onClick={onNewCase}>Open case</button>
      </div>

      <div className="segmented" role="radiogroup" aria-label="Audience">
        <button role="radio" aria-checked={!familyView} className={!familyView ? 'is-on' : ''} onClick={() => setFamily(false)}>Surgical</button>
        <button role="radio" aria-checked={familyView} className={familyView ? 'is-on' : ''} onClick={() => setFamily(true)}>Family</button>
      </div>

      <div className="conference">
        {!room ? (
          <button onClick={startRoom} disabled={!caseData}>Start conference</button>
        ) : (
          <>
            <input className="name" value={myName} onChange={(e) => setMyName(e.target.value)} aria-label="Your name" />
            <span className="people" title={participants.map((p) => p.name).join(', ')}>
              {participants.map((p) => <span key={p.id} className="dot" style={{ background: p.color }} aria-label={p.name} />)}
              {participants.length} in room
            </span>
            <label className="check compact"><input type="checkbox" checked={follow}
              onChange={(e) => st.set({ followCamera: e.target.checked })} /> Follow view</label>
            <button onClick={copyLink}>{copied ? 'Link copied' : 'Copy invite link'}</button>
          </>
        )}
      </div>
    </header>
  )
}
