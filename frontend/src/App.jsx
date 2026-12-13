import { useEffect, useState } from 'react'
import { api } from './api'
import CaseDialog from './components/CaseDialog'
import LayersPanel from './components/LayersPanel'
import ExportPanel from './components/panels/ExportPanel'
import FamilyPanel from './components/panels/FamilyPanel'
import GrowthPanel from './components/panels/GrowthPanel'
import InspectPanel from './components/panels/InspectPanel'
import OutcomePanel from './components/panels/OutcomePanel'
import RepairPanel from './components/panels/RepairPanel'
import TopBar from './components/TopBar'
import Viewer from './components/viewer/Viewer'
import { useConference } from './hooks/useConference'
import { useStore } from './store'

const TABS = [
  ['inspect', 'Inspect'],
  ['repair', 'Repair'],
  ['growth', 'Growth'],
  ['outcomes', 'Outcomes'],
  ['export', 'Export'],
]

function useHemodynamics(physiology) {
  const caseData = useStore((s) => s.caseData)
  const patches = useStore((s) => s.patches)
  useEffect(() => {
    if (!caseData) return
    let cancelled = false
    const timer = setTimeout(async () => {
      try {
        const hemo = await api.hemodynamics(caseData.meta.id, {
          patches: patches.map((p) => p.points), physiology,
        })
        if (!cancelled) useStore.getState().set({ hemo })
      } catch (e) { if (!cancelled) useStore.getState().setError(e) }
    }, 120)
    return () => { cancelled = true; clearTimeout(timer) }
  }, [caseData, patches, physiology])
}

export default function App() {
  const caseData = useStore((s) => s.caseData)
  const localMesh = useStore((s) => s.localMesh)
  const familyView = useStore((s) => s.familyView)
  const error = useStore((s) => s.error)
  const busy = useStore((s) => s.busy)
  const set = useStore((s) => s.set)
  const [tab, setTab] = useState('inspect')
  const [dialog, setDialog] = useState(false)
  const [physiology, setPhysiology] = useState({})
  const params = new URLSearchParams(window.location.search)
  const [room, setRoom] = useState(params.get('room'))
  const [myName, setMyName] = useState(() => localStorage.getItem('cv-name') || 'Guest')

  useEffect(() => { try { localStorage.setItem('cv-name', myName) } catch { /* private mode */ } }, [myName])
  useHemodynamics(physiology)
  const conf = useConference(room, caseData?.meta.id, myName)

  // Load the case list; open the case from the URL, or the first demo.
  useEffect(() => {
    (async () => {
      try {
        const cases = await api.listCases()
        set({ cases })
        const wanted = params.get('case') || cases.find((c) => c.id === 'demo-tof')?.id || cases[0]?.id
        if (wanted) useStore.getState().openCase(await api.getCase(wanted))
        else setDialog(true)
      } catch (e) {
        useStore.getState().setError(`Cannot reach the backend (${e.message}). Start it with: make backend`)
      }
    })()
  }, []) // eslint-disable-line react-hooks/exhaustive-deps

  // Keyboard: Enter closes the patch, Backspace removes the last point, Escape cancels.
  useEffect(() => {
    const onKey = (e) => {
      const s = useStore.getState()
      if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return
      if (s.tool === 'patch' && e.key === 'Backspace') { e.preventDefault(); s.undoDraftPoint() }
      if (e.key === 'Escape') s.set({ tool: 'orbit', draft: [], pendingAnnotation: null })
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  return (
    <div className={`app ${familyView ? 'is-family' : ''}`}>
      <TopBar onNewCase={() => setDialog(true)} room={room} setRoom={setRoom} myName={myName} setMyName={setMyName} />
      <main className="workspace">
        {caseData && !familyView && <LayersPanel />}
        <div className="stage">
          <Viewer onCamera={room ? conf.sendCamera : undefined} sendPointer={room ? conf.sendPointer : undefined} />
          {!caseData && !localMesh && !error && <div className="stage-empty">Open a case to begin.</div>}
          {caseData && <p className="stage-caption">{caseData.meta.name}</p>}
        </div>
        {caseData && (
          <aside className="rail rail-right" aria-label="Tools">
            {familyView ? <FamilyPanel /> : (
              <>
                <nav className="tabs" role="tablist">
                  {TABS.map(([k, label]) => (
                    <button key={k} role="tab" aria-selected={tab === k} className={tab === k ? 'is-on' : ''}
                      onClick={() => setTab(k)}>{label}</button>
                  ))}
                </nav>
                {tab === 'inspect' && <InspectPanel onAnnotate={conf.sendAnnotation} onRemoveAnnotation={conf.removeAnnotation} />}
                {tab === 'repair' && <RepairPanel physiology={physiology} setPhysiology={setPhysiology} />}
                {tab === 'growth' && <GrowthPanel />}
                {tab === 'outcomes' && <OutcomePanel />}
                {tab === 'export' && <ExportPanel />}
              </>
            )}
          </aside>
        )}
      </main>
      <footer className="statusbar">
        <span>Research, surgical rehearsal and education only. Not for diagnosis or treatment decisions.</span>
        {busy && <span className="busy" role="status">{busy}</span>}
      </footer>
      {error && (
        <div className="toast" role="alert">
          <span>{error}</span>
          <button className="link" onClick={() => set({ error: null })}>Dismiss</button>
        </div>
      )}
      {dialog && <CaseDialog onClose={() => setDialog(false)} />}
    </div>
  )
}
