// Export the heart (and patches) for 3D printing, CAD, or headsets.
import { useState } from 'react'
import { api } from '../../api'
import { useStore } from '../../store'

const FORMATS = [
  ['stl', 'STL — 3D printing'],
  ['glb', 'GLB — AR/VR headsets, keeps colours'],
  ['obj', 'OBJ — CAD and other tools'],
]

export default function ExportPanel() {
  const caseData = useStore((s) => s.caseData)
  const visible = useStore((s) => s.visible)
  const patches = useStore((s) => s.patches)
  const [format, setFormat] = useState('stl')
  const [withPatches, setWithPatches] = useState(true)
  const [busy, setBusy] = useState(false)

  const anatomy = caseData.meshes.filter((m) => !m.derived && visible[m.key] !== false).map((m) => m.key)

  const download = async () => {
    setBusy(true)
    try {
      const blob = await api.exportModel(caseData.meta.id, {
        format, structures: anatomy, patches: withPatches ? patches.map((p) => p.points) : [],
      })
      const url = URL.createObjectURL(blob)
      const a = document.createElement('a')
      a.href = url
      a.download = `cardiovision_${caseData.meta.id}.${format}`
      a.click()
      URL.revokeObjectURL(url)
    } catch (e) { useStore.getState().setError(e) } finally { setBusy(false) }
  }

  return (
    <div className="panel-body">
      <section>
        <h2>Export model</h2>
        <p className="hint">Exports the structures currently shown: {anatomy.join(', ') || 'none'}.</p>
        <fieldset className="radios">
          <legend className="sr-only">Format</legend>
          {FORMATS.map(([v, label]) => (
            <label key={v} className="check">
              <input type="radio" name="fmt" value={v} checked={format === v} onChange={() => setFormat(v)} /> {label}
            </label>
          ))}
        </fieldset>
        <label className="check">
          <input type="checkbox" checked={withPatches} onChange={(e) => setWithPatches(e.target.checked)}
            disabled={!patches.length} /> Include {patches.length} virtual patch{patches.length === 1 ? '' : 'es'}
        </label>
        <button className="primary" onClick={download} disabled={busy || !anatomy.length}>
          {busy ? 'Preparing…' : `Download ${format.toUpperCase()}`}
        </button>
      </section>
    </div>
  )
}
