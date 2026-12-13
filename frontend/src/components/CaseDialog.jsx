// Start a case: a teaching phantom, an upload (NIfTI / zipped DICOM), or a mesh file.
import { useRef, useState } from 'react'
import { api } from '../api'
import { useStore } from '../store'

const VARIANTS = [
  ['tof', 'Tetralogy of Fallot', 'VSD, overriding aorta, narrow pulmonary outflow'],
  ['vsd', 'Ventricular septal defect', 'Perimembranous defect, normal outflow'],
  ['normal', 'Normal heart', 'Reference anatomy'],
]

export default function CaseDialog({ onClose }) {
  const st = useStore.getState()
  const [tab, setTab] = useState('phantom')
  const [variant, setVariant] = useState('tof')
  const [age, setAge] = useState(1)
  const [vsd, setVsd] = useState('')
  const [busy, setBusy] = useState(false)
  const imageRef = useRef()
  const labelRef = useRef()
  const meshRef = useRef()
  const [name, setName] = useState('')
  const [uploadAge, setUploadAge] = useState('')

  const run = async (fn) => {
    setBusy(true)
    try { await fn(); onClose() } catch (e) { st.setError(e) } finally { setBusy(false) }
  }

  const createPhantom = () => run(async () => {
    const data = await api.createDemo({
      variant, age_years: Number(age), vsd_diameter_mm: vsd === '' ? null : Number(vsd),
    })
    st.openCase(data)
    st.set({ cases: await api.listCases() })
  })

  const upload = () => run(async () => {
    const file = imageRef.current?.files?.[0]
    if (!file) throw new Error('Choose a scan file first.')
    const form = new FormData()
    form.append('image', file)
    if (labelRef.current?.files?.[0]) form.append('labels', labelRef.current.files[0])
    form.append('name', name || file.name)
    if (uploadAge !== '') form.append('age_years', uploadAge)
    st.set({ busy: 'Uploading and processing…' })
    try {
      const data = await api.upload(form)
      st.openCase(data)
      st.set({ cases: await api.listCases() })
    } finally { st.set({ busy: null }) }
  })

  const openMesh = () => run(async () => {
    const file = meshRef.current?.files?.[0]
    if (!file) throw new Error('Choose a mesh file first.')
    const ext = file.name.split('.').pop().toLowerCase()
    if (!['stl', 'obj', 'glb', 'gltf'].includes(ext)) throw new Error('Use an STL, OBJ, or GLB file.')
    st.set({ caseData: null, localMesh: { url: URL.createObjectURL(file), ext, name: file.name } })
  })

  return (
    <div className="dialog-backdrop" role="presentation" onClick={onClose}>
      <div className="dialog" role="dialog" aria-modal="true" aria-labelledby="case-dialog-title"
        onClick={(e) => e.stopPropagation()}>
        <h1 id="case-dialog-title">Open a case</h1>
        <div className="segmented" role="tablist">
          {[['phantom', 'Teaching phantom'], ['upload', 'Upload a scan'], ['mesh', 'Open a mesh file']].map(([v, l]) => (
            <button key={v} role="tab" aria-selected={tab === v} className={tab === v ? 'is-on' : ''}
              onClick={() => setTab(v)}>{l}</button>
          ))}
        </div>

        {tab === 'phantom' && (
          <div className="dialog-body">
            <fieldset className="radios">
              <legend className="sr-only">Anatomy</legend>
              {VARIANTS.map(([v, title, desc]) => (
                <label key={v} className="choice">
                  <input type="radio" name="variant" checked={variant === v} onChange={() => setVariant(v)} />
                  <span><strong>{title}</strong><span className="hint">{desc}</span></span>
                </label>
              ))}
            </fieldset>
            <div className="fields">
              <label className="field"><span>Age (years)</span>
                <input type="number" min="0" max="18" step="0.25" value={age} onChange={(e) => setAge(e.target.value)} /></label>
              {variant !== 'normal' && (
                <label className="field"><span>VSD diameter (mm)</span>
                  <input type="number" min="0" max="20" step="0.5" value={vsd} placeholder="default"
                    onChange={(e) => setVsd(e.target.value)} /></label>
              )}
            </div>
            <p className="hint">Phantoms are simplified synthetic hearts with exact labels, for teaching and testing.</p>
            <button className="primary" onClick={createPhantom} disabled={busy}>{busy ? 'Building…' : 'Build phantom'}</button>
          </div>
        )}

        {tab === 'upload' && (
          <div className="dialog-body">
            <label className="field wide"><span>Scan (.nii, .nii.gz, or a .zip of one DICOM series)</span>
              <input type="file" ref={imageRef} accept=".nii,.gz,.zip" /></label>
            <label className="field wide"><span>Labels (optional, HVSMR-2.0 numbering)</span>
              <input type="file" ref={labelRef} accept=".nii,.gz" /></label>
            <div className="fields">
              <label className="field"><span>Case name</span>
                <input type="text" value={name} onChange={(e) => setName(e.target.value)} placeholder="File name" /></label>
              <label className="field"><span>Age (years)</span>
                <input type="number" min="0" max="18" step="0.25" value={uploadAge} onChange={(e) => setUploadAge(e.target.value)} /></label>
            </div>
            <p className="warn">Upload de-identified research data only. This software is not for clinical use.</p>
            <button className="primary" onClick={upload} disabled={busy}>{busy ? 'Uploading…' : 'Upload'}</button>
          </div>
        )}

        {tab === 'mesh' && (
          <div className="dialog-body">
            <label className="field wide"><span>STL, OBJ, or GLB (e.g. from the 3D Heart Library)</span>
              <input type="file" ref={meshRef} accept=".stl,.obj,.glb,.gltf" /></label>
            <p className="hint">Mesh files open in the viewer only. Measurements and physiology need a scan with labels.</p>
            <button className="primary" onClick={openMesh} disabled={busy}>Open</button>
          </div>
        )}
        <button className="close" onClick={onClose} aria-label="Close">×</button>
      </div>
    </div>
  )
}
