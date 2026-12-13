// Measurements derived from the segmentation, AI model status, and notes.
import { useEffect, useState } from 'react'
import { api } from '../../api'
import { fmt } from '../../format'
import { useStore } from '../../store'

const NAMES = { LV: 'Left ventricle', RV: 'Right ventricle', LA: 'Left atrium', RA: 'Right atrium',
  AO: 'Aorta', PA: 'Pulmonary artery', SVC: 'Superior vena cava', IVC: 'Inferior vena cava' }

function Notes({ onAnnotate, onRemoveAnnotation }) {
  const tool = useStore((s) => s.tool)
  const pending = useStore((s) => s.pendingAnnotation)
  const annotations = useStore((s) => s.annotations)
  const st = useStore.getState()
  const [text, setText] = useState('')
  const save = () => {
    if (!pending || !text.trim()) return
    const a = { id: crypto.randomUUID().slice(0, 8), point: pending, text: text.trim() }
    st.set({ annotations: [...annotations, a], pendingAnnotation: null })
    onAnnotate?.(a)
    setText('')
  }
  return (
    <section>
      <h2>Notes on the model</h2>
      {tool !== 'annotate' ? (
        <button onClick={() => st.set({ tool: 'annotate' })}>Add a note</button>
      ) : (
        <div className="drawing">
          {!pending ? <p>Click the spot on the heart the note is about.</p> : (
            <>
              <input type="text" value={text} autoFocus placeholder="e.g. Keep sutures off this rim"
                onChange={(e) => setText(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && save()} />
              <div className="row"><button className="primary" onClick={save} disabled={!text.trim()}>Save note</button></div>
            </>
          )}
          <div className="row"><button onClick={() => st.set({ tool: 'orbit', pendingAnnotation: null })}>Done</button></div>
        </div>
      )}
      {annotations.length > 0 && (
        <ul className="note-list">
          {annotations.map((a) => (
            <li key={a.id}>
              <span>{a.text}</span>
              <button className="link" onClick={() => {
                st.set({ annotations: annotations.filter((x) => x.id !== a.id) })
                onRemoveAnnotation?.(a.id)
              }}>Remove</button>
            </li>
          ))}
        </ul>
      )}
    </section>
  )
}

export default function InspectPanel(props) {
  const caseData = useStore((s) => s.caseData)
  const st = useStore.getState()
  const [model, setModel] = useState(null)
  useEffect(() => { api.segmentationStatus().then(setModel).catch(() => {}) }, [])
  if (!caseData) return null
  const { vsd, measurements, uncertainty, conduction_zone: zone, meta } = caseData
  const pa = measurements?.vessels?.PA
  const ao = measurements?.vessels?.AO

  const runSegmentation = async () => {
    st.set({ busy: 'Running AI segmentation…' })
    try { st.openCase(await api.segment(meta.id)) } catch (e) { st.setError(e) } finally { st.set({ busy: null }) }
  }

  return (
    <div className="panel-body">
      <section>
        <h2>Findings</h2>
        <dl className="facts">
          <dt>Ventricular septal defect</dt>
          <dd>{vsd?.present ? `${fmt(vsd.equivalent_diameter_mm, 1)} mm across (${fmt(vsd.area_mm2, 0)} mm²)` : 'None detected'}</dd>
          {pa && (<>
            <dt>Pulmonary outflow, narrowest</dt>
            <dd>{fmt(pa.min_radius_mm * 2, 1)} mm, {Math.round(pa.stenosis_ratio * 100)}% of the trunk ({fmt(pa.reference_radius_mm * 2, 1)} mm)</dd>
          </>)}
          {ao && (<>
            <dt>Aorta</dt>
            <dd>{fmt(ao.reference_radius_mm * 2, 1)} mm, narrowest {fmt(ao.min_radius_mm * 2, 1)} mm</dd>
          </>)}
          {zone?.present && (<>
            <dt>Conduction caution zone</dt>
            <dd>Marked on the postero-inferior rim of the VSD. This is an anatomical rule of thumb, not a map of this child's conduction tissue.</dd>
          </>)}
        </dl>
      </section>

      {measurements?.volumes_ml && (
        <section>
          <h2>Blood-pool volumes</h2>
          <table className="compare">
            <tbody>
              {Object.entries(measurements.volumes_ml).map(([k, v]) => (
                <tr key={k}><th scope="row">{NAMES[k] ?? k}</th><td>{fmt(v, 1)} mL</td></tr>
              ))}
            </tbody>
          </table>
        </section>
      )}

      <section>
        <h2>Segmentation</h2>
        <p className="hint">
          Source: {meta.source === 'phantom' ? 'synthetic teaching phantom (exact labels)' : meta.has_labels ? 'labels on file' : 'not segmented yet'}.
          {uncertainty && ` ${Math.round(uncertainty.uncertain_fraction_of_foreground * 100)}% of the heart is marked low-confidence.`}
        </p>
        {meta.source !== 'phantom' && (
          model?.available
            ? <button onClick={runSegmentation}>{meta.has_labels ? 'Re-run AI segmentation' : 'Run AI segmentation'}</button>
            : <p className="hint">No trained segmentation model is installed yet. See docs/TRAINING.md.</p>
        )}
      </section>

      <Notes {...props} />
    </div>
  )
}
