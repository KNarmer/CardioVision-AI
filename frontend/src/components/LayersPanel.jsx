// Left rail: which structures are shown, how they are coloured, and section planes.
import { CLIP_AXES } from '../frame'
import { useStore } from '../store'

const AXIS_INDEX = { sagittal: 0, coronal: 1, axial: 2 }

function StructureRow({ item, structure }) {
  const visible = useStore((s) => s.visible[item.key] ?? true)
  const opacity = useStore((s) => s.opacity[item.key] ?? 1)
  const colorMode = useStore((s) => s.colorMode)
  const { toggle, setOpacity } = useStore.getState()
  const swatch = colorMode === 'oxygen' && structure && !structure.derived
    ? (structure.oxygenated ? '#c4473f' : '#4467b8')
    : structure?.color
  return (
    <li className={`layer ${visible ? '' : 'is-off'}`}>
      <label className="layer-name">
        <input type="checkbox" checked={visible} onChange={() => toggle(item.key)} />
        <span className="swatch" style={{ background: swatch }} />
        <span>{structure?.name ?? item.key}</span>
      </label>
      <input
        className="layer-opacity" type="range" min="0.1" max="1" step="0.05" value={opacity}
        aria-label={`${structure?.name ?? item.key} opacity`}
        onChange={(e) => setOpacity(item.key, Number(e.target.value))}
      />
    </li>
  )
}

export default function LayersPanel() {
  const caseData = useStore((s) => s.caseData)
  const colorMode = useStore((s) => s.colorMode)
  const clip = useStore((s) => s.clip)
  const slice = useStore((s) => s.slice)
  const set = useStore((s) => s.set)
  if (!caseData) return null

  const byKey = Object.fromEntries(caseData.structures.map((s) => [s.key, s]))
  const anatomy = caseData.meshes.filter((m) => !m.derived)
  const overlays = caseData.meshes.filter((m) => m.derived)
  const extent = Math.max(...caseData.meta.extent_mm)
  const sliceCount = caseData.meta.shape[AXIS_INDEX[slice.axis]]

  return (
    <aside className="rail rail-left" aria-label="Layers">
      <section>
        <h2>Colour</h2>
        <div className="segmented" role="radiogroup" aria-label="Colour mode">
          {[['anatomy', 'By structure'], ['oxygen', 'By oxygenation']].map(([v, label]) => (
            <button key={v} role="radio" aria-checked={colorMode === v}
              className={colorMode === v ? 'is-on' : ''} onClick={() => set({ colorMode: v })}>{label}</button>
          ))}
        </div>
      </section>

      <section>
        <h2>Anatomy</h2>
        <ul className="layers">
          {anatomy.map((m) => <StructureRow key={m.key} item={m} structure={byKey[m.key]} />)}
        </ul>
      </section>

      {overlays.length > 0 && (
        <section>
          <h2>Findings</h2>
          <ul className="layers">
            {overlays.map((m) => <StructureRow key={m.key} item={m} structure={byKey[m.key]} />)}
          </ul>
        </section>
      )}

      <section>
        <h2>Cut away</h2>
        <label className="check">
          <input type="checkbox" checked={clip.enabled}
            onChange={(e) => set({ clip: { ...clip, enabled: e.target.checked } })} />
          Section plane
        </label>
        {clip.enabled && (
          <>
            <select value={clip.axis} onChange={(e) => set({ clip: { ...clip, axis: e.target.value } })}
              aria-label="Section direction">
              {Object.entries(CLIP_AXES).map(([k, v]) => <option key={k} value={k}>{v.label}</option>)}
            </select>
            <input type="range" min={-extent / 2} max={extent / 2} step="0.5" value={clip.offset}
              aria-label="Section depth"
              onChange={(e) => set({ clip: { ...clip, offset: Number(e.target.value) } })} />
          </>
        )}
      </section>

      <section>
        <h2>Check against the scan</h2>
        <label className="check">
          <input type="checkbox" checked={slice.enabled}
            onChange={(e) => set({ slice: { ...slice, enabled: e.target.checked } })} />
          Show scan slice in the model
        </label>
        {slice.enabled && (
          <>
            <select value={slice.axis} aria-label="Slice orientation"
              onChange={(e) => {
                const axis = e.target.value
                set({ slice: { ...slice, axis, index: Math.floor(caseData.meta.shape[AXIS_INDEX[axis]] / 2) } })
              }}>
              <option value="axial">Axial</option>
              <option value="coronal">Coronal</option>
              <option value="sagittal">Sagittal</option>
            </select>
            <input type="range" min="0" max={sliceCount - 1} value={slice.index} aria-label="Slice position"
              onChange={(e) => set({ slice: { ...slice, index: Number(e.target.value) } })} />
            <p className="hint">Slice {slice.index + 1} of {sliceCount}. Coloured tint shows the segmentation.</p>
          </>
        )}
      </section>
    </aside>
  )
}
