// Draw virtual patches and compare physiology before and after the repair.
import { useState } from 'react'
import { api } from '../../api'
import { fmt, signed } from '../../format'
import { useStore } from '../../store'

const ROWS = [
  ['qp_qs', 'Qp : Qs', 2, ''],
  ['shunt_flow_l_min', 'Shunt flow', 2, 'L/min'],
  ['rv_systolic_mmhg', 'RV systolic pressure', 0, 'mmHg'],
  ['rv_lv_pressure_ratio', 'RV / LV pressure', 2, ''],
  ['rvot_peak_gradient_mmhg', 'RV outflow gradient', 0, 'mmHg'],
  ['rvot_peak_velocity_m_s', 'Peak outflow velocity', 1, 'm/s'],
]

const TYPE_LABEL = {
  vsd_closure: 'VSD closure',
  rvot_patch: 'Outflow (transannular) patch',
  unassigned: 'Not over the defect or outflow',
}

function Physiology({ hemo }) {
  if (!hemo) return <p className="hint">Calculating…</p>
  if (!hemo.available) return <p className="hint">{hemo.reason}</p>
  const b = hemo.baseline
  const r = hemo.repaired
  return (
    <table className="compare">
      <thead><tr><th scope="col" /><th scope="col">Today</th><th scope="col">After repair</th></tr></thead>
      <tbody>
        {ROWS.map(([k, label, d, unit]) => {
          const delta = r[k] - b[k]
          return (
            <tr key={k}>
              <th scope="row">{label}{unit && <span className="unit"> {unit}</span>}</th>
              <td>{fmt(b[k], d)}</td>
              <td>
                {fmt(r[k], d)}
                {Math.abs(delta) >= 10 ** -d && <span className="delta">{signed(delta, d)}</span>}
              </td>
            </tr>
          )
        })}
        <tr>
          <th scope="row">Shunt direction</th>
          <td>{b.shunt_direction}</td>
          <td>{r.shunt_direction}</td>
        </tr>
      </tbody>
    </table>
  )
}

function PhysiologySettings({ physiology, onChange }) {
  const field = (key, label, step = 1) => (
    <label className="field">
      <span>{label}</span>
      <input type="number" step={step} value={physiology[key] ?? ''} placeholder="auto"
        onChange={(e) => onChange({ ...physiology, [key]: e.target.value === '' ? undefined : Number(e.target.value) })} />
    </label>
  )
  return (
    <details className="settings">
      <summary>Physiology assumptions</summary>
      <div className="fields">
        {field('pa_systolic_mmhg', 'PA systolic (mmHg)')}
        {field('lv_systolic_mmhg', 'LV systolic (mmHg)')}
        {field('cardiac_output_l_min', 'Cardiac output (L/min)', 0.1)}
      </div>
      <p className="hint">Blank fields use age-based defaults. These are teaching-grade estimates.</p>
    </details>
  )
}

export default function RepairPanel({ physiology, setPhysiology }) {
  const caseData = useStore((s) => s.caseData)
  const tool = useStore((s) => s.tool)
  const draft = useStore((s) => s.draft)
  const patches = useStore((s) => s.patches)
  const hemo = useStore((s) => s.hemo)
  const showFlow = useStore((s) => s.showFlow)
  const flowPhase = useStore((s) => s.flowPhase)
  const growth = useStore((s) => s.growth)
  const st = useStore.getState()
  const [checking, setChecking] = useState(false)

  const closePatch = async () => {
    const patch = st.commitDraft()
    if (!patch) return
    st.set({ tool: 'orbit' })
    setChecking(true)
    try {
      st.setPatchCheck(patch.id, await api.patchCheck(caseData.meta.id, patch.points))
    } catch (e) { st.setError(e) } finally { setChecking(false) }
  }

  const reports = hemo?.patches ?? []

  return (
    <div className="panel-body">
      <section>
        <h2>Virtual repair</h2>
        {tool !== 'patch' ? (
          <button className="primary" onClick={() => st.set({ tool: 'patch', draft: [] })} disabled={growth != null}>
            Draw a patch
          </button>
        ) : (
          <div className="drawing">
            <p>Click around the defect on the heart surface. {draft.length} point{draft.length === 1 ? '' : 's'} placed.</p>
            <div className="row">
              <button className="primary" onClick={closePatch} disabled={draft.length < 3}>Close patch</button>
              <button onClick={st.undoDraftPoint} disabled={!draft.length}>Undo point</button>
              <button onClick={() => st.set({ tool: 'orbit', draft: [] })}>Cancel</button>
            </div>
          </div>
        )}
        {growth != null && <p className="hint">Return the growth preview to today to draw patches.</p>}
        <p className="hint">
          Tip: turn on the section plane to see the septum, and hide the atria to reach the outflow tract.
          Patches drawn over the VSD close it; patches over the narrowest point of the pulmonary outflow widen it.
        </p>
      </section>

      {patches.length > 0 && (
        <section>
          <h2>Patches</h2>
          <ul className="patch-list">
            {patches.map((p, i) => {
              const rep = reports[i]
              const cond = p.check?.conduction
              return (
                <li key={p.id}>
                  <div className="patch-head">
                    <strong>{rep ? TYPE_LABEL[rep.type] : 'Patch'}</strong>
                    <button className="link" onClick={() => st.removePatch(p.id)}>Remove</button>
                  </div>
                  <div className="patch-meta">
                    {rep && <span>{fmt(rep.area_mm2, 0)} mm² patch</span>}
                    {rep?.coverage != null && <span>covers {Math.round(rep.coverage * 100)}% of the defect</span>}
                    {rep?.new_throat_radius_mm != null && <span>outflow widened to {fmt(rep.new_throat_radius_mm * 2, 1)} mm</span>}
                  </div>
                  {cond?.checked && (
                    <p className={cond.warning ? 'warn' : 'ok'}>{cond.message}</p>
                  )}
                </li>
              )
            })}
          </ul>
          {checking && <p className="hint">Checking suture line…</p>}
        </section>
      )}

      <section>
        <h2>Physiology</h2>
        <Physiology hemo={hemo} />
        <PhysiologySettings physiology={physiology} onChange={setPhysiology} />
      </section>

      {hemo?.available && (
        <section>
          <h2>Blood flow</h2>
          <label className="check">
            <input type="checkbox" checked={showFlow} onChange={(e) => st.set({ showFlow: e.target.checked })} />
            Animate flow in the great arteries
          </label>
          <div className="segmented" role="radiogroup" aria-label="Flow shown">
            {[['baseline', 'Today'], ['repaired', 'After repair']].map(([v, l]) => (
              <button key={v} role="radio" aria-checked={flowPhase === v} className={flowPhase === v ? 'is-on' : ''}
                onClick={() => st.set({ flowPhase: v })}>{l}</button>
            ))}
          </div>
          <p className="hint">Faster flow shows brighter and quicker. Engine: {hemo.engine === 'pinn' ? 'physics-informed network' : 'lumped-parameter model'}.</p>
        </section>
      )}
    </div>
  )
}
