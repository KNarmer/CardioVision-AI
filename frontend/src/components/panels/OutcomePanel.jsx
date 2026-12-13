// Educational risk estimates — only available once a model is trained on local data.
import { useEffect, useState } from 'react'
import { api } from '../../api'
import { fmt } from '../../format'
import { useStore } from '../../store'

const TARGETS = {
  operative_minutes: ['Operative time', 0, 'min'],
  icu_days: ['ICU stay', 1, 'days'],
  major_complication: ['Major complication probability', 2, ''],
}

export default function OutcomePanel() {
  const caseData = useStore((s) => s.caseData)
  const [status, setStatus] = useState(null)
  const [form, setForm] = useState({ weight_kg: '', diagnosis: 'tof', prior_surgery: false })
  const [result, setResult] = useState(null)
  useEffect(() => { api.riskStatus().then(setStatus).catch(() => {}) }, [])

  if (status && !status.available) {
    return (
      <div className="panel-body">
        <section>
          <h2>Outcome estimates</h2>
          <p>No risk model is installed.</p>
          <p className="hint">{status.reason}</p>
          <p className="hint">Once trained, estimates appear here with their cross-validated error beside every number.</p>
        </section>
      </div>
    )
  }

  const run = async () => {
    try {
      setResult(await api.risk(caseData.meta.id, {
        ...form, weight_kg: form.weight_kg === '' ? null : Number(form.weight_kg),
      }))
    } catch (e) { useStore.getState().setError(e) }
  }

  return (
    <div className="panel-body">
      <section>
        <h2>Outcome estimates</h2>
        <p className="hint">Trained on {status?.n_samples ?? '—'} local cases. Imaging and physiology values are filled in from this case.</p>
        <div className="fields">
          <label className="field"><span>Weight (kg)</span>
            <input type="number" step="0.1" value={form.weight_kg} onChange={(e) => setForm({ ...form, weight_kg: e.target.value })} /></label>
          <label className="field"><span>Diagnosis</span>
            <select value={form.diagnosis} onChange={(e) => setForm({ ...form, diagnosis: e.target.value })}>
              <option value="vsd">VSD</option><option value="tof">Tetralogy of Fallot</option><option value="other">Other</option>
            </select></label>
          <label className="check"><input type="checkbox" checked={form.prior_surgery}
            onChange={(e) => setForm({ ...form, prior_surgery: e.target.checked })} /> Prior cardiac surgery</label>
        </div>
        <button className="primary" onClick={run}>Estimate</button>
      </section>
      {result?.available && (
        <section>
          <table className="compare">
            <tbody>
              {Object.entries(result.predictions).map(([k, p]) => {
                const [label, d, unit] = TARGETS[k] ?? [k, 2, '']
                const metric = p.cv_metric ? Object.entries(p.cv_metric)[0] : null
                return (
                  <tr key={k}>
                    <th scope="row">{label}</th>
                    <td>{fmt(p.value, d, unit)}{metric && <span className="unit"> ({metric[0].replace('cv_', 'CV ')} {fmt(metric[1], 2)})</span>}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
          <p className="hint">{result.disclaimer}</p>
        </section>
      )}
    </div>
  )
}
