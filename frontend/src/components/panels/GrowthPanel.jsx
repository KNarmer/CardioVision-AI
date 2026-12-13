// Project the heart forward in time: native tissue grows, patches and conduits do not.
import { useEffect, useState } from 'react'
import { api } from '../../api'
import { fmt } from '../../format'
import { useStore } from '../../store'

const LABELS = {
  AO_reference: 'Aorta',
  AO_narrowest: 'Aorta, narrowest',
  PA_reference: 'Pulmonary artery',
  PA_narrowest: 'Pulmonary outflow, narrowest',
  VSD: 'VSD (if left unrepaired)',
}

export default function GrowthPanel() {
  const caseData = useStore((s) => s.caseData)
  const patches = useStore((s) => s.patches)
  const growth = useStore((s) => s.growth)
  const set = useStore((s) => s.set)
  const currentAge = caseData?.meta?.age_years ?? 1
  const [target, setTarget] = useState(growth?.target_age_years ?? currentAge)
  const [conduit, setConduit] = useState('')

  useEffect(() => {
    if (!caseData) return
    if (Math.abs(target - currentAge) < 0.01 && !conduit) { set({ growth: null }); return }
    const timer = setTimeout(async () => {
      try {
        const g = await api.growth(caseData.meta.id, {
          target_age_years: target,
          current_age_years: currentAge,
          fixed_conduit_diameter_mm: conduit ? Number(conduit) : null,
          patches: patches.map((p) => p.points),
        })
        set({ growth: Math.abs(target - currentAge) < 0.01 ? null : g, growthDetail: g })
      } catch (e) { useStore.getState().setError(e) }
    }, 150)
    return () => clearTimeout(timer)
  }, [target, conduit, caseData, patches, currentAge, set])

  const detail = useStore((s) => s.growthDetail)

  return (
    <div className="panel-body">
      <section>
        <h2>Growth preview</h2>
        <p className="hint">Native tissue scales with body surface area; patches and conduits keep today's size.</p>
        <label className="field wide">
          <span>Age: {fmt(target, target < 2 ? 1 : 0)} years</span>
          <input type="range" min={Math.min(currentAge, 18)} max="18" step="0.25" value={target}
            onChange={(e) => setTarget(Number(e.target.value))} aria-label="Target age" />
        </label>
        <div className="row">
          <button onClick={() => setTarget(currentAge)} disabled={Math.abs(target - currentAge) < 0.01}>Back to today ({fmt(currentAge, 1)} y)</button>
        </div>
        <label className="field">
          <span>Fixed conduit diameter (mm)</span>
          <input type="number" min="4" max="30" step="1" value={conduit} placeholder="none"
            onChange={(e) => setConduit(e.target.value)} />
        </label>
      </section>

      {detail && (
        <section>
          <h2>At {fmt(detail.target_age_years, detail.target_age_years < 2 ? 1 : 0)} years</h2>
          <table className="compare">
            <tbody>
              <tr><th scope="row">Body surface area</th><td>{fmt(detail.bsa_now_m2, 2)} → {fmt(detail.bsa_target_m2, 2)} m²</td></tr>
              <tr><th scope="row">Native size factor</th><td>×{fmt(detail.native_linear_scale, 2)}</td></tr>
              {Object.entries(detail.projected_native_diameters_mm).map(([k, v]) => (
                <tr key={k}><th scope="row">{LABELS[k] ?? k}</th><td>{fmt(v, 1)} mm</td></tr>
              ))}
              {detail.patch_relative_area_at_target != null && (
                <tr><th scope="row">Patch vs. surrounding tissue</th>
                  <td>{Math.round(detail.patch_relative_area_at_target * 100)}% of today's relative size</td></tr>
              )}
              {detail.conduit_peak_gradient_mmhg && (
                <tr><th scope="row">Conduit gradient</th>
                  <td>{fmt(detail.conduit_peak_gradient_mmhg.now, 0)} → {fmt(detail.conduit_peak_gradient_mmhg.target, 0)} mmHg</td></tr>
              )}
            </tbody>
          </table>
          <p className="hint">Uses approximate population-median growth; replace with the child's own growth chart for real planning.</p>
        </section>
      )}
    </div>
  )
}
