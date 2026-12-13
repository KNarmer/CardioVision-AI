// Plain-language view a clinician can walk parents through. It explains what the
// model shows; it never predicts outcomes for the child.
import { sizeComparison } from '../../format'
import { useStore } from '../../store'

export default function FamilyPanel() {
  const caseData = useStore((s) => s.caseData)
  const patches = useStore((s) => s.patches)
  const visiblePatches = useStore((s) => s.showPatchesInFamily ?? true)
  const set = useStore((s) => s.set)
  if (!caseData) return null
  const { vsd, measurements } = caseData
  const pa = measurements?.vessels?.PA
  const narrowOutflow = pa && pa.stenosis_ratio < 0.7

  return (
    <div className="panel-body family">
      <section>
        <h2>Your child's heart</h2>
        <p>The heart has four rooms. The two upper rooms collect blood. The two lower rooms pump it out:
          the right side (<span className="blue">blue</span>) sends blood to the lungs to pick up oxygen,
          and the left side (<span className="red">red</span>) sends oxygen-rich blood to the body.</p>
      </section>
      {vsd?.present && (
        <section>
          <h2>The hole between the pumping rooms</h2>
          <p>There is an opening in the wall between the two lower rooms, called a ventricular septal defect.
            It is about {Math.round(vsd.equivalent_diameter_mm)} mm across, {sizeComparison(vsd.equivalent_diameter_mm)}.
            It is highlighted in yellow.</p>
        </section>
      )}
      {narrowOutflow && (
        <section>
          <h2>The narrow path to the lungs</h2>
          <p>The passage that carries blood from the right pumping room to the lungs is narrower than usual,
            so the right side has to work harder.</p>
        </section>
      )}
      {patches.length > 0 && (
        <section>
          <h2>What the repair does</h2>
          <p>The light patches show where the surgeon plans to work: closing the hole, and widening the path
            to the lungs where needed.</p>
          <label className="check">
            <input type="checkbox" checked={visiblePatches} onChange={(e) => set({ showPatchesInFamily: e.target.checked })} />
            Show the repair
          </label>
        </section>
      )}
      <p className="hint">This is a teaching model to help you ask questions. Your care team will explain
        what it means for your child.</p>
    </div>
  )
}
