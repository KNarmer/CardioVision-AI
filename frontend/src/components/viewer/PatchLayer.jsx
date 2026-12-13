// Virtual patches: an ivory pericardial patch with a violet running-suture outline.
import { Line } from '@react-three/drei'
import { useMemo } from 'react'
import * as THREE from 'three'
import { useStore } from '../../store'

const IVORY = '#efe4cf'
const SUTURE = '#9384ff'
const WARN = '#ffb020'

function fanGeometry(points) {
  const n = points.length
  const c = points.reduce((acc, p) => acc.map((v, i) => v + p[i] / n), [0, 0, 0])
  const pos = [...c]
  points.forEach((p) => pos.push(...p))
  const index = []
  for (let i = 0; i < n; i++) index.push(0, 1 + i, 1 + ((i + 1) % n))
  const g = new THREE.BufferGeometry()
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3))
  g.setIndex(index)
  g.computeVertexNormals()
  return g
}

function Patch({ points, warning, offset }) {
  const moved = useMemo(() => points.map((p) => p.map((v, i) => v + offset[i])), [points, offset])
  const geometry = useMemo(() => fanGeometry(moved), [moved])
  const loop = useMemo(() => [...moved, moved[0]], [moved])
  return (
    <group renderOrder={4}>
      <mesh geometry={geometry}>
        <meshStandardMaterial color={IVORY} roughness={0.8} side={THREE.DoubleSide}
          polygonOffset polygonOffsetFactor={-2} />
      </mesh>
      <Line points={loop} color={warning ? WARN : SUTURE} lineWidth={3} dashed dashSize={1.4} gapSize={0.9} />
      {moved.map((p, i) => (
        <mesh key={i} position={p}>
          <sphereGeometry args={[0.45, 10, 10]} />
          <meshBasicMaterial color={warning ? WARN : SUTURE} />
        </mesh>
      ))}
    </group>
  )
}

export default function PatchLayer({ growthScale = 1 }) {
  const patches = useStore((s) => s.patches)
  const draft = useStore((s) => s.draft)
  const hidden = useStore((s) => s.familyView && s.showPatchesInFamily === false)
  if (hidden) return null
  return (
    <group>
      {patches.map((p) => {
        // Growth: the patch moves with the tissue it is sewn to but does not grow.
        const n = p.points.length
        const c = p.points.reduce((acc, q) => acc.map((v, i) => v + q[i] / n), [0, 0, 0])
        const offset = c.map((v) => v * (growthScale - 1))
        return <Patch key={p.id} points={p.points} offset={offset} warning={p.check?.conduction?.warning} />
      })}
      {draft.length > 0 && (
        <group>
          {draft.length > 1 && <Line points={draft} color={SUTURE} lineWidth={2} />}
          {draft.map((p, i) => (
            <mesh key={i} position={p}>
              <sphereGeometry args={[i === 0 ? 0.8 : 0.5, 12, 12]} />
              <meshBasicMaterial color={i === 0 ? IVORY : SUTURE} />
            </mesh>
          ))}
        </group>
      )}
    </group>
  )
}
