// Animated particles along the pulmonary artery and aorta centrelines. Speed and colour
// follow the estimated mean velocity (Q / A) at each point, so a stenosis shows as a
// fast, bright jet that calms down after a virtual repair.
import { useFrame } from '@react-three/fiber'
import { useMemo, useRef } from 'react'
import * as THREE from 'three'

const PER_PATH = 160
const MM_PER_S_PER_M_S = 60 // visual time scale: 1 m/s -> 60 mm/s on screen
const SLOW = new THREE.Color('#5fa8ff')
const FAST = new THREE.Color('#ffd166')

function preparePath(path) {
  const pts = path.points_mm.map((p) => new THREE.Vector3(...p))
  const cum = [0]
  for (let i = 1; i < pts.length; i++) cum.push(cum[i - 1] + pts[i].distanceTo(pts[i - 1]))
  // Approximate radius from velocity is not available; use a fixed spread fraction.
  const tangents = pts.map((p, i) => {
    const a = pts[Math.max(0, i - 1)]
    const b = pts[Math.min(pts.length - 1, i + 1)]
    return b.clone().sub(a).normalize()
  })
  return { pts, cum, tangents, length: cum[cum.length - 1], vel: path.velocity_m_s }
}

function sample(p, s) {
  const { cum, pts, tangents, vel } = p
  let i = 1
  while (i < cum.length - 1 && cum[i] < s) i++
  const t = (s - cum[i - 1]) / Math.max(cum[i] - cum[i - 1], 1e-6)
  const pos = pts[i - 1].clone().lerp(pts[i], t)
  const v = vel[i - 1] + (vel[i] - vel[i - 1]) * t
  return { pos, tangent: tangents[i], v }
}

export default function FlowParticles({ paths }) {
  const prepared = useMemo(() => (paths || []).map(preparePath).filter((p) => p.length > 1), [paths])
  const vMax = useMemo(
    () => Math.max(0.5, ...prepared.flatMap((p) => p.vel)),
    [prepared],
  )
  const count = prepared.length * PER_PATH
  const ref = useRef()
  const state = useMemo(() => {
    const s = new Float32Array(count)
    const jitter = new Float32Array(count * 2)
    prepared.forEach((p, k) => {
      for (let j = 0; j < PER_PATH; j++) {
        s[k * PER_PATH + j] = Math.random() * p.length
        const a = Math.random() * Math.PI * 2
        const r = Math.sqrt(Math.random()) * 1.6
        jitter[(k * PER_PATH + j) * 2] = Math.cos(a) * r
        jitter[(k * PER_PATH + j) * 2 + 1] = Math.sin(a) * r
      }
    })
    return { s, jitter }
  }, [prepared, count])

  const geometry = useMemo(() => {
    const g = new THREE.BufferGeometry()
    g.setAttribute('position', new THREE.Float32BufferAttribute(new Float32Array(count * 3), 3))
    g.setAttribute('color', new THREE.Float32BufferAttribute(new Float32Array(count * 3), 3))
    return g
  }, [count])

  const up = useMemo(() => new THREE.Vector3(0, 0, 1), [])
  const color = useMemo(() => new THREE.Color(), [])

  useFrame((_, dt) => {
    if (!ref.current || count === 0) return
    const pos = geometry.attributes.position.array
    const col = geometry.attributes.color.array
    const step = Math.min(dt, 0.05)
    prepared.forEach((p, k) => {
      for (let j = 0; j < PER_PATH; j++) {
        const idx = k * PER_PATH + j
        let s = state.s[idx]
        const { pos: x, tangent, v } = sample(p, s)
        s += Math.max(v, 0.02) * MM_PER_S_PER_M_S * step
        if (s > p.length) s -= p.length
        state.s[idx] = s
        const side = new THREE.Vector3().crossVectors(tangent, up)
        if (side.lengthSq() < 1e-4) side.set(1, 0, 0)
        side.normalize()
        const other = new THREE.Vector3().crossVectors(tangent, side)
        x.addScaledVector(side, state.jitter[idx * 2]).addScaledVector(other, state.jitter[idx * 2 + 1])
        pos[idx * 3] = x.x; pos[idx * 3 + 1] = x.y; pos[idx * 3 + 2] = x.z
        color.copy(SLOW).lerp(FAST, Math.min(1, v / vMax))
        col[idx * 3] = color.r; col[idx * 3 + 1] = color.g; col[idx * 3 + 2] = color.b
      }
    })
    geometry.attributes.position.needsUpdate = true
    geometry.attributes.color.needsUpdate = true
  })

  if (count === 0) return null
  return (
    <points ref={ref} geometry={geometry} renderOrder={5}>
      {/* depthTest off: particles show through the vessel wall like a flow X-ray. */}
      <pointsMaterial size={1.1} vertexColors sizeAttenuation transparent opacity={0.95}
        depthWrite={false} depthTest={false} />
    </points>
  )
}
