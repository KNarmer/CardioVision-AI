// Spatial notes ("avoid conduction tissue here") and other participants' pointers.
import { Html } from '@react-three/drei'
import { useStore } from '../../store'

export default function Annotations() {
  const annotations = useStore((s) => s.annotations)
  const pending = useStore((s) => s.pendingAnnotation)
  const pointers = useStore((s) => s.remotePointers)
  const participants = useStore((s) => s.participants)
  const colorOf = (id) => participants.find((p) => p.id === id)?.color ?? '#9bb7ff'

  return (
    <group>
      {annotations.map((a) => (
        <group key={a.id} position={a.point}>
          <mesh><sphereGeometry args={[0.7, 12, 12]} /><meshBasicMaterial color="#e6eee8" /></mesh>
          <Html distanceFactor={140} style={{ pointerEvents: 'none' }}>
            <div className="note-pin">{a.text}</div>
          </Html>
        </group>
      ))}
      {pending && (
        <mesh position={pending}><sphereGeometry args={[0.8, 12, 12]} /><meshBasicMaterial color="#9384ff" /></mesh>
      )}
      {Object.entries(pointers).map(([id, p]) => (
        <mesh key={id} position={p}>
          <sphereGeometry args={[1.1, 14, 14]} />
          <meshBasicMaterial color={colorOf(id)} transparent opacity={0.85} />
        </mesh>
      ))}
    </group>
  )
}
