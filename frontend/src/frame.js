// Coordinate frames.
//
// Backend "scene frame": millimetres, RAS (x = patient Right, y = Anterior, z = Superior).
// Three.js world: y up. We place everything from the backend inside one group whose
// rotation maps R -> -X, S -> +Y, A -> +Z. With the camera on +Z looking at the heart,
// that is the standard anterior view in radiological convention (patient's right on
// the viewer's left). Everything inside the group keeps backend coordinates unchanged,
// so patch points picked in the viewer go straight back to the API.
import * as THREE from 'three'

export const RAS_TO_WORLD = new THREE.Quaternion().setFromAxisAngle(
  new THREE.Vector3(0, 1, 1).normalize(),
  Math.PI,
)

/** RAS (scene-frame mm) -> three.js world vector (before any growth scaling). */
export function rasToWorld([x, y, z]) {
  return new THREE.Vector3(-x, z, y)
}

// Clip planes are defined in world space; label them with clinical names.
export const CLIP_AXES = {
  axial: { label: 'Axial (top to bottom)', normal: [0, -1, 0] },
  coronal: { label: 'Coronal (front to back)', normal: [0, 0, -1] },
  sagittal: { label: 'Sagittal (side to side)', normal: [1, 0, 0] },
}
