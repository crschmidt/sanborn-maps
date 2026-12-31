// The buildings in the 3D view. They are drawn in square blocks: one object for each building
// would be slow, and one for the whole city would be slow to click on.

import * as THREE from "three";
import { buildEdges, buildGeometry } from "./geometry.js";
import { COLOR_SCHEMES } from "./palette.js";
import { boundsOf } from "./parts.js";

const BLOCK_M = 300;
const BLOCKS_PER_PAUSE = 6; // while building, let the page respond this often
const EDGES_UP_TO_M = 1000; // from the camera to what it looks at
const MAX_EDGE_RADIUS_M = 900;
const EDGE_COLOR = "#3a342a";
const SELECTED_COLOR = "#1236c9";

// The colors of a scheme as three numbers from 0 to 255, ready for the graphics card.
function linearColors(scheme) {
  return scheme.classes.map(({ color }) =>
    new THREE.Color(color)
      .convertSRGBToLinear()
      .toArray()
      .map((value) => value * 255),
  );
}

export class Buildings {
  #scene;
  #blocks = [];
  #scheme = COLOR_SCHEMES.material;
  #highlight = null;
  #material = new THREE.MeshLambertMaterial({ vertexColors: true });
  #edgeMaterial = new THREE.LineBasicMaterial({
    color: EDGE_COLOR,
    transparent: true,
    opacity: 0.5,
  });
  #selectedMaterial = new THREE.MeshLambertMaterial({
    color: SELECTED_COLOR,
    emissive: SELECTED_COLOR,
    emissiveIntensity: 0.35,
    // Draws over the same building in its normal color.
    polygonOffset: true,
    polygonOffsetFactor: -2,
    polygonOffsetUnits: -4,
  });

  constructor(scene) {
    this.#scene = scene;
  }

  // Build the city, starting with the blocks around a point. `onProgress` gets a share, 0 to 1.
  async build(parts, { x, y }, onProgress) {
    const distance = (block) => Math.hypot(block.x - x, block.y - y);
    const waiting = splitIntoBlocks(parts).sort((a, b) => distance(a) - distance(b));
    for (const [done, block] of waiting.entries()) {
      this.#buildBlock(block);
      if ((done + 1) % BLOCKS_PER_PAUSE === 0) {
        onProgress((done + 1) / waiting.length);
        await new Promise((resolve) => setTimeout(resolve));
      }
    }
  }

  #buildBlock(block) {
    const { geometry, starts } = buildGeometry(block.parts);
    const colors = new Uint8Array(geometry.attributes.position.array.length);
    geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3, true));
    block.starts = starts;
    block.mesh = new THREE.Mesh(geometry, this.#material);
    block.mesh.castShadow = true;
    block.mesh.receiveShadow = true;
    block.mesh.userData.block = block;
    this.#paint(block);
    this.#blocks.push(block);
    this.#scene.add(block.mesh);
  }

  // `name` is one of COLOR_SCHEMES.
  colorBy(name) {
    this.#scheme = COLOR_SCHEMES[name];
    for (const block of this.#blocks) this.#paint(block);
  }

  #paint(block) {
    const palette = linearColors(this.#scheme);
    const colors = block.mesh.geometry.attributes.color;
    block.parts.forEach((part, i) => {
      const color = palette[this.#scheme.classOf(part)];
      for (let vertex = block.starts[i]; vertex < block.starts[i + 1]; vertex++) {
        colors.setXYZ(vertex, ...color);
      }
    });
    colors.needsUpdate = true;
  }

  // Show one part in blue, or none.
  select(part) {
    if (this.#highlight) {
      this.#scene.remove(this.#highlight);
      this.#highlight.geometry.dispose();
      this.#highlight = null;
    }
    if (part) {
      this.#highlight = new THREE.Mesh(buildGeometry([part]).geometry, this.#selectedMaterial);
      this.#scene.add(this.#highlight);
    }
  }

  // Draw edges only on blocks near the middle of the view. Far away they would turn it gray.
  showEdgesNear({ x, y }, cameraDistance) {
    const radius = Math.min(cameraDistance * 1.3, MAX_EDGE_RADIUS_M);
    for (const block of this.#blocks) {
      const isNear =
        cameraDistance < EDGES_UP_TO_M && Math.hypot(block.x - x, block.y - y) < radius;
      if (isNear && !block.edges) {
        block.edges = new THREE.LineSegments(buildEdges(block.parts), this.#edgeMaterial);
        this.#scene.add(block.edges);
      }
      if (block.edges) block.edges.visible = isNear;
    }
  }

  // The first part that a ray hits, or null.
  partOn(raycaster) {
    const meshes = this.#blocks.map((block) => block.mesh);
    const [hit] = raycaster.intersectObjects(meshes, false);
    if (!hit) return null;
    const { parts, starts } = hit.object.userData.block;
    return parts[starts.findLastIndex((start) => start <= hit.face.a)];
  }
}

function splitIntoBlocks(parts) {
  const blocks = new Map();
  for (const part of parts) {
    const { left, top, right, bottom } = boundsOf(part);
    const column = Math.floor((left + right) / 2 / BLOCK_M);
    const row = Math.floor((top + bottom) / 2 / BLOCK_M);
    const key = `${column},${row}`;
    if (!blocks.has(key)) {
      const [x, y] = [(column + 0.5) * BLOCK_M, (row + 0.5) * BLOCK_M];
      blocks.set(key, { x, y, parts: [], starts: [], mesh: null, edges: null });
    }
    blocks.get(key).parts.push(part);
  }
  return [...blocks.values()];
}
