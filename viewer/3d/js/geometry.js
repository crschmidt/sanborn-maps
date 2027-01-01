// Turn building parts into triangles for the 3D view.
//
// In 3D, x is east, y is up and z is south. So a point (x, y) on the map is (x, height, y) here.

import * as THREE from "three";

const EDGE_LIFT_M = 0.03; // keeps roof edges from flickering against the roof

// Collects triangles, three corners at a time.
class TriangleList {
  positions = [];
  normals = [];

  get vertexCount() {
    return this.positions.length / 3;
  }

  // Each corner is [x, y, z]. The normal is the direction that the surface faces.
  add(corners, normal) {
    for (const corner of corners) {
      this.positions.push(...corner);
      this.normals.push(...normal);
    }
  }

  toGeometry() {
    // Normals only need one byte per direction, which saves a lot of memory over a whole city.
    const normals = this.normals.map((value) => Math.round(value * 127));
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.Float32BufferAttribute(this.positions, 3));
    geometry.setAttribute("normal", new THREE.Int8BufferAttribute(normals, 3, true));
    return geometry;
  }
}

// One geometry for many parts, which draws much faster than one for each. `starts` says where
// each part's corners begin, and ends with the total.
export function buildGeometry(parts) {
  const triangles = new TriangleList();
  const starts = [];
  for (const part of parts) {
    starts.push(triangles.vertexCount);
    addPart(triangles, part);
  }
  starts.push(triangles.vertexCount);
  return { geometry: triangles.toGeometry(), starts };
}

function addPart(triangles, part) {
  const [outer, ...courtyards] = part.rings.map(toPoints);
  const mansardTop = part.mansard?.top ? toPoints(part.mansard.top) : null;
  // Walls face the right way if the outer ring and the courtyards run in opposite directions.
  if (THREE.ShapeUtils.area(outer) > 0) {
    outer.reverse();
    mansardTop?.reverse();
  }
  for (const courtyard of courtyards) {
    if (THREE.ShapeUtils.area(courtyard) < 0) courtyard.reverse();
  }
  // A copy, because three.js drops the last point of a ring if it is the same as the first.
  addRoof(triangles, [...(mansardTop ?? outer)], courtyards, part.height);
  addWalls(triangles, outer, mansardTop ? part.mansard.base : part.height);
  for (const courtyard of courtyards) addWalls(triangles, courtyard, part.height);
  if (mansardTop) addSlopes(triangles, outer, mansardTop, part.mansard.base, part.height);
  if (part.spireHeight) addSpire(triangles, outer, part.height, part.spireHeight);
}

function toPoints(ring) {
  const points = [];
  for (let i = 0; i < ring.length; i += 2) points.push(new THREE.Vector2(ring[i], ring[i + 1]));
  return points;
}

function addRoof(triangles, outer, courtyards, height) {
  const points = [outer, ...courtyards].flat();
  for (const corners of THREE.ShapeUtils.triangulateShape(outer, courtyards)) {
    const [a, b, c] = corners.map((corner) => points[corner]);
    const facesUp = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x) < 0;
    const inOrder = facesUp ? [a, b, c] : [a, c, b];
    triangles.add(
      inOrder.map((point) => [point.x, height, point.y]),
      [0, 1, 0],
    );
  }
}

function addWalls(triangles, ring, height) {
  ring.forEach((start, i) => {
    const end = ring[(i + 1) % ring.length];
    const length = start.distanceTo(end) || 1;
    const outward = [-(end.y - start.y) / length, 0, (end.x - start.x) / length];
    const startLow = [start.x, 0, start.y];
    const startHigh = [start.x, height, start.y];
    const endLow = [end.x, 0, end.y];
    const endHigh = [end.x, height, end.y];
    triangles.add([startLow, endLow, endHigh], outward);
    triangles.add([startLow, endHigh, startHigh], outward);
  });
}

// The steep sides of a French roof, from the top of the walls to the smaller flat top.
function addSlopes(triangles, outer, top, base, height) {
  outer.forEach((start, i) => {
    const next = (i + 1) % outer.length;
    const startLow = new THREE.Vector3(start.x, base, start.y);
    const endLow = new THREE.Vector3(outer[next].x, base, outer[next].y);
    const startHigh = new THREE.Vector3(top[i].x, height, top[i].y);
    const endHigh = new THREE.Vector3(top[next].x, height, top[next].y);
    addFacing(triangles, startLow, endLow, endHigh);
    addFacing(triangles, startLow, endHigh, startHigh);
  });
}

// One triangle, facing the side from which its corners run counterclockwise.
function addFacing(triangles, a, b, c) {
  const normal = b.clone().sub(a).cross(c.clone().sub(a)).normalize();
  triangles.add([a.toArray(), b.toArray(), c.toArray()], normal.toArray());
}

// A pyramid from the top of the walls to a point above their middle.
function addSpire(triangles, ring, height, spireHeight) {
  const middle = new THREE.Vector2();
  for (const point of ring) middle.addScaledVector(point, 1 / ring.length);
  const tip = new THREE.Vector3(middle.x, spireHeight, middle.y);
  ring.forEach((point, i) => {
    const next = ring[(i + 1) % ring.length];
    const start = new THREE.Vector3(point.x, height, point.y);
    const end = new THREE.Vector3(next.x, height, next.y);
    const outward = end.clone().sub(start).cross(tip.clone().sub(start)).normalize();
    triangles.add([start.toArray(), end.toArray(), tip.toArray()], outward.toArray());
  });
}

// Lines along the roof edges and up the corners.
export function buildEdges(parts) {
  const positions = [];
  for (const part of parts) {
    part.rings.forEach((ring, number) => {
      const mansard = number === 0 && part.mansard?.top ? part.mansard : null;
      const top = mansard?.top ?? ring;
      const wallHeight = mansard?.base ?? part.height;
      addOutline(positions, top, part.height + EDGE_LIFT_M);
      if (mansard) addOutline(positions, ring, wallHeight + EDGE_LIFT_M);
      for (let i = 0; i < ring.length; i += 2) {
        const [x, y] = [ring[i], ring[i + 1]];
        positions.push(x, 0, y, x, wallHeight, y);
        if (mansard) positions.push(x, wallHeight, y, top[i], part.height, top[i + 1]);
      }
    });
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  return geometry;
}

function addOutline(positions, ring, height) {
  let previous = ring.length - 2;
  for (let i = 0; i < ring.length; i += 2) {
    positions.push(ring[previous], height, ring[previous + 1], ring[i], height, ring[i + 1]);
    previous = i;
  }
}
