/* 3D heart twin: a healthy reference heart beside the patient's current heart.

   The default view is a textured heart surface (models/heart_surface.glb, by neshallads).
   It is one mesh, so atria and ventricles are marked on it by position, approximately.
   "See inside" switches to the Human Reference Atlas heart (models/heart.glb), which has real
   chambers and valves. Both are CC BY 4.0, see models/ATTRIBUTION.md. Neither is the patient's
   own anatomy: a single-lead ECG carries rhythm and timing only.

   Heart3D.create(canvas) -> { render(state), setInside(bool) } or null when WebGL is unavailable.
   state = { t, rhythm, off, still, hr, refHr, beats:[{t, rr, type:"n"|"v"}] }   (times in seconds)
*/
(function () {
  "use strict";
  if (!window.THREE) return;
  THREE.ColorManagement.legacyMode = false;   // treat colour values as sRGB

  const INFO = {
    normal: ["Normal conduction",
      "The SA node fires, both atria squeeze, the signal pauses at the AV node, then both ventricles squeeze."],
    af: ["Atria are quivering",
      "No organised signal from the SA node. Chaotic wavelets make the atria (amber) tremble instead of squeezing, and the ventricles beat at irregular intervals. Blood can pool and clot in the atria."],
    pvc: ["Extra beats from the ventricle",
      "A spot in the left ventricle (amber) sometimes fires early, before the atria. That squeeze is weak and uneven, and a pause follows."],
    brady: ["Slow pacemaker",
      "The sequence is normal but the SA node (amber) fires too slowly, so less blood is pumped each minute."],
    lqt: ["Slow electrical recovery",
      "The ventricles (amber) take longer than normal to reset after each beat, which raises the risk of a dangerous rhythm."],
    off: ["No signal", "The device is offline, so the current state of this heart is unknown."]
  };

  const V = (x, y, z) => new THREE.Vector3(x, y, z);
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  // 0 -> 1 -> 0 pulse starting at 0, peaking after `rise`, gone after `rise + fall`
  const pulse = (x, rise, fall) =>
    x <= 0 || x >= rise + fall ? 0 : x < rise ? Math.sin((x / rise) * Math.PI / 2) : (1 + Math.cos(((x - rise) / fall) * Math.PI)) / 2;

  const AMBER = new THREE.Color(0xf09010), BLACK = new THREE.Color(0x000000);
  const WHITE = new THREE.Color(0xffffff), GREY = new THREE.Color(0x8a8a8a);
  const MODEL_URL = "models/heart.glb", SCALE = 23;

  /* Minimal reader for this model: binary glTF, float positions and normals, 16/32-bit indices */
  function parseGLB(buf) {
    const dv = new DataView(buf), jsonLen = dv.getUint32(12, true);
    const gltf = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 20, jsonLen)));
    const bin = 28 + jsonLen;
    const read = (index, Type, size) => {
      const a = gltf.accessors[index], view = gltf.bufferViews[a.bufferView];
      const offset = bin + (view.byteOffset || 0) + (a.byteOffset || 0);
      return new Type(buf.slice(offset, offset + a.count * size * Type.BYTES_PER_ELEMENT));
    };
    const meshes = {};
    gltf.nodes.forEach(node => {
      if (node.mesh === undefined) return;
      const p = gltf.meshes[node.mesh].primitives[0], g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(read(p.attributes.POSITION, Float32Array, 3), 3));
      g.setAttribute("normal", new THREE.BufferAttribute(read(p.attributes.NORMAL, Float32Array, 3), 3));
      const wide = gltf.accessors[p.indices].componentType === 5125;
      g.setIndex(new THREE.BufferAttribute(read(p.indices, wide ? Uint32Array : Uint16Array, 1), 1));
      meshes[node.name.replace("VH_M_", "")] = g;
    });
    return meshes;
  }

  const curve = pts => new THREE.CatmullRomCurve3(pts.map(p => p.isVector3 ? p : V(...p)));

  const centre = g => { g.computeBoundingBox(); return g.boundingBox.getCenter(new THREE.Vector3()); };
  // Vertex of a geometry that scores highest
  function extreme(g, score) {
    const pos = g.attributes.position, v = new THREE.Vector3(), best = new THREE.Vector3();
    let top = -Infinity;
    for (let i = 0; i < pos.count; i++) {
      v.fromBufferAttribute(pos, i);
      const k = score(v);
      if (k > top) { top = k; best.copy(v); }
    }
    return best;
  }

  const noise = (x, y, z) =>
    (Math.sin(x * 11.3 + Math.sin(y * 7.1) * 2) + Math.sin(y * 13.7 + Math.sin(z * 9.2) * 2) + Math.sin(z * 12.1 + Math.sin(x * 8.4) * 2)) / 3;

  /* Mottled muscle colour with fat along the grooves where the coronary vessels run */
  function tint(g, base, fatPoints) {
    const pos = g.attributes.position, col = new Float32Array(pos.count * 3);
    const flesh = new THREE.Color(base), dark = flesh.clone().multiplyScalar(0.62), fat = new THREE.Color(0xd9b56a);
    const c = new THREE.Color(), v = new THREE.Vector3();
    for (let i = 0; i < pos.count; i++) {
      v.fromBufferAttribute(pos, i);
      c.copy(flesh).lerp(dark, clamp(0.45 + 0.8 * noise(v.x * 2.2, v.y * 2.2, v.z * 2.2) + 0.25 * noise(v.x * 9, v.y * 3, v.z * 9), 0, 1));
      if (fatPoints) {
        let near = Infinity;
        for (const p of fatPoints) near = Math.min(near, v.distanceToSquared(p));
        const edge = 0.15 + 0.07 * noise(v.x * 6, v.y * 6, v.z * 6);
        c.lerp(fat, 0.85 * clamp((edge - Math.sqrt(near)) / 0.08, 0, 1));
      }
      col.set([c.r, c.g, c.b], i * 3);
    }
    g.setAttribute("color", new THREE.BufferAttribute(col, 3));
  }

  /* Tube that narrows from r0 to r1 */
  function vessel(path, r0, r1, material) {
    const seg = 60, sides = 16, g = new THREE.TubeGeometry(path, seg, 1, sides, false), pos = g.attributes.position;
    const v = new THREE.Vector3();
    for (let i = 0; i <= seg; i++) {
      const c = path.getPointAt(i / seg), r = r0 + (r1 - r0) * i / seg;
      for (let j = 0; j <= sides; j++) {
        const k = i * (sides + 1) + j;
        v.fromBufferAttribute(pos, k).sub(c).multiplyScalar(r).add(c);
        pos.setXYZ(k, v.x, v.y, v.z);
      }
    }
    return new THREE.Mesh(g, material);
  }

  const wet = opts => new THREE.MeshPhysicalMaterial(Object.assign(
    { roughness: 0.5, metalness: 0, clearcoat: 0.45, clearcoatRoughness: 0.35 }, opts));

  /* Work shared by both hearts: place the model in the scene and derive landmarks from its anatomy */
  function prepare(buf) {
    const m = parseGLB(buf);
    const all = new THREE.Box3();
    Object.values(m).forEach(g => { g.computeBoundingBox(); all.union(g.boundingBox); });
    const mid = all.getCenter(new THREE.Vector3());
    Object.values(m).forEach(g => { g.translate(-mid.x, -mid.y, -mid.z); g.scale(SCALE, SCALE, SCALE); g.computeBoundingSphere(); });

    const lv = m.heart_left_ventricle, rv = m.heart_right_ventricle, la = m.left_cardiac_atrium, ra = m.right_cardiac_atrium;
    const mitral = centre(m.mitral_valve), tricuspid = centre(m.tricuspid_valve);
    const aortic = centre(m.aortic_valve), pulmonary = centre(m.pulmonary_valve);
    const base = mitral.clone().add(tricuspid).multiplyScalar(0.5);
    const apex = extreme(lv, v => v.distanceTo(base));
    const axis = apex.clone().sub(base);

    // Points on the outer surface, found by casting a ray inwards towards the long axis
    const ray = new THREE.Raycaster(), solid = new THREE.MeshBasicMaterial({ side: THREE.DoubleSide });
    const shell = [lv, rv, la, ra].map(g => new THREE.Mesh(g, solid));
    const onSurface = (target, lift) => {
      const t = clamp(target.clone().sub(base).dot(axis) / axis.lengthSq(), -0.2, 0.95);
      const core = base.clone().addScaledVector(axis, t);
      const out = target.clone().sub(core).normalize();
      ray.set(core.clone().addScaledVector(out, 8), out.clone().negate());
      const hit = ray.intersectObjects(shell, false)[0];
      return hit ? hit.point.addScaledVector(out, lift) : target.clone();
    };
    // A vessel lying on the surface between guide points
    const groove = (guides, lift) => {
      const rough = curve(guides), pts = [];
      for (let i = 0; i <= 18; i++) pts.push(onSurface(rough.getPoint(i / 18), lift));
      return curve(pts);
    };

    const septum = m.interventricular_septum;
    const front = t => extreme(septum, v => {   // anterior edge of the septum at height t along the long axis
      const u = v.clone().sub(base).dot(axis) / axis.lengthSq();
      return v.z - 6 * Math.abs(u - t);
    }).add(V(0, 0, 0.25));
    const back = t => extreme(septum, v => {
      const u = v.clone().sub(base).dot(axis) / axis.lengthSq();
      return -v.z - 6 * Math.abs(u - t);
    }).add(V(0, 0, -0.25));

    const rightMargin = extreme(rv, v => -v.x - 0.4 * v.y);
    const leftMargin = extreme(lv, v => v.x + 0.2 * v.y);
    const coronary = [
      { r: 0.05, path: groove([aortic.clone().add(V(0.25, 0, 0.1)), front(0.12), front(0.4), front(0.65), front(0.88), apex], 0.015) },   // LAD
      { r: 0.045, path: groove([aortic.clone().add(V(-0.1, -0.05, 0.4)), tricuspid.clone().add(V(-0.3, 0.2, 0.7)), tricuspid.clone().add(V(-0.8, -0.1, 0)), tricuspid.clone().add(V(-0.3, -0.4, -0.7)), back(0.15)], 0.015) }, // right coronary
      { r: 0.04, path: groove([aortic.clone().add(V(0.25, 0, 0.1)), mitral.clone().add(V(0.8, 0.25, 0.3)), mitral.clone().add(V(0.7, 0.05, -0.4)), mitral.clone().add(V(0, 0, -0.9))], 0.015) },  // circumflex
      { r: 0.035, path: groove([back(0.15), back(0.4), back(0.65), apex], 0.012) },                                                      // posterior descending
      { r: 0.025, path: groove([front(0.25), leftMargin.clone().lerp(front(0.55), 0.5), leftMargin.clone().lerp(apex, 0.55)], 0.012) },  // diagonal
      { r: 0.025, path: groove([tricuspid.clone().add(V(-0.8, -0.1, 0.2)), rightMargin.clone().lerp(apex, 0.3), rightMargin.clone().lerp(apex, 0.65)], 0.012) } // marginal
    ];
    const fatPoints = coronary.slice(0, 4).flatMap(c => c.path.getPoints(50));

    tint(lv, 0xa83a3e, fatPoints);
    tint(rv, 0xa3434a, fatPoints);
    tint(la, 0xb05a5e, fatPoints);
    tint(ra, 0x9a5260, fatPoints);
    tint(septum, 0x8c3036);
    Object.keys(m).filter(k => k.startsWith("papillary")).forEach(k => tint(m[k], 0xb2555a));

    // Conduction system, placed on this anatomy
    const SA = extreme(ra, v => v.y - 0.45 * v.x);
    const AVN = tricuspid.clone().lerp(mitral, 0.4).add(V(0, 0.06, -0.1));
    const inner = (g, p, k) => p.clone().lerp(centre(g), k);
    const septal = t => base.clone().addScaledVector(axis, t).lerp(extreme(septum, v => -v.distanceTo(base.clone().addScaledVector(axis, t))), 0.7);
    const lvApex = inner(lv, apex, 0.12), rvApex = inner(rv, extreme(rv, v => v.clone().sub(base).dot(axis)), 0.12);
    const wires = {
      atrial: [
        curve([SA, inner(ra, extreme(ra, v => v.z - Math.abs(v.y - (SA.y + AVN.y) / 2)), 0.15), AVN]),
        curve([SA, SA.clone().lerp(centre(la), 0.5).add(V(0, 0.25, 0.15)), centre(la).add(V(0.1, 0.15, 0.2))])
      ],
      his: [curve([AVN, septal(0.08), septal(0.2)])],
      ventricular: [
        curve([septal(0.2), septal(0.55), lvApex, inner(lv, leftMargin.clone().lerp(apex, 0.4), 0.15), inner(lv, leftMargin, 0.18)]),
        curve([septal(0.2), septal(0.5), rvApex, inner(rv, rightMargin.clone().lerp(apex, 0.45), 0.15), inner(rv, rightMargin, 0.2)])
      ]
    };

    const focus = onSurface(leftMargin.clone().lerp(apex, 0.45), 0.04);
    return { m, mitral, tricuspid, aortic, pulmonary, base, coronary, wires, SA, AVN, focus,
             la: centre(la), ra: centre(ra), raTop: extreme(ra, v => v.y), raLow: extreme(ra, v => -v.y - v.z), laMesh: la };
  }

  /* Viewed from the front: the patient's right side is on the viewer's left. */
  function buildHeart(a) {
    const root = new THREE.Group(), parts = {}, walls = [];
    const muscle = (g, own) => {
      const mesh = new THREE.Mesh(own ? g.clone() : g, wet({ vertexColors: true, side: THREE.DoubleSide }));
      walls.push(mesh);
      return mesh;
    };
    const ventricles = new THREE.Group();
    parts.lv = muscle(a.m.heart_left_ventricle);
    parts.rv = muscle(a.m.heart_right_ventricle);
    const septum = muscle(a.m.interventricular_septum);
    ventricles.add(parts.lv, parts.rv, septum);
    Object.keys(a.m).filter(k => k.startsWith("papillary")).forEach(k =>
      ventricles.add(new THREE.Mesh(a.m[k], wet({ vertexColors: true }))));

    // Coronary arteries (red) with the great cardiac veins (blue) beside them
    const artery = wet({ color: 0xb5202c }), vein = wet({ color: 0x41558c });
    a.coronary.forEach((c, i) => {
      // vessels 1 and 2 run in the groove below the atria, which stays still while the ventricles squeeze
      const group = i === 1 || i === 2 ? root : ventricles;
      group.add(vessel(c.path, c.r, c.r * 0.3, artery));
      if (i < 4) {
        const side = curve(c.path.getPoints(16).map(p => p.clone().add(V(0.06, 0.03, 0))));
        group.add(vessel(side, c.r * 0.5, c.r * 0.8, vein));
      }
    });

    parts.ra = muscle(a.m.right_cardiac_atrium, true);    // own copies so one heart can quiver alone
    parts.la = muscle(a.m.left_cardiac_atrium, true);
    [parts.ra, parts.la].forEach(p => { p.userData.rest = Float32Array.from(p.geometry.attributes.position.array); });

    const valve = wet({ color: 0xe8d2bd, side: THREE.DoubleSide, roughness: 0.65 });
    ["mitral_valve", "tricuspid_valve", "aortic_valve", "pulmonary_valve"].forEach(k => root.add(new THREE.Mesh(a.m[k], valve)));

    // Great vessels
    const aortaMat = wet({ color: 0xc4505a }), pulmMat = wet({ color: 0x6c78ac }), cavaMat = wet({ color: 0x55639c }), pvMat = wet({ color: 0xb8606c });
    const ao = a.aortic, pa = a.pulmonary, at = (p, x, y, z) => p.clone().add(V(x, y, z));
    const arch = curve([at(ao, 0, -0.05, 0), at(ao, -0.18, 0.55, 0.05), at(ao, -0.15, 1.15, -0.05), at(ao, 0.2, 1.42, -0.4),
                        at(ao, 0.55, 1.2, -0.85), at(ao, 0.6, 0.55, -1.15), at(ao, 0.55, -0.9, -1.25)]);
    const trunk = curve([at(pa, 0, -0.06, 0), at(pa, 0.1, 0.4, -0.08), at(pa, 0.22, 0.68, -0.35)]);
    const fork = trunk.getPointAt(1);
    const raTop = a.raTop, raLow = a.raLow;
    root.add(
      vessel(arch, 0.27, 0.2, aortaMat),
      vessel(curve([arch.getPointAt(0.38), at(arch.getPointAt(0.38), -0.28, 0.4, 0.02), at(arch.getPointAt(0.38), -0.4, 0.72, 0)]), 0.12, 0.09, aortaMat),
      vessel(curve([arch.getPointAt(0.45), at(arch.getPointAt(0.45), -0.02, 0.45, 0), at(arch.getPointAt(0.45), -0.02, 0.8, -0.02)]), 0.09, 0.07, aortaMat),
      vessel(curve([arch.getPointAt(0.52), at(arch.getPointAt(0.52), 0.16, 0.42, -0.03), at(arch.getPointAt(0.52), 0.3, 0.74, -0.05)]), 0.1, 0.08, aortaMat),
      vessel(trunk, 0.27, 0.24, pulmMat),
      vessel(curve([fork, at(fork, 0.4, 0.06, -0.2), at(fork, 0.95, 0.05, -0.3)]), 0.18, 0.13, pulmMat),
      vessel(curve([fork, at(fork, -0.45, -0.02, -0.4), at(fork, -1.3, 0, -0.45)]), 0.18, 0.13, pulmMat),
      vessel(curve([at(raTop, 0.04, -0.2, 0), at(raTop, -0.02, 0.45, -0.03), at(raTop, 0, 1.0, -0.05)]), 0.2, 0.17, cavaMat),
      vessel(curve([at(raLow, 0.1, 0.15, 0.05), at(raLow, 0, -0.25, -0.05), at(raLow, -0.03, -0.62, -0.1)]), 0.23, 0.2, cavaMat)
    );
    [[1, 0.2], [1, -0.18], [-1, 0.2], [-1, -0.18]].forEach(([side, dy]) => {
      const from = extreme(a.laMesh, v => side * v.x - v.z - 3 * Math.abs(v.y - a.la.y - dy)).lerp(a.la, 0.12);
      root.add(vessel(curve([from, at(from, side * 0.3, dy * 0.3, -0.16), at(from, side * 0.65, dy * 0.7, -0.25)]), 0.11, 0.085, pvMat));
    });

    const marks = conduction(root, a.wires, a.SA, a.AVN, a.focus);
    ventricles.add(marks.focus, marks.ring);               // the ectopic spot moves with the wall
    root.add(ventricles, parts.ra, parts.la);

    const h = Object.assign({ root, ventricles, parts, walls, wires: a.wires, base: a.base, raC: a.ra, laC: a.la }, marks);
    h.animate = sig => animateAtlas(h, sig);
    return h;
  }

  /* Conduction system, drawn over the muscle so it stays visible, plus the moving markers */
  function conduction(root, wires, SA, AVN, spot) {
    const overlay = m => Object.assign(m, { depthTest: false, depthWrite: false, transparent: true });
    const wireMat = overlay(new THREE.MeshBasicMaterial({ color: 0xffe27a, opacity: 0.4 }));
    Object.values(wires).flat().forEach(c => {
      const w = new THREE.Mesh(new THREE.TubeGeometry(c, 50, 0.013, 6, false), wireMat);
      w.renderOrder = 5;
      root.add(w);
    });
    const dot = (r, color) => {
      const d = new THREE.Mesh(new THREE.SphereGeometry(r, 16, 12), overlay(new THREE.MeshBasicMaterial({ color })));
      d.renderOrder = 6;
      return d;
    };
    const sa = dot(0.075, 0xffd54a); sa.position.copy(SA);
    const av = dot(0.055, 0xffd54a); av.position.copy(AVN);
    const focus = dot(0.085, 0xff8a00); focus.position.copy(spot);
    const ring = new THREE.Mesh(new THREE.SphereGeometry(1, 24, 18),
      new THREE.MeshBasicMaterial({ color: 0xff8a00, transparent: true, opacity: 0, depthWrite: false }));
    ring.position.copy(spot);
    const sparks = Array.from({ length: 6 }, () => dot(0.05, 0xffffff));
    const wavelets = Array.from({ length: 16 }, () => dot(0.035, 0xffb020));
    root.add(sa, av, focus, ring, ...sparks, ...wavelets);
    return { sa, av, focus, ring, sparks, wavelets };
  }

  /* ---------- textured surface heart ---------- */
  const SURFACE_URL = "models/heart_surface.glb";
  const smooth = (a, b, x) => { const k = clamp((x - a) / (b - a), 0, 1); return k * k * (3 - 2 * k); };

  async function loadSurface(buf) {
    const dv = new DataView(buf), jsonLen = dv.getUint32(12, true);
    const gltf = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 20, jsonLen)));
    const bin = 28 + jsonLen;
    const read = (index, Type, size) => {
      const a = gltf.accessors[index], view = gltf.bufferViews[a.bufferView];
      const offset = bin + (view.byteOffset || 0) + (a.byteOffset || 0);
      return new Type(buf.slice(offset, offset + a.count * size * Type.BYTES_PER_ELEMENT));
    };
    const prim = gltf.meshes[0].primitives[0], g = new THREE.BufferGeometry();
    [["position", "POSITION", 3], ["normal", "NORMAL", 3], ["tangent", "TANGENT", 4], ["uv", "TEXCOORD_0", 2]].forEach(([name, key, size]) =>
      g.setAttribute(name, new THREE.BufferAttribute(read(prim.attributes[key], Float32Array, size), size)));
    g.setIndex(new THREE.BufferAttribute(read(prim.indices, Uint32Array, 1), 1));

    // apply the file's node transforms, then centre and size the heart for this scene
    const matrix = new THREE.Matrix4();
    for (let i = gltf.scenes[gltf.scene || 0].nodes[0]; i !== undefined; i = (gltf.nodes[i].children || [])[0])
      if (gltf.nodes[i].matrix) matrix.multiply(new THREE.Matrix4().fromArray(gltf.nodes[i].matrix));
    g.applyMatrix4(matrix);
    g.computeBoundingBox();
    const mid = g.boundingBox.getCenter(new THREE.Vector3()), k = 3.4 / g.boundingBox.getSize(new THREE.Vector3()).y;
    g.translate(-mid.x, -mid.y, -mid.z);
    g.scale(k, k, k);
    g.computeBoundingSphere();

    const texture = async (info, colour) => {
      const image = gltf.images[gltf.textures[info.index].source], view = gltf.bufferViews[image.bufferView];
      const blob = new Blob([new Uint8Array(buf, bin + (view.byteOffset || 0), view.byteLength)], { type: image.mimeType });
      const t = new THREE.Texture(await createImageBitmap(blob));
      Object.assign(t, { flipY: false, wrapS: THREE.RepeatWrapping, wrapT: THREE.RepeatWrapping, anisotropy: 4, needsUpdate: true });
      if (colour) t.encoding = THREE.sRGBEncoding;
      return t;
    };
    const m = gltf.materials[prim.material];
    const [map, normalMap] = await Promise.all([texture(m.pbrMetallicRoughness.baseColorTexture, true), texture(m.normalTexture)]);

    // How strongly each vertex belongs to the atria and to the ventricles (the great vessels belong to neither)
    const pos = g.attributes.position, region = new Float32Array(pos.count * 2);
    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i);
      const band = smooth(-0.05, 0.3, y) * (1 - smooth(0.85, 1.1, y));
      const side = Math.max(smooth(-0.3, -0.6, x), smooth(0.0, -0.35, z), smooth(0.55, 0.85, x) * smooth(0.35, 0.0, z));
      region.set([band * side, smooth(0.35, -0.05, y)], i * 2);
    }
    g.setAttribute("region", new THREE.BufferAttribute(region, 2));

    // Points on the front surface, for the conduction system
    const ray = new THREE.Raycaster(), probe = new THREE.Mesh(g, new THREE.MeshBasicMaterial({ side: THREE.DoubleSide }));
    const front = (x, y) => {
      ray.set(V(x, y, 6), V(0, 0, -1));
      const hit = ray.intersectObject(probe)[0];
      return hit ? hit.point.add(V(0, 0, 0.03)) : V(x, y, 0.4);
    };
    const SA = front(-0.62, 0.8), AVN = front(-0.15, 0.2), top = front(0.02, -0.05);
    const wires = {
      atrial: [curve([SA, front(-0.6, 0.45), AVN]), curve([SA, front(-0.15, 0.7), front(0.55, 0.55)])],
      his: [curve([AVN, top])],
      ventricular: [
        curve([top, front(0.18, -0.6), front(0.28, -1.2), front(0.55, -1.0), front(0.72, -0.45)]),
        curve([top, front(-0.1, -0.6), front(0.05, -1.15), front(-0.35, -0.85), front(-0.65, -0.35)])
      ]
    };
    return { g, map, normalMap, wires, SA, AVN, focus: front(0.62, -0.6) };
  }

  function buildSurface(a) {
    const root = new THREE.Group(), g = a.g.clone();
    const uniforms = { uAtria: { value: 0 }, uVent: { value: 0 }, uGrey: { value: 0 } };
    const material = new THREE.MeshPhysicalMaterial({
      map: a.map, normalMap: a.normalMap, side: THREE.DoubleSide, roughness: 0.48, metalness: 0, clearcoat: 0.35, clearcoatRoughness: 0.4
    });
    material.onBeforeCompile = shader => {
      Object.assign(shader.uniforms, uniforms);
      shader.vertexShader = "attribute vec2 region;\nvarying vec2 vRegion;\n" +
        shader.vertexShader.replace("#include <begin_vertex>", "#include <begin_vertex>\nvRegion = region;");
      shader.fragmentShader = "varying vec2 vRegion;\nuniform float uAtria, uVent, uGrey;\n" + shader.fragmentShader
        .replace("#include <map_fragment>", "#include <map_fragment>\ndiffuseColor.rgb = mix(diffuseColor.rgb, vec3(dot(diffuseColor.rgb, vec3(0.3, 0.6, 0.1))), uGrey);")
        .replace("#include <emissivemap_fragment>", "#include <emissivemap_fragment>\ntotalEmissiveRadiance += vec3(0.9, 0.33, 0.0) * clamp(vRegion.x * uAtria + vRegion.y * uVent, 0.0, 1.0) * 0.5;");
    };
    root.add(new THREE.Mesh(g, material));
    const marks = conduction(root, a.wires, a.SA, a.AVN, a.focus);

    const rest = a.g.attributes.position.array, normal = a.g.attributes.normal.array, region = a.g.attributes.region.array;
    const base = V(0, 0.2, 0), raC = V(-0.55, 0.55, 0.15), laC = V(0.35, 0.5, -0.4);
    let moved = false;
    function animate({ t, rhythm, off, still, atria, vent, ectopic, recovery }) {
      const af = rhythm === "af" && !off && !still;
      uniforms.uGrey.value = off ? 1 : 0;
      uniforms.uAtria.value = off || rhythm !== "af" ? 0 : 0.75 + (still ? 0 : 0.25 * Math.sin(t * 13));
      uniforms.uVent.value = off ? 0 : Math.max(rhythm === "lqt" ? 0.2 + 0.7 * recovery : 0, 0.8 * ectopic);
      marks.focus.position.copy(a.focus).sub(base).multiplyScalar(1 - 0.09 * vent).add(base);
      marks.ring.position.copy(marks.focus.position);

      const active = af || atria > 0.001 || vent > 0.001 || ectopic > 0.001;
      if (!active && !moved) return;
      moved = active;
      const out = g.attributes.position.array;
      for (let i = 0, j = 0; i < out.length; i += 3, j += 2) {
        const x = rest[i], y = rest[i + 1], z = rest[i + 2], wa = region[j], wv = region[j + 1];
        const c = x < 0 ? raC : laC, ka = 0.11 * atria * wa, kv = wv * (0.12 * vent + 0.04 * ectopic);
        let dx = -(x - base.x) * kv - (x - c.x) * ka + 0.09 * ectopic * wv * (base.y - y);   // ectopic beats twist to one side
        let dy = -(y - base.y) * kv * 0.8 - (y - c.y) * ka;
        let dz = -(z - base.z) * kv - (z - c.z) * ka;
        if (af && wa > 0) {
          const q = 0.05 * wa * (Math.sin(13 * x + t * 41) + Math.sin(15 * y - t * 33) + Math.sin(17 * z + t * 29)) / 3;
          dx += normal[i] * q; dy += normal[i + 1] * q; dz += normal[i + 2] * q;
        }
        out[i] = x + dx; out[i + 1] = y + dy; out[i + 2] = z + dz;
      }
      g.attributes.position.needsUpdate = true;
    }
    return Object.assign({ root, wires: a.wires, raC, laC, animate }, marks);
  }

  /* Fine tremor of an atrium: small random-looking waves along each vertex normal */
  function quiver(mesh, t, amount) {
    const pos = mesh.geometry.attributes.position, rest = mesh.userData.rest;
    for (let i = 0; i < pos.count; i++) {
      const x = rest[i * 3], y = rest[i * 3 + 1], z = rest[i * 3 + 2];
      const k = amount * (Math.sin(13 * x + t * 41) + Math.sin(15 * y - t * 33) + Math.sin(17 * z + t * 29)) / 3;
      pos.setXYZ(i, x + k, y + k, z + k);
    }
    pos.needsUpdate = true;
    mesh.geometry.computeVertexNormals();
    mesh.userData.quivering = amount > 0;
  }

  // Contract a chamber about a fixed point so it stays attached to its neighbours
  function squeeze(obj, centre, sx, sy, sz) {
    obj.scale.set(sx, sy, sz);
    obj.position.set(centre[0] * (1 - sx), centre[1] * (1 - sy), centre[2] * (1 - sz));
  }

  function paint(mesh, glow, grey) {
    mesh.material.color.copy(grey ? GREY : WHITE);
    mesh.material.emissive.copy(BLACK).lerp(AMBER, grey ? 0 : clamp(glow, 0, 1) * 0.55);
  }

  function animateAtlas(h, { t, rhythm, off, still, atria, vent, ectopic, recovery }) {
    const af = rhythm === "af", p = h.parts;
    const s = 1 - 0.11 * vent, sy = 1 - 0.09 * vent;
    squeeze(h.ventricles, h.base.toArray(), s - 0.04 * ectopic, sy - 0.015 * ectopic, s);
    h.ventricles.rotation.z = 0.07 * ectopic;   // lopsided contraction
    const a = 1 - 0.1 * atria;
    squeeze(p.ra, h.raC.clone().lerp(h.base, 0.5).toArray(), a, a, a);
    squeeze(p.la, h.laC.clone().lerp(h.base, 0.5).toArray(), a, a, a);

    if (af && !off && !still) { quiver(p.ra, t, 0.035); quiver(p.la, t + 3, 0.035); }
    else if (p.ra.userData.quivering || p.la.userData.quivering) { quiver(p.ra, 0, 0); quiver(p.la, 0, 0); }

    const atrialGlow = off ? 0 : af ? 0.55 + (still ? 0 : 0.2 * Math.sin(t * 13)) : 0;
    paint(p.ra, atrialGlow, off); paint(p.la, atrialGlow, off);
    const ventGlow = rhythm === "lqt" ? 0.2 + 0.7 * recovery : 0;
    paint(p.lv, Math.max(ventGlow, ectopic), off); paint(p.rv, Math.max(ventGlow, ectopic * 0.5), off);
  }

  /* Pose one heart for time t */
  function pose(h, t, rhythm, beats, off, still) {
    const lqt = rhythm === "lqt", af = rhythm === "af";
    let atria = 0, vent = 0, ectopic = 0, recovery = 0, sinus = 0, flash = 0;
    const sparks = [];
    const along = (path, x) => { if (x >= 0 && x <= 1) h.wires[path].forEach(c => sparks.push(c.getPointAt(x))); };

    if (!off && !still) for (const b of beats) {
      const x = t - b.t;                      // seconds since this beat's R wave
      if (x < -0.4 || x > 1) continue;
      if (b.type === "v") {                   // ectopic beat: starts in the ventricle wall, no atrial squeeze
        ectopic = Math.max(ectopic, pulse(x + 0.06, 0.12, 0.3));
        flash = Math.max(flash, x > -0.06 && x < 0.3 ? (x + 0.06) / 0.36 : 0);
        continue;
      }
      if (!af) {
        atria = Math.max(atria, pulse(x + 0.17, 0.09, 0.12));
        sinus = Math.max(sinus, pulse(x + 0.22, 0.04, 0.1));
        along("atrial", (x + 0.2) / 0.1);
      }
      along("his", (x + 0.07) / 0.05);
      along("ventricular", (x + 0.02) / 0.1);
      vent = Math.max(vent, pulse(x, 0.14, lqt ? 0.46 : 0.26));
      if (lqt) recovery = Math.max(recovery, pulse(x - 0.1, 0.15, 0.4));
    }

    h.animate({ t, rhythm, off, still, atria, vent, ectopic, recovery });

    h.sa.visible = !af;
    h.sa.material.color.set(off ? 0x999999 : rhythm === "brady" ? 0xff8a00 : 0xffd54a);
    h.sa.scale.setScalar((rhythm === "brady" ? 1.35 : 1) * (1 + 0.8 * sinus));
    h.av.material.color.set(off ? 0x999999 : 0xffd54a);
    h.focus.visible = !off && rhythm === "pvc";
    h.focus.scale.setScalar(1 + 0.5 * ectopic);
    h.ring.visible = h.focus.visible && flash > 0;
    h.ring.scale.setScalar(0.1 + flash * 0.7);
    h.ring.material.opacity = 0.45 * (1 - flash);

    h.sparks.forEach((m, i) => { m.visible = i < sparks.length; if (m.visible) m.position.copy(sparks[i]); });
    h.wavelets.forEach((m, i) => {
      m.visible = af && !off;
      if (!m.visible) return;
      const c = i % 2 === 0 ? h.raC : h.laC;
      const u = (still ? 0 : t * (3 + (i % 5) * 0.7)) + i * 2.4, w = i * 1.3 + (still ? 0 : t * (1 + (i % 3)));
      m.position.set(c.x + 0.55 * Math.cos(u) * Math.sin(w), c.y + 0.55 * Math.cos(w), c.z + 0.55 * Math.sin(u) * Math.sin(w));
    });
  }

  function referenceBeats(t, hr) {
    const rr = 60 / hr, k = Math.floor(t / rr);
    return [k - 1, k, k + 1].map(i => ({ t: i * rr, rr, type: "n" }));
  }

  function create(canvas) {
    if (!window.THREE) return null;
    let renderer;
    try { renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true }); }
    catch (e) { return null; }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.outputEncoding = THREE.sRGBEncoding;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.15;

    const status = document.createElement("p");
    status.style.cssText = "text-align:center;font-size:14px;margin:6px 0";
    canvas.before(status);

    const camera = new THREE.PerspectiveCamera(32, 1, 0.1, 50);
    let views = null, inside = false;
    const makeView = heart => {
      const scene = new THREE.Scene(), pivot = new THREE.Group();
      pivot.add(heart.root);
      scene.add(pivot, new THREE.HemisphereLight(0xffeee8, 0x2a1418, 0.7));
      [[0xfff2e8, 1.3, 3, 4, 5], [0xdfe8ff, 0.5, -5, 0, 2], [0xffd0c8, 0.7, -1, 3, -5]].forEach(([c, power, x, y, z]) => {
        const light = new THREE.DirectionalLight(c, power);
        light.position.set(x, y, z);
        scene.add(light);
      });
      return { scene, heart, pivot };
    };
    const loaded = {};
    function show() {
      const cutaway = inside, name = cutaway ? "inside" : "surface";
      status.textContent = "Loading 3D heart model…";
      if (!status.isConnected) canvas.before(status);
      loaded[name] = loaded[name] || fetch(cutaway ? MODEL_URL : SURFACE_URL)
        .then(r => { if (!r.ok) throw new Error("HTTP " + r.status); return r.arrayBuffer(); })
        .then(async buf => {
          const anatomy = cutaway ? prepare(buf) : await loadSurface(buf);
          return [0, 1].map(() => {
            const heart = cutaway ? buildHeart(anatomy) : buildSurface(anatomy);
            if (cutaway) heart.walls.forEach(w => Object.assign(w.material, { transparent: true, opacity: 0.28, depthWrite: false }));
            return makeView(heart);
          });
        });
      loaded[name].then(v => {
        if (cutaway !== inside) return;
        views = v;
        status.remove();
        if (last) render(last);
      }).catch(e => {
        console.warn("Heart model:", e);
        delete loaded[name];
        status.textContent = "The 3D heart model could not load. Open the dashboard through the backend (http://localhost:8000).";
      });
    }

    // Drag or arrow keys turn both hearts together
    let yaw = 0, pitch = 0, drag = null;
    const turn = (dx, dy) => { yaw += dx; pitch = clamp(pitch + dy, -1.1, 1.1); };
    canvas.addEventListener("pointerdown", e => { drag = [e.clientX, e.clientY]; canvas.setPointerCapture(e.pointerId); });
    canvas.addEventListener("pointermove", e => {
      if (!drag) return;
      turn((e.clientX - drag[0]) * 0.01, (e.clientY - drag[1]) * 0.01);
      drag = [e.clientX, e.clientY];
      if (last) render(last);
    });
    ["pointerup", "pointercancel"].forEach(n => canvas.addEventListener(n, () => { drag = null; }));
    canvas.addEventListener("keydown", e => {
      const d = { ArrowLeft: [-0.2, 0], ArrowRight: [0.2, 0], ArrowUp: [0, -0.2], ArrowDown: [0, 0.2] }[e.key];
      if (!d) return;
      e.preventDefault(); turn(...d);
      if (last) render(last);
    });

    let last = null;
    function render(state) {
      last = state;
      const w = canvas.clientWidth, h = canvas.clientHeight;
      if (!w || !h || !views) return;
      const size = renderer.getSize(new THREE.Vector2());
      if (size.x !== w || size.y !== h) renderer.setSize(w, h, false);
      const half = w / 2;
      camera.aspect = half / h;
      // closer for the surface heart, which has shorter vessels; farther in narrow views so it stays whole
      if (inside) camera.position.set(0, 0.45, Math.max(8.4, 6.4 / camera.aspect));
      else camera.position.set(0, 0, Math.max(6.7, 4.9 / camera.aspect));
      camera.updateProjectionMatrix();
      renderer.setScissorTest(true);
      views.forEach((v, i) => {
        v.pivot.rotation.set(pitch, yaw, 0);
        if (i === 0) pose(v.heart, state.t, "normal", referenceBeats(state.t, state.refHr || 70), false, state.still);
        else pose(v.heart, state.t, state.rhythm, state.beats, state.off, state.still);
        renderer.setViewport(i * half, 0, half, h);
        renderer.setScissor(i * half, 0, half, h);
        renderer.render(v.scene, camera);
      });
    }
    show();
    return { render, setInside(on) { inside = on; show(); } };
  }

  window.Heart3D = { create, INFO };
})();
