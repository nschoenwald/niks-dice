import * as THREE from "three";
import { GLTFLoader } from "/viewer/vendor/addons/loaders/GLTFLoader.js";
import { HDRLoader } from "/viewer/vendor/addons/loaders/HDRLoader.js";
import { SETS, addGlowToShader } from "/scripts/sets.js";
import { CANDIDATES, SHIPPED } from "/viewer/candidates.js";

const DICE = ["d4", "d6", "d8", "d10", "d100", "d12", "d20", "d2", "df"];
const SHAPE = { d100: "d10", df: "d6" }; // dice that use the shape of another die
const CHOICES = { include: "Include", maybe: "Maybe", no: "No" };
const $ = id => document.getElementById(id);
const sets = [
    ...SETS.map(({ id, glow }) => ({ id, glow, name: SHIPPED[id]?.[0] ?? id, text: SHIPPED[id]?.[1] ?? "", theme: SHIPPED[id]?.[2] ?? "Other", shipped: true })),
    ...CANDIDATES.filter(c => !SETS.some(s => s.id === c.id))
];
const faces = await (await fetch("/faces.json")).json();
const picks = await (await fetch("/picks")).json();

/* ---------------------------------------- Saving ---------------------------------------- */

const choiceOf = set => picks[set.id]?.choice ?? (set.shipped ? "include" : null);
let saving = Promise.resolve();

function save() {
    const body = JSON.stringify(picks);
    saving = saving.then(async () => {
        try {
            const response = await fetch("/picks", { method: "POST", headers: { "Content-Type": "application/json" }, body });
            if (!response.ok) throw new Error(response.status);
            showStatus();
        } catch {
            $("status").textContent = "Not saved: is serve.py still running?";
            $("status").classList.add("bad");
        }
    });
}

function showStatus() {
    $("status").classList.remove("bad");
    const open = sets.filter(s => !choiceOf(s)).length;
    $("status").textContent = open ? `${open} of ${sets.length} undecided` : "All sets decided";
}

function choose(set, choice) {
    picks[set.id] = { ...picks[set.id], name: set.name, choice: choiceOf(set) === choice && !set.shipped ? null : choice };
    save();
    refreshCards();
    if (current === set) refreshDetail();
}

/* ---------------------------------------- Rendering ---------------------------------------- */

// One WebGL renderer draws everything and is copied into the canvases. Light as in Dice So Nice.
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.setClearColor(0x000000, 0);
const pmrem = new THREE.PMREMGenerator(renderer);
const scene = new THREE.Scene();
scene.add(new THREE.HemisphereLight(0xefefef, 0x242644, 1.5));
const sun = new THREE.DirectionalLight(0xefdfd5, 0.1);
sun.position.set(-0.1, 2, -0.1);
scene.add(sun);
const camera = new THREE.PerspectiveCamera(20, 1, 10, 20000);
camera.up.set(0, 0, -1);
const time = { value: 0 };
const bloom = { value: 0 };
const loader = new GLTFLoader();
const blurs = "filter" in window.CanvasRenderingContext2D.prototype;

const environments = {};
async function setLight(name) {
    environments[name] ??= new HDRLoader().setDataType(THREE.HalfFloatType).loadAsync(`/hdr/${name}.hdr`)
        .then(hdr => pmrem.fromEquirectangular(hdr).texture);
    scene.environment = await environments[name];
}

/** Draw the dice into a canvas, filling it. One unit is one CSS pixel. */
function draw(canvas, group, animated) {
    const ratio = Math.min(window.devicePixelRatio, 2);
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    const W = Math.round(w * ratio), H = Math.round(h * ratio);
    if (canvas.width !== W || canvas.height !== H) Object.assign(canvas, { width: W, height: H });
    const size = renderer.getSize(new THREE.Vector2());
    if (size.x !== W || size.y !== H) renderer.setSize(W, H, false);
    camera.aspect = w / h;
    camera.position.set(0, h / 2 / Math.tan(THREE.MathUtils.degToRad(10)), 0);
    camera.lookAt(0, 0, 0);
    camera.updateProjectionMatrix();
    time.value = animated ? performance.now() / 1000 : 0;
    const context = canvas.getContext("2d");
    context.globalCompositeOperation = "source-over";
    context.fillStyle = $("table").value;
    context.fillRect(0, 0, W, H);
    scene.add(group);
    renderer.render(scene, camera);
    context.shadowColor = "#0009";
    context.shadowBlur = 14 * ratio;
    context.shadowOffsetY = 5 * ratio;
    context.drawImage(renderer.domElement, 0, 0);
    context.shadowColor = "transparent";
    if (blurs) { // the halo Dice So Nice adds around glowing parts
        bloom.value = 1;
        renderer.render(scene, camera);
        bloom.value = 0;
        context.globalCompositeOperation = "lighter";
        context.filter = `blur(${5 * ratio}px)`;
        context.drawImage(renderer.domElement, 0, 0);
        context.filter = "none";
    }
    scene.remove(group);
}

async function loadDie(set, die) {
    const gltf = await loader.loadAsync(`/${set.shipped ? "models" : "candidates"}/${set.id}/${die}.glb`);
    const mesh = gltf.scene.children[0];
    mesh.name = die;
    for (const key of ["map", "normalMap", "roughnessMap", "emissiveMap"]) mesh.material[key].anisotropy = 8;
    mesh.material.customProgramCacheKey = () => set.glow ?? "still";
    mesh.material.onBeforeCompile = shader => {
        if (set.glow) addGlowToShader(shader, set.glow, time);
        shader.uniforms.bloomOnly = bloom;
        shader.fragmentShader = `uniform float bloomOnly;\n${shader.fragmentShader}`.replace(
            "#include <dithering_fragment>",
            "#include <dithering_fragment>\nif (bloomOnly > 0.5) gl_FragColor.rgb = emissiveColor.rgb * emissive * totalEmissiveRadiance;"
        );
    };
    return mesh;
}

function dispose(group) {
    group.traverse(o => {
        if (!o.isMesh) return;
        o.geometry.dispose();
        for (const value of Object.values(o.material)) if (value?.isTexture) value.dispose();
        o.material.dispose();
    });
}

/** Rotation that puts a value on top, upright for the viewer. */
function facing(die, value) {
    const list = faces[SHAPE[die] ?? die];
    const face = list.find(f => f.value === value);
    const n = new THREE.Vector3(...face.n), up = new THREE.Vector3(...face.up);
    if (die === "d4") { // the rolled number is at the corner that points up
        n.negate();
        up.set(...list[value % 4].n);
    }
    up.addScaledVector(n, -up.dot(n)).normalize();
    const right = new THREE.Vector3().crossVectors(up, n);
    return new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(right, n, up.negate()).transpose());
}

const highest = die => (die === "df" ? 3 : faces[SHAPE[die] ?? die].length); // fudge: 1 minus, 2 blank, 3 plus
const turn = (x, y) => new THREE.Quaternion().setFromEuler(new THREE.Euler(x, y, 0, "YXZ"));

/** A die in two wrappers: the outer one is moved and turned, the inner one shows a value. */
function place(mesh, value) {
    const inner = new THREE.Group();
    inner.quaternion.copy(facing(mesh.name, value));
    inner.add(mesh);
    const outer = new THREE.Group();
    outer.name = mesh.name;
    outer.add(inner);
    return outer;
}

/* ---------------------------------------- Overview ---------------------------------------- */

const cards = new Map();
let filter = "all";

function choiceButtons(set) {
    return Object.entries(CHOICES).map(([choice, label]) => {
        const button = document.createElement("button");
        Object.assign(button, { type: "button", textContent: label, onclick: () => choose(set, choice) });
        button.dataset.choice = choice;
        button.setAttribute("aria-pressed", choiceOf(set) === choice);
        return button;
    });
}

const FILTERS = {
    all: ["All", () => true],
    open: ["Undecided", s => !choiceOf(s)],
    include: ["Include", s => choiceOf(s) === "include"],
    maybe: ["Maybe", s => choiceOf(s) === "maybe"],
    no: ["No", s => choiceOf(s) === "no"]
};
const visible = () => sets.filter(s => FILTERS[filter][1](s) && ["", s.theme].includes($("theme").value));

function buildCards() {
    for (const set of sets) {
        const card = document.createElement("article");
        card.className = "card";
        card.innerHTML = `<button type="button" class="open"><canvas></canvas><div class="words"><h2><span></span><small></small></h2><p></p></div></button><div class="choices"></div>`;
        card.querySelector("h2 span").textContent = set.name;
        card.querySelector("h2 small").textContent = set.shipped ? "in the module" : "";
        card.querySelector("p").textContent = set.text;
        card.querySelector(".open").onclick = () => openDetail(set);
        cards.set(set, card);
        card.dataset.set = set.id;
        $("grid").append(card);
        watcher.observe(card);
    }
    const none = document.createElement("p");
    none.id = "none";
    none.textContent = "No sets match this filter.";
    $("grid").append(none);
}

function refreshCards() {
    const shown = new Set(visible());
    for (const [set, card] of cards) {
        card.hidden = !shown.has(set);
        card.style.display = card.hidden ? "none" : "";
        card.dataset.choice = choiceOf(set) ?? "";
        const focused = card.querySelector(".choices").contains(document.activeElement) ? document.activeElement.dataset.choice : null;
        card.querySelector(".choices").replaceChildren(...choiceButtons(set));
        if (focused) card.querySelector(`.choices [data-choice="${focused}"]`).focus();
    }
    $("none").hidden = shown.size > 0;
    $("filters").replaceChildren(...Object.entries(FILTERS).map(([key, [label, test]]) => {
        const button = document.createElement("button");
        Object.assign(button, { type: "button", textContent: `${label} ${sets.filter(test).length}`, onclick: () => { filter = key; refreshCards(); } });
        button.setAttribute("aria-pressed", filter === key);
        return button;
    }));
}

// Pictures are drawn one after the other, only for cards on the screen, and the models are freed again
const waiting = new Set();
let drawing = false;
const watcher = new IntersectionObserver(entries => {
    for (const { target, isIntersecting } of entries) {
        const set = sets.find(s => s.id === target.dataset.set);
        if (isIntersecting && target.dataset.drawn !== look()) waiting.add(set);
        else waiting.delete(set);
    }
    drawCards();
}, { rootMargin: "300px" });
const look = () => `${$("light").value} ${$("table").value}`;

async function drawCards() {
    if (drawing) return;
    drawing = true;
    while (waiting.size && !current) {
        const [set] = waiting;
        waiting.delete(set);
        const canvas = cards.get(set).querySelector("canvas");
        const group = new THREE.Group();
        try {
            const unit = (canvas.clientWidth || 290) / 290;
            const meshes = await Promise.all(["d20", "d12", "d6"].map(die => loadDie(set, die)));
            meshes.forEach((mesh, i) => {
                const die = place(mesh, highest(mesh.name));
                die.position.set([-76, 24, 92][i] * unit, 0, [0, -26, 34][i] * unit);
                die.scale.setScalar([0.6, 0.42, 0.42][i] * unit);
                die.quaternion.copy(turn(0.3, [-0.2, 0.15, -0.3][i]));
                group.add(die);
            });
            draw(canvas, group, false);
            cards.get(set).dataset.drawn = look();
        } catch (error) {
            console.error(error);
            const context = canvas.getContext("2d");
            Object.assign(canvas, { width: 580, height: 362 });
            Object.assign(context, { fillStyle: "#e9ebee", font: "26px system-ui" });
            context.fillText("Models not built yet", 30, 60);
        }
        dispose(group);
        await new Promise(requestAnimationFrame);
    }
    drawing = false;
}

function redrawCards() {
    for (const card of cards.values()) {
        watcher.unobserve(card);
        watcher.observe(card);
    }
}

/* ---------------------------------------- One set ---------------------------------------- */

let current = null, shown = null, mode = "free", solo = null, zoom = 1, token = 0, frame = 0;
const spin = new THREE.Quaternion();
const spinStart = () => spin.copy(turn(0.35, -0.25));

async function openDetail(set) {
    const mine = ++token;
    current = set;
    solo = null;
    zoom = 1;
    spinStart();
    if (!$("detail").open) $("detail").showModal();
    refreshDetail();
    $("name").focus(); // not the note field, so that the keyboard shortcuts work
    $("note").value = picks[set.id]?.note ?? "";
    if (shown) dispose(shown);
    shown = null;
    cancelAnimationFrame(frame);
    $("hint").textContent = "Loading…";
    try {
        const meshes = await Promise.all(DICE.map(die => loadDie(set, die)));
        const group = new THREE.Group();
        for (const mesh of meshes) group.add(place(mesh, highest(mesh.name)));
        if (mine !== token) return dispose(group);
        shown = group;
        if (mode === "rolled") roll();
        showHint();
        loop();
    } catch (error) {
        console.error(error);
        if (mine === token) $("hint").textContent = "The models of this set are not built yet.";
    }
}

function refreshDetail() {
    $("name").textContent = current.name;
    $("text").textContent = current.text;
    $("tag").textContent = current.shipped ? `${current.theme} · already in the module` : current.theme;
    $("choices").replaceChildren(...choiceButtons(current));
    $("free").setAttribute("aria-pressed", mode === "free");
    $("rolled").setAttribute("aria-pressed", mode === "rolled");
    $("roll").hidden = mode !== "rolled";
    $("animate").closest("label").hidden = !current.glow;
}

function showHint() {
    $("hint").textContent = mode === "rolled" ? "About the size of dice in Foundry" : solo ? "Drag to turn, scroll to zoom, click to go back" : "Drag to turn, click a die for a close-up";
}

function setMode(next) {
    mode = next;
    solo = null;
    if (mode === "rolled") roll();
    else for (const die of shown?.children ?? []) die.children[0].quaternion.copy(facing(die.name, highest(die.name)));
    refreshDetail();
    showHint();
}

function roll() {
    for (const die of shown?.children ?? []) {
        die.children[0].quaternion.copy(facing(die.name, 1 + Math.floor(Math.random() * highest(die.name))));
        die.userData.angle = Math.random() * Math.PI * 2;
        die.userData.offset = [Math.random() - 0.5, Math.random() - 0.5];
    }
}

function arrange() {
    const w = $("view").clientWidth, h = $("view").clientHeight;
    const columns = w > h * 0.9 ? 5 : 3, rows = Math.ceil(DICE.length / columns);
    const cell = mode === "rolled" ? 150 : Math.min(w / columns, h / rows);
    shown.children.forEach((die, i) => {
        die.visible = !solo || solo === die.name;
        if (solo) {
            die.position.set(0, 0, 0);
            die.scale.setScalar(Math.min(w, h) / 270 * zoom);
        } else {
            const inRow = Math.min(columns, DICE.length - Math.floor(i / columns) * columns);
            die.position.set((i % columns - (inRow - 1) / 2) * cell, 0, (Math.floor(i / columns) - (rows - 1) / 2) * cell);
            die.scale.setScalar(mode === "rolled" ? 0.5 : cell / 250);
        }
        if (mode === "rolled") {
            die.quaternion.setFromAxisAngle(new THREE.Vector3(0, 1, 0), die.userData.angle);
            die.position.x += die.userData.offset[0] * 40;
            die.position.z += die.userData.offset[1] * 40;
        } else die.quaternion.copy(spin);
    });
}

function loop() {
    if (!shown || !current) return;
    arrange();
    draw($("view"), shown, $("animate").checked);
    frame = requestAnimationFrame(loop);
}

function step(by) {
    const list = visible().includes(current) ? visible() : sets;
    openDetail(list[(list.indexOf(current) + by + list.length) % list.length]);
}

$("detail").addEventListener("close", () => {
    const set = current;
    token++;
    current = null;
    cancelAnimationFrame(frame);
    if (shown) dispose(shown);
    shown = null;
    cards.get(set)?.querySelector(".open").focus();
    drawCards();
});

// Turn with the mouse; a click without moving picks a die
let drag = null;
$("view").addEventListener("pointerdown", event => {
    if (event.button) return;
    drag = { x: event.clientX, y: event.clientY, moved: 0 };
    $("view").setPointerCapture(event.pointerId);
    $("view").classList.add("drag");
});
$("view").addEventListener("pointermove", event => {
    if (!drag) return;
    const dx = event.clientX - drag.x, dy = event.clientY - drag.y;
    drag.moved += Math.abs(dx) + Math.abs(dy);
    Object.assign(drag, { x: event.clientX, y: event.clientY });
    if (mode === "free") spin.premultiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(dy * 0.008, 0, -dx * 0.008))).normalize();
});
$("view").addEventListener("pointerup", event => {
    $("view").classList.remove("drag");
    const click = drag?.moved < 5;
    drag = null;
    if (!click || !shown || mode !== "free") return;
    if (solo) solo = null;
    else {
        const box = $("view").getBoundingClientRect();
        const point = new THREE.Vector2((event.clientX - box.x) / box.width * 2 - 1, 1 - (event.clientY - box.y) / box.height * 2);
        const ray = new THREE.Raycaster();
        shown.updateMatrixWorld(true);
        ray.setFromCamera(point, camera);
        let hit = ray.intersectObject(shown, true)[0]?.object;
        while (hit && hit.parent !== shown) hit = hit.parent;
        solo = hit?.name ?? null;
    }
    zoom = 1;
    showHint();
});
$("view").addEventListener("pointercancel", () => { drag = null; $("view").classList.remove("drag"); });
$("view").addEventListener("wheel", event => {
    event.preventDefault();
    if (solo) zoom = Math.min(3, Math.max(0.5, zoom * Math.exp(-event.deltaY * 0.002)));
}, { passive: false });

/* ---------------------------------------- Controls ---------------------------------------- */

$("note").addEventListener("input", () => {
    picks[current.id] = { choice: choiceOf(current), ...picks[current.id], name: current.name, note: $("note").value };
    clearTimeout($("note").timer);
    $("note").timer = setTimeout(save, 400);
});
$("free").onclick = () => setMode("free");
$("rolled").onclick = () => setMode("rolled");
$("roll").onclick = roll;
$("prev").onclick = () => step(-1);
$("next").onclick = () => step(1);
$("close").onclick = () => $("detail").close();
$("theme").onchange = refreshCards;
$("table").onchange = redrawCards;
$("light").onchange = async () => { await setLight($("light").value); redrawCards(); };
document.addEventListener("keydown", event => {
    if (!current || event.target.matches("textarea") || event.metaKey || event.ctrlKey || event.altKey) return;
    const action = { 1: () => choose(current, "include"), 2: () => choose(current, "maybe"), 3: () => choose(current, "no"),
        ArrowLeft: () => step(-1), ArrowRight: () => step(1), r: () => setMode("rolled") }[event.key];
    if (!action) return;
    event.preventDefault();
    action();
});

for (const theme of ["", ...new Set(sets.map(s => s.theme))]) $("theme").add(new window.Option(theme || "All themes", theme));
await setLight($("light").value);
buildCards();
refreshCards();
showStatus();
