// Glow used by several sets: waves that wander over the die, and the whole die slowly breathing
const WAVE = "0.75 + 0.35 * sin(t * 1.3 + dot(p, vec3(0.05, 0.06, 0.04)))";
const BREATH = "0.8 + 0.3 * sin(t * 0.9 + dot(p, vec3(0.02, 0.03, 0.02)))";

/**
 * The dice sets of the module. The id is also the folder in models/ and the key of the name in the language files.
 * glow: GLSL expression that multiplies the light of the die, for sets with an animated glow.
 * One number for all colours, or a vec3 for red, green and blue.
 * It can use `t` (seconds), `p` (position on the die, about -100 to 100) and `c` (colour of the glow).
 * sounds: sound of the dice when they hit each other ("metal" or "wood" of Dice So Nice), otherwise plastic.
 */
export const SETS = [
    // Slow waves that crawl through the tunnels
    { id: "wormhollow", glow: "0.65 + 0.45 * sin(t * 1.6 + dot(p, vec3(0.05, 0.07, 0.04)))" },
    // Embers that flare up and fade
    { id: "emberheart", glow: "0.9 + 0.25 * sin(t * 0.9 + dot(p, vec3(0.03, 0.02, 0.04))) * sin(t * 0.53 + dot(p, vec3(-0.02, 0.05, 0.01)))" },
    // Only the stars twinkle: they are the only white light, the nebula and the numbers are coloured
    {
        id: "starfall",
        glow: "mix(1.0, 0.7 + 0.5 * sin(t * 2.0 + p.x * 0.9 + p.y * 1.3) * sin(t * 1.3 + p.z * 1.1 + p.x * 0.4), smoothstep(0.08, 0.25, min(c.r, min(c.g, c.b))))"
    },
    { id: "runeforged", sounds: "metal" },
    { id: "rimefrost" },
    { id: "malachite" },
    // Two beats like a heart
    { id: "crimsonpact", glow: "0.6 + 0.6 * pow(0.5 + 0.5 * sin(t * 3.0), 4.0) + 0.25 * pow(0.5 + 0.5 * sin(t * 3.0 - 1.1), 6.0)" },
    // Light on moving water
    { id: "tidecaller", glow: "0.7 + 0.5 * sin(t * 1.1 + p.x * 0.07 + sin(p.y * 0.05 + t * 0.6)) * sin(t * 0.8 + p.z * 0.08)" },
    // Lightning that flickers at random
    { id: "stormcaller", glow: "0.55 + 0.9 * step(0.82, fract(sin(floor(t * 9.0) * 12.9898) * 43758.5453)) + 0.15 * sin(t * 2.0 + p.y * 0.04)" },
    { id: "arcanum", glow: BREATH },
    // Curtains that drift slowly
    { id: "aurora", glow: "0.8 + 0.4 * sin(t * 0.7 + p.x * 0.05 + p.z * 0.04 + sin(p.y * 0.02 + t * 0.4))" },
    { id: "gravemist", glow: BREATH },
    { id: "voidglass", glow: WAVE },
    { id: "ooze", glow: WAVE },
    { id: "reddragon", glow: WAVE },
    { id: "greendragon", glow: WAVE },
    { id: "bluedragon", glow: WAVE },
    { id: "golddragon", sounds: "metal" },
    // Barely moving
    { id: "thousandeyes", glow: "0.85 + 0.2 * sin(t * 0.8 + p.x * 0.05)" },
    { id: "mindmaze", glow: WAVE },
    { id: "geode" },
    { id: "opal" },
    { id: "sunkentemple" },
    { id: "kintsugi" },
    { id: "nightmarble" },
    { id: "amberlight" },
    { id: "cathedral" },
    { id: "clockwork", sounds: "metal" },
    { id: "damascus", sounds: "metal" },
    { id: "chainmail", sounds: "metal" },
    { id: "rustbound", sounds: "metal" },
    { id: "verdigris", sounds: "metal" },
    { id: "saddler" },
    { id: "cartographer" },
    { id: "elderwood", sounds: "wood" },
    { id: "thornwood" },
    { id: "moonpetal" },
    { id: "carnival" },
    // The whole sun swells slowly
    { id: "sunforged", sounds: "metal", glow: "0.85 + 0.35 * sin(t * 0.9)" },
    // Glinting grains of sand
    { id: "hourglass", glow: "0.75 + 0.5 * sin(t * 2.2 + p.y * 0.3 + p.x * 0.9) * sin(t * 1.4 + p.z * 0.7)" },
    { id: "spellbook" },
    // Only the fireflies blink: they are the yellow light
    { id: "feywilddusk", glow: "mix(1.0, 0.65 + 0.75 * sin(t * 1.6 + p.x * 0.31 + p.y * 0.23) * sin(t * 1.1 + p.z * 0.27), smoothstep(0.05, 0.3, c.r - c.b))" },
    // Flames that flicker upwards
    { id: "hexfire", glow: "0.75 + 0.3 * sin(t * 4.0 - p.y * 0.1 + 2.0 * sin(t * 1.7 + p.x * 0.07)) * sin(t * 2.6 + p.z * 0.09) + 0.15 * sin(t * 1.1)" },
    // Red, green and blue take turns: the light runs through the rainbow
    { id: "wildsurge", glow: "0.65 + 0.6 * cos(t * 0.9 + dot(p, vec3(0.03, 0.04, 0.02)) + vec3(0.0, 2.1, 4.2))" },
    // A restless corona
    { id: "eclipse", glow: "0.85 + 0.25 * sin(t * 1.2 + dot(p, vec3(0.09, 0.07, 0.08))) + 0.1 * sin(t * 3.1 + p.x * 0.2)" },
    { id: "mimic", sounds: "wood" },
    { id: "whitedragon", glow: WAVE },
    { id: "blackdragon", glow: WAVE },
    { id: "kraken" },
    { id: "spiderqueen" },
    { id: "phoenix", glow: WAVE },
    { id: "lapis" },
    { id: "bloodstone" },
    { id: "mosaic" },
    { id: "delft" },
    { id: "dragonhoard", sounds: "metal" },
    { id: "tapestry" },
    // The two liquids glow in turn
    { id: "alchemist", glow: "0.85 + 0.4 * sin(t * 1.3 + dot(p, vec3(0.05, 0.04, 0.06)) + (c.r > c.b ? 0.0 : 3.14))" },
    { id: "autumncourt" },
    { id: "coralreef" },
    { id: "basic" }
];

/**
 * Change a three.js shader so that the light of the die moves.
 * @param {object} shader   The shader passed to onBeforeCompile
 * @param {string} glow     GLSL expression, see SETS
 * @param {{value: number}} time    Uniform with the running time in seconds
 */
export function addGlowToShader(shader, glow, time) {
    shader.uniforms.niksDiceTime = time;
    shader.vertexShader = `varying vec3 vNiksDicePosition;\n${shader.vertexShader}`.replace(
        "#include <begin_vertex>",
        "#include <begin_vertex>\nvNiksDicePosition = position;"
    );
    shader.fragmentShader = `
        uniform float niksDiceTime;
        varying vec3 vNiksDicePosition;
        vec3 niksDiceGlow(float t, vec3 p, vec3 c) { return vec3(${glow}); }
        ${shader.fragmentShader}
    `.replace(
        "#include <emissivemap_fragment>",
        `#include <emissivemap_fragment>
        totalEmissiveRadiance *= niksDiceGlow(niksDiceTime, vNiksDicePosition, totalEmissiveRadiance);`
    );
}
