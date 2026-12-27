import { DiceSystem } from "../../dice-so-nice/api.js";
import { SETS, addGlowToShader } from "./sets.js";

const MODULE_ID = "niks-dice";
const MODELS = `modules/${MODULE_ID}/models`;
const DICE = ["d2", "d4", "d6", "d8", "d10", "d12", "d20", "d100", "df"];

/**
 * Let the light of a set move. Dice So Nice provides the running time.
 * @param {DiceSystem} system
 * @param {string} glow GLSL expression, see sets.js
 */
function animateGlow(system, glow) {
    system.addSettingBoolean({
        id: "animatedGlow",
        name: game.i18n.localize("NIKS_DICE.Settings.AnimatedGlow"),
        defaultValue: true
    });

    const isAnimated = appearance => appearance?.systemSettings?.animatedGlow !== false;

    // three.js shares compiled shaders between materials with the same key, so the changed shader needs its own
    system.registerProcessMaterialCallback((diceType, material, appearance) => {
        const key = `${system.id}-${isAnimated(appearance)}`;
        material.customProgramCacheKey = () => key;
    });

    system.registerBeforeShaderCompileCallback((shader, material, diceType, appearance) => {
        if (isAnimated(appearance)) addGlowToShader(shader, glow, game.dice3d.uniforms.time);
    });
}

// The models of the animated sets contain a motionless animation, which older versions of Dice So Nice needed to keep drawing
// the glow. Now it would only keep dice from resting while their glow is turned off: Dice So Nice recognizes the shader itself.
Hooks.on("diceSoNiceModelLoaded", preset => {
    if (preset.modelFile?.startsWith(`${MODELS}/`)) preset.model.animations = [];
});

Hooks.once("diceSoNiceReady", dice3d => {
    const group = game.i18n.localize("NIKS_DICE.Group");
    for (const { id, glow, sounds } of SETS) {
        const system = new DiceSystem(`${MODULE_ID}-${id}`, game.i18n.localize(`NIKS_DICE.Sets.${id}`), "default", group);
        system.setPicture(`${MODELS}/${id}/picture.webp`);
        if (sounds) system.setImpactSounds(sounds);
        if (glow) animateGlow(system, glow);
        dice3d.addSystem(system);
        for (const type of DICE) {
            dice3d.addDicePreset({
                type,
                labels: "",
                modelFile: `${MODELS}/${id}/${type}.glb`,
                system: system.id
            });
        }
    }
});
