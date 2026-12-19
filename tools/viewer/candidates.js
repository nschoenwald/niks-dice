// Texts for the review page. Sets of the module: scripts/sets.js. Candidate models: candidates/<id>/ (not in git).
// A picked candidate moves to scripts/sets.js (id and glow), lang/ (name), models/ (files) and SHIPPED (texts).

export const SHIPPED = {
    wormhollow: ["Wormhollow", "Old bone, riddled with worm tunnels that glow a sickly green.", "Creatures"],
    emberheart: ["Emberheart", "Cracked volcanic rock with molten veins and numbers.", "Magic"],
    starfall: ["Starfall", "Night sky with twinkling stars and silver inlay.", "Magic"],
    runeforged: ["Runeforged", "Hammered dark steel in a riveted brass frame.", "Craft"],
    rimefrost: ["Rimefrost", "Fractured glacier ice with frosted edges.", "Stone and glass"],
    malachite: ["Malachite Crown", "Banded green stone with gold frame and numbers.", "Stone and glass"],
    crimsonpact: ["Crimson Pact", "Black lacquer, veined with blood that beats like a heart.", "Magic"],
    tidecaller: ["Tidecaller", "Sunlit sea with moving nets of light and pearl numbers.", "Magic"],
    stormcaller: ["Stormcaller", "Thunderclouds torn by flickering lightning.", "Magic"],
    arcanum: ["Arcanum", "Violet magic with circles of invented signs on every face.", "Magic"],
    aurora: ["Aurora", "Polar night with curtains of northern light.", "Magic"],
    gravemist: ["Gravemist", "Cemetery slate with ghostly cold mist.", "Magic"],
    voidglass: ["Voidglass", "Black glass, shattered, with violet light in the breaks.", "Magic"],
    ooze: ["Ooze", "Acid slime full of rising bubbles.", "Creatures"],
    reddragon: ["Red Dragon", "Red scales in a brass frame, fire glowing between them.", "Creatures"],
    greendragon: ["Green Dragon", "Green scales with poison seeping through.", "Creatures"],
    bluedragon: ["Blue Dragon", "Blue scales in silver, charged with lightning.", "Creatures"],
    golddragon: ["Gold Dragon", "Scales of solid gold with dark red numbers.", "Creatures"],
    thousandeyes: ["Thousand Eyes", "Something is looking back: wet flesh covered in eyes.", "Creatures"],
    mindmaze: ["Mindmaze", "Pulsing violet folds, like the thoughts of an alien mind.", "Creatures"],
    geode: ["Geode", "Cut stone with pale bands and an amethyst heart.", "Stone and glass"],
    opal: ["Fire Opal", "Milky opal with flakes of every color.", "Stone and glass"],
    sunkentemple: ["Sunken Temple", "Weathered sandstone with carved signs and turquoise inlay.", "Stone and glass"],
    kintsugi: ["Kintsugi", "Broken white porcelain, mended with gold.", "Stone and glass"],
    nightmarble: ["Night Marble", "Black marble with white and golden veins.", "Stone and glass"],
    amberlight: ["Amberlight", "Warm amber with trapped bubbles and flecks of an old forest.", "Stone and glass"],
    cathedral: ["Cathedral", "Stained glass in lead, lit from within.", "Stone and glass"],
    clockwork: ["Clockwork", "Brass gears on dark enamel.", "Craft"],
    damascus: ["Damascus", "Folded blade steel with flowing bands.", "Craft"],
    chainmail: ["Chainmail", "A knight's rings over dark cloth.", "Craft"],
    rustbound: ["Rustbound", "Iron from a drowned dungeon, flaking with rust.", "Craft"],
    verdigris: ["Verdigris", "Hammered copper, turned green with age.", "Craft"],
    saddler: ["Saddler", "Tooled leather, stitched along every edge.", "Craft"],
    cartographer: ["Cartographer", "An old map: coasts, hills and sea on yellowed parchment.", "Craft"],
    elderwood: ["Elderwood", "Ancient oak with moss creeping in from the edges.", "Nature and fey"],
    thornwood: ["Thornwood", "Silver briars and dark roses on midnight velvet.", "Nature and fey"],
    moonpetal: ["Moonpetal", "Pearl from the fey courts, strewn with blossoms.", "Nature and fey"],
    carnival: ["Carnival", "Sugar swirls from a goblin sweet shop.", "Nature and fey"]
};

// ["id", "Name", "Description", "Theme", "optional glow, see scripts/sets.js"]
export const CANDIDATES = [
].map(([id, name, text, theme, glow]) => ({ id, name, text, theme, glow }));
