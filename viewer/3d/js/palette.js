// The colors of the model, and the words that go with them.

// In the order that parts.json numbers them.
export const MATERIALS = [
  { id: "wood", name: "Wood frame", shortName: "Wood", color: "#f7d95f" },
  { id: "brick", name: "Brick", shortName: "Brick", color: "#ee95a2" },
  {
    id: "special",
    name: "Special construction (green on the map)",
    shortName: "Special",
    color: "#5fae7f",
  },
  { id: "stone", name: "Stone", shortName: "Stone", color: "#7fbfd0" },
  {
    id: "fireproof",
    name: "Fireproof (tan on the map)",
    shortName: "Fireproof",
    color: "#d9a56c",
  },
  {
    id: "iron",
    name: "Iron (gray on the map)",
    shortName: "Iron",
    color: "#8f969c",
  },
];

// Each band goes up to and includes its number of stories.
const STORY_BANDS = [
  { shortName: "1", color: "#fff3b8", upTo: 1 },
  { shortName: "1½–2", color: "#fdc66b", upTo: 2 },
  { shortName: "2½–3", color: "#f0834f", upTo: 3 },
  { shortName: "3½–4", color: "#c0385a", upTo: 4 },
  { shortName: "4½ and up", color: "#6d1d63", upTo: Infinity },
];

// Also in the order that parts.json numbers them.
export const CERTAINTIES = [
  {
    shortName: "Read, sure",
    color: "#cfd6d8",
    description: "Number read from the map.",
  },
  {
    shortName: "Read, less sure",
    color: "#f2a33a",
    description: "Number read from the map, but less certain.",
  },
  {
    shortName: "No number, guessed",
    color: "#c22f6d",
    description: "No number found, so this height is a guess.",
  },
];
export const GUESSED = 2;

// The ways to color the model. `classOf` says which of the classes a part is in.
export const COLOR_SCHEMES = {
  material: { classes: MATERIALS, classOf: (part) => part.material },
  stories: {
    classes: STORY_BANDS,
    classOf: (part) => {
      const stories = parseFloat(part.stories);
      return STORY_BANDS.findIndex((band) => stories <= band.upTo);
    },
  },
  certainty: { classes: CERTAINTIES, classOf: (part) => part.certainty },
};
