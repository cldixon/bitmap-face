/**
 * Characters to pick for a face that takes one on. The model draws whoever is in the 32x32
 * picture it is sent, so this is only a place to start: any other picture would do.
 */
export type Character = { id: string; name: string; portrait: string };

/** `portrait` is 32 rows of 32 bits, high bit first, 1 is ink, base64. Drawn by the branch `dot-2`. */
export const CHARACTERS: Character[] = [
  {
    id: "round-face",
    name: "Round face",
    portrait:
      "AAAAAAAf+AAAYAYAAYABgAIAAEAEAAAgCAAAEBAAAAgT/D/IIAAABCAAAARAAAACQGAGAkDwDwJB+B+CQPAPAkBgBgJAAAACQAAAAkAAAAJAAAACIAAABCAAAAQQH/gIEAAACAgAABAEAAAgAgAAQAGAAYAAYAYAAB/4AAAAAAA=",
  },
  {
    id: "round-glasses",
    name: "Round glasses",
    portrait:
      "AAAAAAAf+AAAYAYAAYABgAIAAEAEAAAgCAAAEBAAAAgTfB9IIf//5CH//+RDBcFicgPArk4QhDJCAIAiQwHAYkEBQEJAxjGCQHwfAkAAAAJAAAACIAAABCAAAAQQH/gIEAAACAgAABAEAAAgAgAAQAGAAYAAYAYAAB/4AAAAAAA=",
  },
  {
    id: "ski-goggles",
    name: "Ski goggles",
    portrait:
      "AAAAAAAf+AAAYAYAAYABgAIAAEAEAAAgCAAAEBAAAAgX///oJ///9D6qqvxvVVV6bhAEOm44jjp+EcQ+RwHAckf///JD///iQAAAAkAAAAJAAAACIAAABCAAAAQQH/gIEAAACAgAABAEAAAgAgAAQAGAAYAAYAYAAB/4AAAAAAA=",
  },
  {
    id: "moustache",
    name: "Moustache",
    portrait:
      "AAAAAAAAAAAAD/AAAHAOAACAAQABAACAAgAAQAQAACAL/D/QEAAACBAAAAgQAAAIIGAGBCDwDwQh+B+EIPAPBCBgBgQuAAA8KgAALCgH8AwcP/4YH///+Bf+P/gJ4APQBAfwIAIAAEABAACAAIABAABwDgAAD/AAAAAAAAAAAAA=",
  },
  {
    id: "curly-hair",
    name: "Curly hair",
    portrait:
      "AHH4AAD/vAAB///gA3ve8B////A3v+9wf/gf+HuH4bx/f/7/fYAB33/+f//eAABv/gAAf+4AAHf8MAw/9HgeO/j8Px/4eB4d+DAMH7gAAB/4AAAe2AAAHHwAADw8H/g8AgAAQAEAAIABgAGAAEACAAAwDAAAD/AAAAAAAAAAAAA=",
  },
  {
    id: "grandparent",
    name: "Grandparent",
    portrait:
      "AAAAAAAAAAAAAQAAAB74AABgBAAAgAMAAQLggAIAAEACDuBAAnw+IAQAACAEEAggBGw2EBhX6hgYbDYYGBAIGBgAABgYAQAYGAEAGAgJoBAIEBAQCBAQEAggCCAEJ+ggAgAAQAEAAIAAgAEAAEACAAA//AAAAAAAAAAAAAAAAAA=",
  },
  {
    id: "astronaut",
    name: "Astronaut",
    portrait:
      "AAfgAGA4HADwwAMAYwAAwCQAAyAYB+CQGDgcUBBAAigg//8kIQAAhEIAAEJCAABCQhgYQkQ8PCJEfn4iRDw8IkQYGCJEAAAiRAAAIkIAAEJCAABCIh/4RCEAAIQQgAEICEACEAg4HBAEB+AgD///4A///+AP///gGAAAGB////g=",
  },
  {
    id: "powdered-wig",
    name: "Powdered wig",
    portrait:
      "AAAAAAAAAAAAAAAAAA/wAABxjgAAkYkAARGIgAMRiMB+/n9+g4GBwbv+f92iAABFnAAAOXwAAD6CMAxBungeXaL8P0WceB45fDAMPoIAAEG6AABdogAARZwAADlkH/gmAgAAQAEAAIABgAGAAEACAAAwDAAAD/AAAAAAAAAAAAA=",
  },
  {
    id: "robot",
    name: "Robot",
    portrait:
      "AAAAAAAAAAAABCAAAAQgAAADwAAAAYAAAAGAAAAf+AAAYAYAAIABAAEAAIACfD5AAnw+QBx8PjgcfD44HHw+OBwAADgcAAA4BAAAIAQP8CAEAAAgBAAAIAaAAWAH///gAAfgAAAH4AAD///gD///+B7//zwY//8MGP//DAD//wA=",
  },
  {
    id: "alien",
    name: "Alien",
    portrait:
      "AAAAAAAAAAAAB+AAABgYAAAjxAAAPDwAAGPGAADDwwAAw8MAAaAFgAH4H4AB5CeAA35+wAM+fMACnnlAAoQhQARAAiAEIAQgBCfkIAQQCCAF//+gD///8D////w5znOcOc/znB////gP///wAP//AAAAAAAAAAAAAAAAAAAAAAA=",
  },
  {
    id: "frog",
    name: "Frog",
    portrait:
      "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAGAGAAGYGYACZCZAArQrQAL0L0AC889AAmAGQAEAAIAGAABgCAAAEAgAABAQAkAIEAAACBAAAAgQAAAICf//kBgAABgmAABkQQAAgkDgBwJAn/kCQIABAj8AAPwfAAD4AAAAAAAAAAA=",
  },
  {
    id: "pumpkin",
    name: "Pumpkin",
    portrait:
      "AAAAAAAAAAAAAAAAAAAAAAAB4AAAAPAAAABgAAAAYAAAA8AAA+w3wAQQCCAIIAQQCAAAEBAAAAgQIAQIIHAOBCD4HwQg+B8EIfw/hCAAAAQgAYAEIAAABCAAAAQQAAAIEH/+CBAAAAgIAAAQBBAIIAY4HGABx+OAAAAAAAAAAAA=",
  },
  {
    id: "mushroom",
    name: "Mushroom",
    portrait:
      "AAAAAAAAAAAAAAAAAB/4AAB4HgAB+h+AAg+fQAQPjiAED4AgCAcHkAvAB9AX4AfIE8AHiBPAAAgQAAAID///8AAgBAAAQAIAAF56AABAAgAATDIAAEwyAABMMgAAQAIAAEACAABAAgAAR+IAAEACAAAgBAAAMAwAAA/wAAAAAAA=",
  },
  {
    id: "mug",
    name: "Mug",
    portrait:
      "AAAAAAAAAAAPAAAAD4AAAAHAAAAAwAAAAOAAAABgAAAAYAAAAH/gAAPwHAAF//oAB//+AAR/4gAEAAIABAADwATw8jAEAAOQBGBiUARgYkgEYGJIBGBiSARgYlAEAAOQBAACMAQ/w8AEAAIABAACAAX/+gAH//4AAAAAAAAAAAA=",
  },
  {
    id: "moon",
    name: "Moon",
    portrait:
      "AAAAAAAAAAAAAAAABB/4AAAgBgAAEAEAAAgAgAAEAEAAAgAgAAIAEABBABAAAQAIAAEACAABAAgAAXnoAAEACAABMMgAATDIAAEwyAACAAgAAgAIAAQAEAAIH5AAEAAgACAAQADAAIAAgAEAAGAGAAAf+AAAAAAAAAAAAAAAAAA=",
  },
  {
    id: "house",
    name: "House",
    portrait:
      "AAAAAAAAAcAAAAHAAAAAAAAAAwAAH/+AAD//gAB//4AA/n+AAf2/gAP9v8AH/n/gD///8B////gf///4BAAAIARwDiAE+B8gBIgRIAV0LqAFdC6gBPgfIAT4HyAEAAAgBAAAIAQAACAEH/ggBAAAIAQAACAEAAAg//////////8=",
  },
];

const KEY = "face-character";

/** The one picked last time on this device, or else the first. */
export const rememberedCharacter = (): Character =>
  CHARACTERS.find((c) => c.id === localStorage.getItem(KEY)) ?? CHARACTERS[0]!;

export const rememberCharacter = (character: Character) => localStorage.setItem(KEY, character.id);
