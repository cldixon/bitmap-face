/**
 * What the faces learn from: the catalogue behind the Datasets page.
 *
 * Only descriptions are here. Some examples come from recordings and lines under non-commercial
 * licences. The site may show them, with credit, and they stay out of this repository:
 * `bitmap_face.datasets` sends them to the app's volume, by the ids below.
 */

export const STAGES = [
  { id: "draw", title: "Draw", about: "What a face can look like. Made by our own code, with no outside data." },
  { id: "feel", title: "Feel", about: "What words say about a face." },
  { id: "act", title: "Act", about: "How a face moves while someone talks and listens." },
  { id: "refine", title: "Refine", about: "Short extra rounds that fix what training on recordings leaves wrong." },
  { id: "test", title: "Test", about: "Kept apart. No model is ever trained on these." },
] as const;

export type Status = "in use" | "in progress" | "collecting" | "test only";

/** `credit` is who made it and what we changed, which the licences ask for where it is shown. */
export type Source = { name: string; url?: string; licence?: { name: string; url: string }; credit?: string };

const BY_NC = { name: "CC BY-NC 4.0", url: "https://creativecommons.org/licenses/by-nc/4.0/" };
const BY_NC_SA = { name: "CC BY-NC-SA 4.0", url: "https://creativecommons.org/licenses/by-nc-sa/4.0/" };
const APACHE = { name: "Apache 2.0", url: "https://www.apache.org/licenses/LICENSE-2.0" };

export type Dataset = {
  id: string;
  stage: (typeof STAGES)[number]["id"];
  name: string;
  /** One line for the list. */
  about: string;
  /** A picture for the list: 128 bytes, base64. All are drawn by our own code. */
  icon: string;
  status: Status;
  /** The most telling number, for the list. */
  size: string;
  /** The models that learn from it, or are tested on it. */
  feeds: string;
  /** What goes in and what comes out. */
  from: string;
  to: string;
  counts: [what: string, amount: string][];
  sources: Source[];
  steps: string[];
  /** Known faults, or what is still to change. */
  note?: string;
};

const OURS: Source = { name: "Made for this project" };
const SEAMLESS: Source = {
  name: "Seamless Interaction, Meta",
  licence: BY_NC,
  credit: "By Vasu Agrawal and others, 2025. A few seconds of its words and face tracking are shown, and the charts and faces are drawn from them.",
  url: "https://github.com/facebookresearch/seamless_interaction",
};
const BEAT: Source = {
  name: "BEAT",
  licence: APACHE,
  credit: "By Haiyang Liu and others, 2022. The charts are drawn from its face tracking.",
  url: "https://pantomatrix.github.io/BEAT/",
};
const DAILYDIALOG: Source = {
  name: "DailyDialog",
  licence: BY_NC_SA,
  credit: "By Yanran Li and others, 2017. The words are as they were, and the faces are ours.",
  url: "https://huggingface.co/datasets/li2017dailydialog/daily_dialog",
};
const GOEMOTIONS: Source = {
  name: "GoEmotions, Google Research",
  licence: APACHE,
  credit: "By Dorottya Demszky and others, 2020. The comments are as they were, and the faces are ours.",
  url: "https://github.com/google-research/google-research/tree/master/goemotions",
};

export const DATASETS: Dataset[] = [
  {
    id: "vocabulary",
    stage: "draw",
    name: "Face vocabulary",
    about: "23 named expressions, drawn from 26 knobs.",
    icon: "AAAAAAAf+AAAYAYAAYABgAIAAEAEAAAgCAAAEBAAAAgT/D/IIAAABCAAAARAAAACQGAGAkDwDwJA8A8CQJAJAkAAAAJAAAACQAAAAkAAAAJAAAACIAAABCAgBAQQGBgIEAfgCAgAABAEAAAgAgAAQAGAAYAAYAYAAB/4AAAAAAA=",
    status: "in use",
    size: "40,000 faces",
    feeds: "Face 1",
    from: "26 knobs, such as brow slope and mouth curve",
    to: "32×32 pictures",
    counts: [
      ["Named expressions", "23"],
      ["Keyframes", "93"],
      ["Random faces in training", "40,000"],
    ],
    sources: [OURS],
    steps: [
      "Set the knobs for each expression by hand.",
      "Draw each one at several strengths, on the line from the resting face to the full expression.",
      "For training, pick an expression and a strength at random, sometimes blend in a second expression, and nudge every knob.",
      "Add glances and blinks, so that the moments between expressions are covered too.",
    ],
  },
  {
    id: "wide-faces",
    stage: "draw",
    name: "Wide faces",
    about: "Random people with hair, hats, glasses and props.",
    icon: "AAPAAAB+fgAAjDEAAYpRgA+L0fAI8A8QCIABEBkAAJh//D/+SAAAEoX4H6FKBCBSemQmXnTyTy5N+9+yRPJPIkJkJkJCBCBCQfgfgkAAAAJAAAACIAAABCAIEAQQD/AIEAgQCAgH4BAEA8AgAgAAQAGAAYAAYAYAAB/4AAAAAAA=",
    status: "in use",
    size: "400,000 lessons",
    feeds: "Faces 2 to 3.2, and the pictures Bit 1 and 1.1 learned from",
    from: "35 knobs and 9 choices, in seven groups of parts",
    to: "Four related 32×32 pictures a lesson",
    counts: [
      ["Lessons", "400,000"],
      ["Pictures a lesson", "4"],
      ["Pairs of parts kept for testing", "10"],
    ],
    sources: [OURS],
    steps: [
      "Draw every group of parts at random. Three faces in ten start from a named expression.",
      "Tidy what people don't do: eyes usually move together, and most heads are level.",
      "Make a lesson of two faces, one with some of the other's parts, and one part way between them.",
      "Leave out ten pairs of parts, such as star eyes with a wavy mouth, to test on later.",
    ],
  },
  {
    id: "cast",
    stage: "draw",
    name: "The cast",
    about: "Characters that can act, from a robot to a wizard hat.",
    icon: "AAAAAAAAAAAAAYAAAAPAAAADwAAAAYAAAAGAAAAf+AAAYAYAAIABAAEAAIABHDiAAipUQAYqVGAOKlRwDhw4cA4AAHAOAABwAgAAQAEP8IABAACAAIABAABAAgAAP/wAAAfgAAAH4AAA//+AA+FD4AfAAvAGQcIwBkACMAB//gA=",
    status: "in use",
    size: "309 characters",
    feeds: "Bit 2 and Bit 2.1",
    from: "A short drawing recipe for each character",
    to: "A character that can blink, talk and turn its head",
    counts: [
      ["In training", "247"],
      ["Kept for testing", "62"],
    ],
    sources: [OURS],
    steps: [
      "Write a recipe for each character that draws it from the same moving knobs as a plain face.",
      "Keep only the ones that can act: a blink has to change at least 3 pixels and an open mouth at least 4.",
      "Drop passing states, such as tears or a rain cloud, that aren't someone to be.",
      "Set some aside for testing by their names, before any model has seen them.",
    ],
  },
  {
    id: "goemotions",
    stage: "feel",
    name: "Comments with feelings",
    about: "Reddit comments, each labeled with what it expresses.",
    icon: "AAAAAAAf+AAAYAYAAYABgAIAAEAEAAAgC/wAEBAAP4gQAABIIAAABCAAAARAYAYCQJAJAkFoFoJBeBeCQSgSgkDwDwJAAAACQAAAAkAAAAJAAAACIAAABCAQAAQQD/gIEAAACAgAABAEAAAgAgAAQAGAAYAAYAYAAB/4AAAAAAA=",
    status: "in use",
    size: "43,410 comments",
    feeds: "Face 1",
    from: "A comment and its emotion labels",
    to: "One of our expressions, and how strong it is",
    counts: [
      ["Training comments", "43,410"],
      ["Comments for checking", "5,426"],
      ["Their labels", "28"],
      ["Our labels they reach", "17 of 23"],
    ],
    sources: [GOEMOTIONS],
    steps: [
      "Download the official files and check that they haven't changed.",
      "Map each of the 28 labels to one of our expressions and a strength. Annoyance becomes mild anger, for example.",
      "Give the comment's label to every token in it.",
      "Run Qwen3.5-2B over the text and keep its inner states, which are what the face reads.",
    ],
    note: "Six expressions, such as thinking and bored, have no comments at all.",
  },
  {
    id: "moods",
    stage: "feel",
    name: "Words and moods",
    about: "What people said, beside how their face looked over the next seconds.",
    icon: "AAAAAAAf+AAAYAYAAYABgAIAAEAEAAAgCAQgEBB4HggTgAHIIAAABCAAAARAAAACQGAGAkDwDwJB+B+CQPAPAkBgBgJAAAACQAAAAkAAAAJAAAACIAAABCAHwAQQCDAIEBAICAgAABAEAAAgAgAAQAGAAYAAYAYAAB/4AAAAAAA=",
    status: "in use",
    size: "629 hours",
    feeds: "Faces 2 to 3.2",
    from: "Timed words from both people in a conversation",
    to: "Seven slow moods, such as smile and frown",
    counts: [
      ["Conversations and role-plays", "about 566 hours"],
      ["Acted readings", "about 63 hours"],
      ["Moods", "7"],
    ],
    sources: [SEAMLESS, BEAT],
    steps: [
      "Write each conversation as a chat, with the person whose face is learned as the assistant.",
      "Run Qwen3.5-2B over it and keep its inner state at the end of every word.",
      "Smooth seven of the face's knobs over about a second, and measure them against everyone's average.",
      "BEAT used a different face tracker, so match each speaker's neutral talking to the conversations.",
      "Show gloomy role-plays and acted feelings more often than their share, because everyday talk is mostly pleasant.",
    ],
    note: "People smile through complaints, so angry and sad words show only weakly in these moods. Face 2 learned from the first 107 hours only.",
  },
  {
    id: "recorded-people",
    stage: "act",
    name: "Recorded people",
    about: "Real conversations, turned into moving faces.",
    icon: "AAAAAAAf+AAAYAYAAYABgAIAAEAEAAAgCAAAEBAAAAgQf4/4IAAABCAAAARAAAACQAwBgkAeA8JAPwfiQB4DwkAMAYJAAAACQAAAAkAAAAJAAAACIAAABCAD/AQQA/wIEAP8CAgB+BAEAPAgAgBgQAGAAYAAYAYAAB/4AAAAAAA=",
    status: "in use",
    size: "287 hours",
    feeds: "Bit 1 and Bit 1.1. Faces 2 to 3.2 learned to move from the same kind of recordings",
    from: "Face-tracking numbers and timed words, 30 times a second",
    to: "15 pictures a second, with who is talking and which word",
    counts: [
      ["All of it", "287 hours"],
      ["Of that, held-out people", "21 hours"],
      ["Unbroken pieces", "18,652"],
    ],
    sources: [SEAMLESS],
    steps: [
      "Take both sides of each conversation. Drop recordings where under half, or under 30 seconds, can be used.",
      "Cut out moments where the tracker lost the face. Never bridge a gap.",
      "Scale each person's movements to their own range, and measure head turns from their usual posture.",
      "Turn 24 muscle movements, gaze and head angle into 15 moving knobs, at 15 frames a second.",
      "Hold small movements still until they are worth a pixel, so that the face doesn't shimmer.",
      "Draw every frame, and mark the word being said, the words coming up and who is talking.",
    ],
    note: "This drawing hides much of the mouth's movement in speech, and drawings of people open their mouths only about once a second. The Redrawn mouths dataset is the fix.",
  },
  {
    id: "performances",
    stage: "act",
    name: "Performances in character",
    about: "The same people, each drawn as themselves and as someone else.",
    icon: "AAAAAAAAAAAAAAAAAAAQAAAAKAAAAEgAAAGIAAACCAAAFIQAACHEAABAhAAH8AQAGA/yAAfwD+ACD/AYBfAP4AQwACAIeB4QCPw/EAh4HhAIMAwQCAAAEAgAABAEAAAgBA5wIAIP8EACD/BAAQfggADDwwAAMYwAAA/wAAAAAAA=",
    status: "in use",
    size: "560 hours, drawn twice",
    feeds: "Bit 2",
    from: "The moving knobs of a recorded person",
    to: "Two performances, each with a picture of who to be",
    counts: [
      ["From Bit 1's set", "287 hours"],
      ["Role-plays added", "273 hours"],
      ["Of all that, held-out people", "27 hours"],
      ["Unbroken pieces", "35,991"],
    ],
    sources: [SEAMLESS, OURS],
    steps: [
      "Start from Bit 1's recordings and add role-plays, which count half as much in training.",
      "Draw each piece once as an ordinary face and once as a member of the cast.",
      "Make a portrait of each: the same face at rest. Bit 2 is given it and has to stay that person.",
      "Add how long ago the current word began, and how long until the next one.",
    ],
    note: "The mouths have the same fault as in Recorded people.",
  },
  {
    id: "tidied-takes",
    stage: "refine",
    name: "Tidied takes",
    about: "Bit 2's own acting, with its slips cleaned up.",
    icon: "AAAAAAAf+AAAYAYAAYABgAIAAEAEAAAgCAAAEBAAAAgT/D/IIAAABCAAAARAAAACQAAGAkAADwJAAB+CQfgPAkAABgJAAAACQAAAAkAAAAJAAAACIAAABCAQCAQQCDAIEAfACAgAABAEAAAgAgAAQAGAAYAAYAYAAB/4AAAAAAA=",
    status: "in use",
    size: "768 takes, 2,600 scenes",
    feeds: "Bit 2.1",
    from: "Bit 2's own takes, and recorded people",
    to: "The same acting without stray pixels and flutter",
    counts: [
      ["Bit 2's takes", "768, of 20 seconds"],
      ["Recorded scenes", "2,600, of 28 seconds"],
    ],
    sources: [SEAMLESS, OURS],
    steps: [
      "Have Bit 2 act out scenes from the training recordings.",
      "Read each picture back as the pose it is closest to.",
      "Drop moves too small or too brief to mean anything. Blinks and mouths get more freedom than heads and brows.",
      "Draw the calmer poses again as the same character.",
      "Calm the recorded scenes in the same way, and mix the two half and half.",
    ],
  },
  {
    id: "picks",
    stage: "refine",
    name: "Picks by hand",
    about: "Which take is better, answered on the Annotations page.",
    icon: "AAAAAAAf+AAAYAYAAYABgAIAAEAEAAAgCOAAEBMcAAgQAAAIIAAHBCAAOMRAAAACQAAAAkDwDwJA8A8CQPAPAkBgBgJAAAACQAAAAkAAAAJAAAACIAAABCAIAAQQF+AIEAAYCAgAABAEAAAgAgAAQAGAAYAAYAYAAB/4AAAAAAA=",
    status: "collecting",
    size: "100 answers so far",
    feeds: "Nothing yet",
    from: "A line and several takes of it",
    to: "Which take works better, or what is off about it",
    counts: [
      ["Lines", "405"],
      ["Takes to judge", "1,925"],
      ["Answers by 27 December 2026", "100"],
    ],
    sources: [DAILYDIALOG, OURS],
    steps: [
      "Choose 305 lines from DailyDialog, spread over its feelings, then topped up with strong ones. Write 100 more.",
      "Have a face act each line four or five times, as differently as it can.",
      "Ask about two takes at a time, without saying what made them.",
      "Ask a few questions again with the sides swapped, to see how steady the answers are.",
    ],
    note: "No face in the app has learned from these yet. A trial with a pretend judge suggested that it takes a few hundred comparisons.",
  },
  {
    id: "mouths",
    stage: "refine",
    name: "Redrawn mouths",
    about: "Recorded people again, with mouths that follow their real jaw and lips.",
    icon: "AAAAAAAf+AAAYAYAAYABgAIAAEAEAAAgCAAAEBAAAAgT/D/IIAAABCAAAARAAAACQGAGAkDwDwJB+B+CQPAPAkBgBgJAAAACQAAAAkAAAAJAAAACIAfgBCAf+AQQH/gIEB/4CAgP8BAED/AgAgfgQAGDwYAAYAYAAB/4AAAAAAA=",
    status: "in progress",
    size: "105 hours, drawn twice",
    feeds: "The next round of Bit 2",
    from: "The raw jaw and lip movement, and the words",
    to: "The same pictures with new mouths, and the sound being made in each frame",
    counts: [
      ["To train on", "95.6 hours"],
      ["Held-out people", "9.4 hours"],
      ["Recordings", "1,749"],
      ["Kinds of sound", "7"],
    ],
    sources: [SEAMLESS, OURS],
    steps: [
      "Go back to the raw recordings and combine jaw and lips, each on the person's own scale.",
      "Open the mouth when they rise above their low point of the last and next fifth of a second.",
      "Look up each word in a pronouncing dictionary, sort its sounds into seven kinds by what the mouth does, and share out the word's time among them.",
      "Give less weight to the 13% of recordings where the mouth hardly follows the words.",
      "Draw each piece again as an ordinary face and as a character.",
    ],
    note: "Ready, but nothing has been trained on it. It may still change after the first test. The sounds come from the dictionary and the word times, not from audio.",
  },
  {
    id: "test-lines",
    stage: "test",
    name: "Test lines and people",
    about: "Written lines and held-out people, for comparing models.",
    icon: "AAAAAAAf+AAAYAYAAYABgAIAAEAEAAAgCAAAEBAAAAgT/D/IIAAABCAAAARAAAACT///4k3+3+JL/r/iR/x/wkP4P4JAAAACQAAAAkAAAAJAAAACIAAABCAAAAQQH/gIEAAACAgAABAEAAAgAgAAQAGAAYAAYAYAAB/4AAAAAAA=",
    status: "test only",
    size: "72 lines, 27 hours",
    feeds: "Every model",
    from: "A line no model has seen",
    to: "The same line acted by each model",
    counts: [
      ["Lines written for tests", "72"],
      ["Blind answers", "76"],
      ["Held-out people", "27 hours"],
      ["Held-out characters", "62"],
    ],
    sources: [OURS, SEAMLESS],
    steps: [
      "Write short exchanges for a range of feelings, and never tune on them.",
      "Have two models act each line, and choose between them without knowing which is which.",
      "Look at which model is which only when every pair has been judged.",
      "Set recorded people and some characters aside, to measure blinks, head movement and stray pixels.",
    ],
    note: "About 30 of the 85 or so people first held out also appear in training, in other recordings.",
  },
];

/** What an example is made of. Pictures are base64, 128 bytes each, as on the Annotations page. */
export type Part =
  | { show: "clip"; label: string; frames: string }
  | { show: "stills"; label: string; frames: string }
  | { show: "words"; label: string; words: [text: string, at: number][] }
  /** Measured over time, 0 to 100. `middle` when 50 means none. */
  | { show: "track"; label: string; values: number[]; middle?: boolean }
  | { show: "text"; label: string; text: string }
  | { show: "code"; label: string; text: string }
  | { show: "facts"; label: string; rows: [name: string, value: string][] };

export type Example = { title: string; source: Part[]; made: Part[] };

export const FPS = 15;

export const pictures = (base64: string) => Uint8Array.from(atob(base64), (c) => c.charCodeAt(0));

/** How many frames an example plays for: its longest clip or track. 0 when nothing in it moves. */
export function lasts({ source, made }: Example): number {
  const each = [...source, ...made].map((p) =>
    p.show === "clip" ? pictures(p.frames).length / 128 : p.show === "track" ? p.values.length : 0,
  );
  return Math.max(0, ...each);
}
