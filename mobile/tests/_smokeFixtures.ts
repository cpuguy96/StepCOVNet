import type { LibrarySong } from "../src/types/song";

export const MINI_SM = `#TITLE:Test Beat;
#OFFSET:0.025;
#BPMS:0.000=120.000;
#NOTES:
     dance-single:
     :
     Easy:
     3:
     0,0,0,0,0:
1000
0000
0100
0000
,
0010
0000
0001
0000
;
#NOTES:
     dance-single:
     :
     Hard:
     8:
     0,0,0,0,0:
1000
0100
0010
0001
,
2000
0000
3000
0001
;`;

export const SAMPLE_SONGS: LibrarySong[] = [
  {
    id: "starter-1",
    title: "Cyberpunk Moonlight",
    subtitle: "Synthwave",
    bpm: 216,
    durationSec: 48,
    isStarter: true,
    audioUrl: "./samples/cyberpunk-moonlight.mp3",
    audioFilename: "cyberpunk-moonlight.mp3",
    bannerUrl: "./samples/cyberpunk-moonlight-banner.png",
    backgroundUrl: "./samples/cyberpunk-moonlight-bg.png",
    difficulties: [
      { difficulty: "Easy", meter: 4 },
      { difficulty: "Hard", meter: 9 },
    ],
    smText: MINI_SM,
    license: "CC BY 4.0 Sample Attribution",
  },
  {
    id: "user-1",
    title: "My Saved Track",
    subtitle: "Saved offline",
    bpm: 132,
    durationSec: 120,
    isStarter: false,
    audioUrl: "file:///song.mp3",
    audioFilename: "song.mp3",
    jacketUrl: "file:///songs/user-1/jacket.jpg",
    backgroundUrl: "file:///songs/user-1/background.png",
    bannerUrl: "file:///songs/user-1/banner.png",
    difficulties: [{ difficulty: "Medium", meter: 6 }],
    smText: MINI_SM,
  },
];
