# Who owns this road? — spec

GOAL:    the viewer remembers that scooters are 39% of the detected vehicles but 23% of the
         vehicle area on screen, and that where you point the camera changes the answer.
OUTPUT:  HyperFrames, 1080x1920, 30 fps, 40 s. No voiceover.
TIME:    110 BPM bed (local ACE-Step 1.5, seed 11); hard stop on the freeze at 3.82 s.
LOOK:    one medium, road paint on wet asphalt. Ground: the clip's own asphalt. Ink: paint white
         #F4F1E8. Scooter #FFC400, car #FF5C9D, truck #18C37D, bus #3BA7FF; class colours only
         ever mean that class. Display: League Gothic, 150-560 px. Labels: Oswald 700, 40-70 px.
         Signs: Thai highway green #0B6B45 with a white keyline.
OBJECTS: the real vehicles (silhouettes from the freeze frame),
         painted lane lines, road signs, a zebra crossing.
MOTION:  camera down the road power3.inOut 0.9 s; vehicles lift power2.out, land back.out(1.4);
         numbers slam power4.out 0.25 s. One hero move per shot.
SHOTS:   0-3.8 tracked street, question / 3.8-8.7 freeze, boxes, 45 / 8.7-14.9 lift, sort, "one
         truck is a bus" / 14.9-19 39% / 19-24.4 vehicles vs area / 24.4-28.7 two sides of the
         IMG_0655 footbridge / 28.7-35.9 three signs / 35.9-40 check the camera, repo.
BANNED:  glow, gradients as decoration, glass cards, HUD panels, KPI grids, caption cards like the
         old Shorts, vehicle totals, unvalidated metrics (directions, queue wait, signal).
QA:      1.0, 3.9, 6.5, 13.5, 18, 23.5, 28, 30.5, 34.5, 39 s.

## Rebuild

See `../FILMS.md`.
