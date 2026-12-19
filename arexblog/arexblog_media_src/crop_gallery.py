"""Crop the SANA-0.6B sample tiles of the AREX paper (v2: Fig. 3 and Figs. 10-12) into gallery/ + manifest.json."""
import json, os
from PIL import Image
P = "/home/claude/dl/v2/pimg/"; OUT = "/home/claude/arexblog/gallery"
COLS = [233, 493, 753, 1023, 1283, 1543]; ROWS = [135, 395, 655, 915, 1175, 1435, 1695]; T = 256
NFES = [4, 6, 8]
S5 = ["DPM-Solver++", "UniPC", "CAB", "DPM-Solver-v3", "AREX-C"]
S7 = ["DPM-Solver++", "UniPC", "A-FloPS", "CAB", "STORK-4", "DPM-Solver-v3", "AREX-C"]
FIGS = [
  ("p9-000.jpg", "Figure 3", S5, [("guilin", "The landscape of Guilin in China …"),
                                  ("steampunk", "Steampunk aesthetic, computer that uses a steam engine …")]),
  ("p55-000.jpg", "Figure 10", S7, [("rain", "raining night, backlight, in a Chinese street, people walking with umbrellas"),
                                   ("mushroom", "botanical drawing, Psilocybe cubensis, realistic")]),
  ("p55-001.jpg", "Figure 11", S7, [("rav4", "ultra realistic photo of a dark-blue Toyota RAV4 Hybrid passing by, daylight city background"),
                                   ("aurora", "comic-style nature scene overlooking a lake with forest, northern-lights colour theme")]),
  ("p55-002.jpg", "Figure 12", S7, [("nachos", "loaded nachos with two layers of chili, melted cheese, salsa and jalapeños, hyper realistic"),
                                   ("jungle-lab", "a laboratory located in the jungle")]),
]
slug = lambda s: s.lower().replace("++", "pp").replace(" ", "-").replace("(", "").replace(")", "")
man = {"source": "SANA-0.6B 512px, MJHQ-30K prompts, CFG w = 4.5, the configurations of Table 3 of the paper; 256-px tiles cropped from the paper's figures",
       "nfes": NFES, "samplers": S7, "prompts": []}
for f, figname, samplers, prompts in FIGS:
    im = Image.open(P + f).convert("RGB")
    for g, (pid, text) in enumerate(prompts):
        os.makedirs(f"{OUT}/{pid}", exist_ok=True); imgs = {}
        for r, s in enumerate(samplers):
            imgs[s] = {}
            for c, n in enumerate(NFES):
                x0, y0 = COLS[3 * g + c], ROWS[r]
                fn = f"{pid}/{slug(s)}_nfe{n}.jpg"
                im.crop((x0, y0, x0 + T, y0 + T)).save(f"{OUT}/{fn}", quality=90)
                imgs[s][str(n)] = fn
        man["prompts"].append({"id": pid, "prompt": text, "figure": figname, "images": imgs})
TAGS = {"guilin": "landscape mountains river china", "steampunk": "computer machine steam", "rain": "rain umbrellas street night city", "mushroom": "mushrooms fungi botanical drawing", "rav4": "car suv toyota city", "aurora": "aurora northern lights lake forest comic", "nachos": "food nachos", "jungle-lab": "laboratory jungle"}
for q in man["prompts"]: q["tags"] = TAGS[q["id"]]
json.dump(man, open(f"{OUT}/manifest.json", "w"), indent=1, ensure_ascii=False)
print(len(man["prompts"]), "prompts;", sum(len(v) * 3 for p in man["prompts"] for v in [p["images"]]), "tiles")
