"""Regenerate the AREX blog's text-to-image gallery with SANA-0.6B on a GPU.

Writes gallery/<prompt-id>/<sampler>_nfe<k>.webp (512 px) and gallery/manifest.json in the format the blog page reads,
so the output folder simply replaces the seed gallery (which holds 256-px tiles cropped from the paper's figures).

Every sampler starts from the same initial noise per prompt and uses SANA's factory time grid (flow_shift = 3), CFG
w = 4.5, as in Table 3 of the paper. AREX-C follows scripts/sana/arex_sana.py of github.com/glasgow233/AREX line by line
(within-prompt covariance S_bar, pooled mean m1, calibration coefficient alpha, residual profile phi, node rho = 0.35).

Run from the root of a clone of github.com/glasgow233/AREX, after sana_selfsample.py and sana_moments.py:

    export HF_HOME=$PWD/ckpt_ext/hf
    python make_gallery.py --prompts prompts.txt --out gallery --nfes 4,5,6,7,8,9,10

prompts.txt holds one prompt per line, optionally "id<TAB>prompt" or "id<TAB>prompt<TAB>search tags". A prompt ending in "..." or "…" is completed from
MJHQ-30K's meta_data.json (--mjhq) by prefix match. Without --prompts, the eight prompts of the paper's figures are used.
"""
import os, sys, json, re, argparse, inspect, time
import torch
from PIL import Image

ROOT = os.getcwd()
sys.path.insert(0, ROOT)
from diffusers import SanaPipeline, DPMSolverMultistepScheduler, UniPCMultistepScheduler, FlowMatchEulerDiscreteScheduler
from arex.surrogate import Surrogate

PAPER_PROMPTS = [
    ("guilin", "The landscape of Guilin in China ..."),
    ("steampunk", "Steampunk aesthetic, computer that uses a steam engine ..."),
    ("rain", "raining night, backlight, in a Chinese street, people walking with umbrellas"),
    ("mushroom", "botanical drawing, Psilocybe cubensis, realistic"),
    ("rav4", "ultra realistic photo of a dark-blue Toyota RAV4 Hybrid passing by, daylight city background"),
    ("aurora", "comic-style nature scene overlooking a lake with forest, northern-lights colour theme"),
    ("nachos", "loaded nachos with two layers of chili, melted cheese, salsa and jalapeños, hyper realistic"),
    ("jungle-lab", "a laboratory located in the jungle"),
]
PAPER_TAGS = {"guilin": "landscape mountains river china", "steampunk": "computer machine steam", "rain": "rain umbrellas street night city", "mushroom": "mushrooms fungi botanical drawing", "rav4": "car suv toyota city", "aurora": "aurora northern lights lake forest comic", "nachos": "food nachos", "jungle-lab": "laboratory jungle"}
LABEL = {"euler": "Euler", "dpmpp": "DPM-Solver++", "unipc": "UniPC", "arex-c-ab2": "AREX-C", "arex-c-ab3": "AREX-C-AB3"}
SLUG = {"Euler": "euler", "DPM-Solver++": "dpm-solverpp", "UniPC": "unipc", "AREX-C": "arex-c", "AREX-C-AB3": "arex-c-ab3"}

ap = argparse.ArgumentParser()
ap.add_argument("--prompts", default=None, help="text file, one prompt per line (optionally id<TAB>prompt)")
ap.add_argument("--mjhq", default="data/test/PG-eval-data/MJHQ-30K/meta_data.json", help="for completing truncated prompts")
ap.add_argument("--out", default="gallery")
ap.add_argument("--nfes", default="4,5,6,7,8,9,10")
ap.add_argument("--samplers", default="euler,dpmpp,unipc,arex-c-ab2", help=",".join(LABEL))
ap.add_argument("--cfg", type=float, default=4.5)
ap.add_argument("--seed", type=int, default=0, help="initial noise of prompt i uses seed + i")
ap.add_argument("--rho", type=float, default=0.35)
ap.add_argument("--no_phi", action="store_true", help="flat kernel instead of the residual profile")
ap.add_argument("--phi_prompts", default="512:1536")
ap.add_argument("--sbar_file", default="runs/sana512_latents/sbar_N50000.pt")
ap.add_argument("--alpha_file", default="runs/sana512_latents/alpha.json")
ap.add_argument("--quality", type=int, default=88)
A = ap.parse_args()
DEV = "cuda"; t_start = time.time(); el = lambda: f"[{(time.time() - t_start) / 60:5.1f}m]"
NFES = [int(x) for x in A.nfes.split(",")]
SAMPLERS = [s.strip() for s in A.samplers.split(",")]
assert all(s in LABEL for s in SAMPLERS), SAMPLERS

# ---------------------------------------------------------------- prompts
def load_prompts():
    items = []
    if A.prompts:
        for i, line in enumerate(l.rstrip("\n") for l in open(A.prompts, encoding="utf-8")):
            if not line.strip():
                continue
            parts = line.split("\t")
            pid, txt, tags = (parts + ["", ""])[:3] if len(parts) > 1 else (f"p{i:03d}", line, "")
            items.append((pid.strip(), txt.strip(), tags.strip()))
    else:
        items = [(pid, txt, PAPER_TAGS.get(pid, "")) for pid, txt in PAPER_PROMPTS]
    meta = json.load(open(A.mjhq, encoding="utf-8")) if os.path.exists(A.mjhq) else {}
    out = []
    for pid, txt, tags in items:
        if txt.endswith("...") or txt.endswith("…"):
            pre = re.sub(r"\s*(\.\.\.|…)$", "", txt).lower()
            hits = [v["prompt"] for v in meta.values() if v["prompt"].lower().startswith(pre)]
            if hits:
                txt = hits[0]
            else:
                print(f"  could not complete '{txt}' from {A.mjhq}; using it as is", flush=True)
                txt = re.sub(r"\s*(\.\.\.|…)$", "", txt)
        out.append((pid, txt, tags))
    return out

PROMPTS = load_prompts()
print(f"{el()} {len(PROMPTS)} prompts x {len(NFES)} NFEs x {len(SAMPLERS)} samplers", flush=True)

# ---------------------------------------------------------------- SANA
pipe = SanaPipeline.from_pretrained("Efficient-Large-Model/Sana_600M_512px_diffusers", torch_dtype=torch.bfloat16).to(DEV)
pipe.set_progress_bar_config(disable=True)
tr, vae = pipe.transformer, pipe.vae
FACTORY = pipe.scheduler
CHI = inspect.signature(SanaPipeline.__call__).parameters["complex_human_instruction"].default

@torch.no_grad()
def decode(lat):
    img = vae.decode(lat.to(vae.dtype) / vae.config.scaling_factor, return_dict=False)[0]
    img = (img.float() / 2 + 0.5).clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy()
    return [Image.fromarray((x * 255).round().astype("uint8")) for x in img]

def noise(i):
    return torch.randn(1, 32, 16, 16, device=DEV, generator=torch.Generator(DEV).manual_seed(A.seed + i))

# ---------------------------------------------------------------- baselines: diffusers schedulers on the same noise
SCHED = {
    "dpmpp": lambda: FACTORY,                                                    # SANA's factory DPM-Solver++(2M)
    "unipc": lambda: UniPCMultistepScheduler.from_config(FACTORY.config),
    "euler": lambda: FlowMatchEulerDiscreteScheduler(shift=float(FACTORY.config.get("flow_shift", 3.0))),
}

@torch.no_grad()
def baseline(name, prompt, x0, steps):
    pipe.scheduler = SCHED[name]()
    out = pipe(prompt=prompt, num_inference_steps=steps, guidance_scale=A.cfg, latents=x0.to(torch.bfloat16),
               output_type="latent", complex_human_instruction=CHI, return_dict=False)[0]
    pipe.scheduler = FACTORY
    return decode(out)[0]

# ---------------------------------------------------------------- AREX-C (as in scripts/sana/arex_sana.py)
st_b = torch.load(A.sbar_file)
sur = Surrogate("eigen", st_b)
m1 = st_b["m1"].to(DEV)
ALPHA = float(json.load(open(A.alpha_file))["alpha"])

def make_field(ps, steps):
    pipe.scheduler = FACTORY
    pipe.scheduler.set_timesteps(steps, device=DEV)
    ts = (1.0 - pipe.scheduler.sigmas.float().cpu().numpy())
    with torch.no_grad():
        pe, pm, ne, nm = pipe.encode_prompt(ps, do_classifier_free_guidance=True, device=DEV, clean_caption=False,
                                            max_sequence_length=300, complex_human_instruction=CHI)
    emb = torch.cat([ne, pe]).to(tr.dtype); msk = torch.cat([nm, pm]); B = len(ps)
    @torch.no_grad()
    def v(t, xf):
        x = xf.reshape(B, 32, 16, 16)
        o = tr(torch.cat([x, x]).to(tr.dtype), encoder_hidden_states=emb, encoder_attention_mask=msk,
               timestep=torch.full((2 * B,), (1.0 - float(t)) * 1000.0, device=DEV), return_dict=False)[0].float()
        u, c = o.chunk(2)
        return -(u + A.cfg * (c - u)).reshape(B, -1)
    return v, ts

PHI = UG = None
if not A.no_phi:                                   # residual profile on the synthetic calibration prompts
    lo, hi = [int(x) for x in A.phi_prompts.split(":")]
    pk = json.load(open(os.path.join(os.path.dirname(A.sbar_file), "prompts.json")))[lo:hi]
    STEPS, bs = 50, 25
    ug = torch.linspace(0.0, 1.0, STEPS + 1, device=DEV)[:-1].clamp_min(0.01); h = 1.0 / STEPS
    acc = torch.zeros(STEPS, sur.d, device=DEV, dtype=torch.float64); cnt = 0
    print(f"{el()} measuring the residual profile on {len(pk)} calibration prompts ...", flush=True)
    for i0 in range(0, len(pk), bs):
        ps_ = pk[i0:i0 + bs]; v_, _ = make_field(ps_, STEPS); B_ = len(ps_)
        x = torch.randn(B_, 32, 16, 16, device=DEV, generator=torch.Generator(DEV).manual_seed(9000 + i0)).reshape(B_, -1)
        mu_e = None
        with torch.no_grad():
            for j in range(STEPS):
                u = float(ug[j]); vv = v_(u, x)
                if mu_e is None:
                    mu_e = sur.to_basis(m1 + ALPHA * ((x + (1 - u) * vv) - m1))
                sur.m1e = mu_e; xe = sur.to_basis(x)
                acc[j] += (sur.to_basis(vv) - sur.v_G(u, xe)).double().pow(2).sum(0)
                x = x + h * vv
        cnt += B_
    PHI = (acc / cnt).sqrt().float(); UG = ug

def phi_at(u):
    i = torch.searchsorted(UG, u.clamp(UG[0], UG[-1]), right=True).clamp(1, len(UG) - 1)
    lo_, hi_ = UG[i - 1], UG[i]; f = ((u - lo_) / (hi_ - lo_).clamp_min(1e-12)).unsqueeze(-1)
    return PHI[i - 1] * (1 - f) + PHI[i] * f

def wk(s, t, wfun, uref):
    if PHI is None:
        return sur.w_kernel(s, t, wfun)
    def wgt(u):
        base = wfun(u) if wfun is not None else 1.0
        return base * (phi_at(u.squeeze(1).float()) / phi_at(torch.tensor([uref], device=DEV)).clamp_min(1e-20)).double()
    return sur.w_kernel(s, t, wgt)

@torch.no_grad()
def arex_c(scheme, prompt, x0, steps):
    v, ts = make_field([prompt], steps)
    xe = sur.to_basis(x0.reshape(1, -1)); mu_e = None; hist = []
    for i in range(len(ts) - 1):
        s, t = float(ts[i]), float(ts[i + 1])
        u = s if i == 0 else s + A.rho * (t - s)
        if u > s:
            sur.m1e = mu_e; xu = sur.prop(s, u, xe)
        else:
            xu = xe
        x_u = sur.from_basis(xu); vv = v(u, x_u)
        if mu_e is None:
            mu_e = sur.to_basis(m1 + ALPHA * ((x_u + (1 - u) * vv) - m1))
        sur.m1e = mu_e
        r = sur.to_basis(vv) - sur.v_G(u, xu)
        step = sur.prop(s, t, xe) + wk(s, t, None, u) * r
        if hist:
            u1, r1 = hist[-1]; f01 = (r - r1) / (u - u1)
            step = step + wk(s, t, lambda w, c=u: w - c, u) * f01
            if scheme == "ab3" and len(hist) >= 2:
                u2, r2 = hist[-2]
                f012 = (f01 - (r1 - r2) / (u1 - u2)) / (u - u2)
                step = step + wk(s, t, lambda w, c=u, c1=u1: (w - c) * (w - c1), u) * f012
        xe = step; hist.append((u, r)); hist = hist[-2:]
    pipe.scheduler = FACTORY
    return decode(sur.from_basis(xe).reshape(1, 32, 16, 16))[0]

def run(name, prompt, x0, steps):
    if name.startswith("arex-c"):
        return arex_c("ab3" if name.endswith("ab3") else "ab2", prompt, x0, steps)
    return baseline(name, prompt, x0, steps)

# ---------------------------------------------------------------- generate
os.makedirs(A.out, exist_ok=True)
labels = [LABEL[s] for s in SAMPLERS]
man = {"source": f"SANA-0.6B 512px, CFG w = {A.cfg}, factory grid (flow_shift = 3), seed {A.seed} + prompt index; "
                 f"AREX-C rho = {A.rho}, {'flat kernel' if PHI is None else 'residual profile'}; generated with make_gallery.py",
       "nfes": NFES, "samplers": labels, "prompts": []}
for i, (pid, prompt, tags) in enumerate(PROMPTS):
    os.makedirs(f"{A.out}/{pid}", exist_ok=True)
    x0 = noise(i); imgs = {}
    for s in SAMPLERS:
        lab = LABEL[s]; imgs[lab] = {}
        for n in NFES:
            fn = f"{pid}/{SLUG[lab]}_nfe{n}.webp"
            run(s, prompt, x0, n).save(f"{A.out}/{fn}", quality=A.quality)
            imgs[lab][str(n)] = fn
    man["prompts"].append({"id": pid, "prompt": prompt, "tags": tags, "images": imgs})
    json.dump(man, open(f"{A.out}/manifest.json", "w"), indent=1, ensure_ascii=False)
    print(f"{el()} {i + 1}/{len(PROMPTS)}  {pid}", flush=True)
print(f"{el()} done: {A.out}/manifest.json")
