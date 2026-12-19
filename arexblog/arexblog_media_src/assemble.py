"""template + manifest -> arexblog/index.html (site) and preview/site (relative assets)."""
import json, shutil, os, subprocess
T = '/home/claude/build/arex_index.template.html'; SITE = '/home/claude/arexblog'; PV = '/home/claude/preview/site'
man = json.load(open(f'{SITE}/gallery/manifest.json'))
s = open(T).read().replace('__MANIFEST__', json.dumps(man, ensure_ascii=False).replace('</', '<\\/'))
assert '__MOONS' not in s and '__RUNTIME' not in s and '__MANIFEST' not in s
open(f'{SITE}/index.html', 'w').write(s)
for sub in ['figures', 'gallery']:
    shutil.rmtree(f'{PV}/{sub}', ignore_errors=True); shutil.copytree(f'{SITE}/{sub}', f'{PV}/{sub}')
shutil.copy(f'{SITE}/AREX_Figure2_minimal.ipynb', PV)
p = s.split('{% raw %}', 1)[1].rsplit('{% endraw %}', 1)[0].replace('"/assets/', '"assets/')
META = ('<meta name="claude:search" content="A long-form research blog post explaining AREX, a training-free sampler for flow matching '
        'generative models that propagates the affine part of the flow exactly. It has equations, theorem boxes, result tables, a '
        'summary video, two-moons figures and an interactive gallery comparing text-to-image samplers at different step counts. '
        'Dark and bright themes, in the style of an academic project page.">')
p = p.replace('</title>\n', '</title>\n  ' + META + '\n', 1)
open(f'{PV}/index.html', 'w').write(p)
print('assembled', len(s), 'bytes')
