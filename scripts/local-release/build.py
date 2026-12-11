from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
root=Path(__file__).resolve().parents[2]
static=root/'src/physical_agent/hardware/static'
docs=Path(__file__).with_name('LOCAL-SETUP.txt')
build=Path(__file__).with_name('franklin-local.zip')
with ZipFile(build,'w',ZIP_DEFLATED) as z:
 def add(p):
  if p.is_file() and not p.is_symlink():
   z.write(p,'franklin-local/'+p.relative_to(root).as_posix())
 add(root/'pyproject.toml')
 z.write(docs,'franklin-local/README.md')
 z.write(docs.with_name('DESIGN-PROMPT.txt'),'franklin-local/DESIGN-PROMPT.txt')
 z.write(docs.with_name('start-local.sh'),'franklin-local/start-local.sh')
 for p in (root/'src/physical_agent').rglob('*'):
  if p.suffix == '.py' or (static in p.parents and p.suffix in {'.png','.ttf','.json','.html','.css','.js','.mjs','.webp'}) or ('static_viewer' in p.parts and p.suffix in {'.js','.css','.html'}):
   add(p)
 for directory,suffix in [('components','.json'),('configs','.yaml'),('benchmarks/printer_axis','.json')]:
  for p in (root/directory).rglob('*'+suffix): add(p)
 for p in (root/'designs').glob('library_*.json'): add(p)
