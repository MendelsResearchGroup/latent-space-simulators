"""Remove only destination historical copies verified against preserved source bytes."""
from pathlib import Path
import hashlib,json
root=Path('/home/alexz/latent-space-simulators/data')
receipt=Path('/home/alexz/latent-space-simulators/tools/migration/historical_cleanup_verified.json')
plan=json.loads(receipt.read_text()); removed=[]
for r in plan['verified']:
 rel=Path(r['path'])
 if rel.is_absolute() or '..' in rel.parts:raise ValueError(rel)
 p=root/rel
 if 'symlink' in r:
  if p.is_symlink() and str(p.readlink())==r['symlink']:p.unlink();removed.append(str(rel))
  continue
 if not p.exists():continue
 if p.is_symlink() or not p.is_file() or p.stat().st_size!=r['size']:raise ValueError(p)
 with p.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
 if h!=r['sha256']:raise ValueError(f'Changed destination: {p}')
 p.unlink();removed.append(str(rel))
receipt.with_name('historical_cleanup_completed.json').write_text(json.dumps({'removed':removed,'retained_unmatched':plan['unmatched']},indent=2))
print('Removed verified historical copies:',len(removed),'retained unmatched:',len(plan['unmatched']))
