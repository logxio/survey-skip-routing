"""Verify submission inference members and, optionally, the original archive."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import zipfile


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verify(root, manifest, archive=None):
    files = manifest['files']
    paths = [f['path'] for f in files]
    if len(files) != 195 or len(set(paths)) != 195 or paths != sorted(paths):
        raise ValueError('Manifest must enumerate 195 unique sorted inference members')
    for f in files:
        p = PurePosixPath(f['path'])
        if p.is_absolute() or '..' in p.parts or '\\' in f['path']:
            raise ValueError('Unsafe member path')
        data = (root / f['path']).read_bytes()
        if len(data) != f['bytes'] or digest(data) != f['sha256']:
            raise ValueError('Repository mismatch: ' + f['path'])
    result = {'repository_members_verified': len(files)}
    if archive:
        if digest(archive.read_bytes()) != manifest['archive_sha256']:
            raise ValueError('Archive SHA256 mismatch')
        with zipfile.ZipFile(archive) as z:
            if len(z.infolist()) != 196 or set(z.namelist()) != set(paths) | {'README.md'}:
                raise ValueError('Archive membership mismatch')
            for f in files:
                data = z.read(f['path'])
                if len(data) != f['bytes'] or digest(data) != f['sha256']:
                    raise ValueError('Archive member mismatch: ' + f['path'])
                if data != (root / f['path']).read_bytes():
                    raise ValueError('Archive/repository byte identity mismatch')
            readme = z.read('README.md')
            spec = manifest['single_differing_archive_member']
            if len(readme) != spec['archive_bytes'] or digest(readme) != spec['archive_sha256']:
                raise ValueError('Archive README mismatch')
        result.update(archive_members_verified=196, byte_identical_inference_members=195, archive_readme_verified=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--zip', type=Path, help='Original submitted archive (optional)')
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    print(json.dumps(verify(here.parent, json.loads((here / 'submission_1059644_manifest.json').read_text()), args.zip), indent=2))


if __name__ == '__main__':
    main()
