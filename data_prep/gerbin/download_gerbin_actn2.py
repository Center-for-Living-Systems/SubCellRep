#!/usr/bin/env python3
"""Allen/Gerbin ACTN2 cardiomyocytes: 20 live GFP stacks and optional labels.
Python >=3.10 and curl; no AWS credentials or Python packages required.
Default is preview. Use --download to transfer images.
"""
import argparse
import collections
import concurrent.futures
import csv
import gzip
import hashlib
import json
from pathlib import Path, PurePosixPath
import random
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

PREFIX = 'aics/integrated_transcriptomics_structural_organization_hipsc_cm/'
BASE = 'https://allencell.s3.amazonaws.com/'
METADATA = PREFIX + 'automated_local_and_global_structure_live/metadata.csv'
TRAIN = PREFIX + 'actn2_pattern_ml_classifier_train/'
CLASSES = ['diffuse_other', 'fibers', 'disorganized_puncta', 'organized_puncta', 'organized_z_disks']


def atomic_json(path, data):
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(data, indent=2) + '\n')
    temp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(8*1024**2), b''):
            h.update(b)
    return h.hexdigest()


def url(key):
    return BASE + urllib.parse.quote(key, safe='/')


def head(key):
    with urllib.request.urlopen(urllib.request.Request(url(key), method='HEAD'), timeout=90) as r:
        return {'key': key, 'size': int(r.headers['Content-Length']), 'etag': r.headers.get('ETag', '')}


def listing(prefix):
    objects, token = [], None
    while True:
        params = {'list-type': '2', 'prefix': prefix}
        if token:
            params['continuation-token'] = token
        with urllib.request.urlopen(BASE+'?'+urllib.parse.urlencode(params), timeout=90) as r:
            root = ET.fromstring(r.read())
        for c in root.findall('{*}Contents'):
            objects.append({'key': c.findtext('{*}Key'), 'size': int(c.findtext('{*}Size')),
                            'etag': c.findtext('{*}ETag')})
        token = root.findtext('{*}NextContinuationToken')
        if not token:
            return objects


def fetch(obj, path, verify=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    receipt = path.with_name(path.name+'.receipt.json')
    if path.exists():
        if receipt.exists():
            old = json.loads(receipt.read_text())
            if old['source'] == obj and path.stat().st_size == obj['size']:
                if not verify or digest(path) == old['sha256']:
                    print('  complete:', path.name, flush=True)
                    return
        raise RuntimeError(f'Existing file lacks a matching receipt or fails verification: {path}. Move it aside to redownload.')
    part = path.with_name(path.name+'.part')
    info = part.with_name(part.name+'.json')
    if part.exists() and (not info.exists() or json.loads(info.read_text()) != obj):
        raise RuntimeError(f'Partial file belongs to a different source: {part}')
    atomic_json(info, obj)
    if not part.exists() or part.stat().st_size != obj['size']:
        cmd = ['curl','--fail','--location','--retry','4','--retry-delay','2',
               '--connect-timeout','60','--speed-time','300','--speed-limit','1',
               '--continue-at','-','--output',str(part)]
        if obj['etag']:
            cmd += ['--header', 'If-Match: '+obj['etag']]
        subprocess.run(cmd + [url(obj['key'])], check=True)
    if part.stat().st_size != obj['size']:
        raise RuntimeError(f'Incomplete file: {part}')
    # A standard single-part S3 ETag is also an MD5; multipart ETags are not.
    etag = obj['etag'].strip('"')
    if len(etag) == 32 and all(c in '0123456789abcdef' for c in etag.lower()):
        h = hashlib.md5()
        with part.open('rb') as f:
            for b in iter(lambda: f.read(8*1024**2), b''):
                h.update(b)
        if h.hexdigest() != etag.lower():
            raise RuntimeError(f'MD5 mismatch: remove {part} and rerun')
    atomic_json(receipt, {'source': obj, 'sha256': digest(part)})
    part.replace(path)
    info.unlink(missing_ok=True)


def choose(metadata, count, seed):
    fields = {}
    with metadata.open(newline='') as f:
        for row in csv.DictReader(f):
            if row['type'].lower() != 'live':
                continue
            name = PurePosixPath(row['FOV']).name
            plate = row['plate_name']
            key = PREFIX+'raw_images/Live/'+plate+'/'+name
            if key not in fields:
                fields[key] = {'key': key, 'FOVId': row['FOVId'], 'age_days': row['Cell age'],
                               'plate': plate, 'well': row['well_position'], 'image_date': row['image_date'],
                               'source_metadata_FOV': row['FOV'], 'cataloged_cells': []}
            fields[key]['cataloged_cells'].append(row['cell_id'])
    if count > len(fields):
        raise ValueError(f'Requested {count}, but only {len(fields)} fields are available')
    rng = random.Random(seed)
    ages = collections.defaultdict(lambda: collections.defaultdict(list))
    for field in sorted(fields.values(), key=lambda f:f['key']):
        ages[field['age_days']][field['plate']].append(field)
    queues = {}
    for age, plates in sorted(ages.items()):
        order = sorted(plates)
        rng.shuffle(order)
        for pool in plates.values():
            rng.shuffle(pool)
        ordered = []
        while any(plates.values()):
            for plate in order:
                if plates[plate]:
                    ordered.append(plates[plate].pop())
        queues[age] = collections.deque(ordered)
    result = []
    while len(result) < count:
        for age in sorted(queues, key=float):
            if queues[age] and len(result) < count:
                result.append(queues[age].popleft())
    return result


def export_points(folder):
    """Expose the released sparse coordinates without creating dense labels."""
    counts = {}
    with (folder/'annotation_points.csv').open('w', newline='') as out:
        writer = csv.writer(out)
        writer.writerow(['class_id','class_name','image_index','row','column'])
        for label, name in enumerate(CLASSES):
            paths = list(folder.rglob('*_'+name+'.gz'))
            if len(paths) != 1:
                raise ValueError(f'Expected exactly one coordinate file for {name}')
            n = 0
            with gzip.open(paths[0], 'rt') as f:
                for line in f:
                    values = line.split()
                    if not values:
                        continue
                    if len(values) != 3:
                        raise ValueError(f'Unexpected coordinate format in {paths[0]}')
                    writer.writerow([label, name, *values])
                    n += 1
            counts[name] = n
    atomic_json(folder/'annotation_counts.json', counts)
    print('Released coordinate rows by class:', counts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=Path('gerbin_actn2'))
    p.add_argument('--count', type=int, default=20)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--annotations', action='store_true', help='Also fetch training TIFF, sparse labels and expert-score tables')
    p.add_argument('--annotations-only', action='store_true', help='Fetch only training data/annotations and expert-score tables')
    modes=p.add_mutually_exclusive_group()
    modes.add_argument('--plan', action='store_true', help='Preview (default)')
    modes.add_argument('--download', action='store_true')
    p.add_argument('--verify-checksums', action='store_true')
    args=p.parse_args()
    if args.count < 1:
        p.error('--count must be positive')
    if not shutil.which('curl'):
        p.error('curl is required (Ubuntu: sudo apt install curl)')
    out=args.output.expanduser().resolve();out.mkdir(parents=True,exist_ok=True)
    tasks=[]
    if not args.annotations_only:
        metadata=out/'live_metadata.csv'
        fetch(head(METADATA),metadata,args.verify_checksums)
        manifest=out/'selection.json'
        config={'count':args.count,'seed':args.seed,'dataset':PREFIX}
        if manifest.exists():
            saved=json.loads(manifest.read_text())
            if saved['config']!=config:
                p.error('Different selection already saved; use another output folder.')
            fields=saved['fields']
        else:
            fields=choose(metadata,args.count,args.seed)
            atomic_json(manifest,{'config':config,'metadata_sha256':digest(metadata),'fields':fields})
        print('Selected fields by age:',dict(collections.Counter(f['age_days'] for f in fields)),flush=True)
        jobs=[(f['key'],out/'gfp'/f['plate']/PurePosixPath(f['key']).name) for f in fields]
        jobs += [(f['key']+'.xml',out/'gfp'/f['plate']/(PurePosixPath(f['key']).name+'.xml')) for f in fields]
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            for job,obj in zip(jobs,pool.map(head,[j[0] for j in jobs])):
                tasks.append((obj,job[1]))
        with (out/'selected_fovs.csv').open('w',newline='') as f:
            keys=['FOVId','age_days','plate','well','image_date','key']
            w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
            w.writerows({k:field[k] for k in keys} for field in fields)
    if args.annotations or args.annotations_only:
        for prefix,folder in [(TRAIN,'annotations'),(PREFIX+'manual_expert_scores/','expert_scores')]:
            for obj in listing(prefix):
                rel=PurePosixPath(obj['key'][len(prefix):])
                if rel.is_absolute() or '..' in rel.parts:
                    raise ValueError('Unexpected object path')
                tasks.append((obj,out/folder/str(rel)))
    print(f'{len(tasks)} files, {sum(o["size"] for o,_ in tasks)/1e9:.3f} GB before skipping completed files.',flush=True)
    if not args.download:
        print('Preview only. Repeat with --download to transfer these files.')
        return 0
    failures=[]
    for i,(obj,path) in enumerate(tasks,1):
        print(f'[{i}/{len(tasks)}] {path.name}',flush=True)
        try:
            fetch(obj,path,args.verify_checksums)
        except Exception as e:
            failures.append({'file':str(path),'error':str(e)});print('FAILED:',e,file=sys.stderr)
    if not failures and (args.annotations or args.annotations_only):
        export_points(out/'annotations')
    atomic_json(out/'run_report.json',{'requested_files':len(tasks),'failed_files':failures})
    print(f'Completed {len(tasks)-len(failures)}/{len(tasks)} files. Output: {out}')
    return 1 if failures else 0


if __name__=='__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print('\nInterrupted. Rerun the same command to resume.',file=sys.stderr)
        sys.exit(130)
