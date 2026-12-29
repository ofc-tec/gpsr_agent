"""Capture furniture poses from a running furnished Gazebo world."""
import argparse
import json
from pathlib import Path
import subprocess
from xml.etree import ElementTree as ET

from google.protobuf.text_format import Parse
from gz.msgs10.pose_v_pb2 import Pose_V
from scipy.spatial.transform import Rotation
import numpy as np

root = Path(__file__).resolve().parent
world = ET.parse(root / 'rc2025_furnished.sdf').find('world')
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--snapshot', type=Path, help='Read saved gz pose/info text')
parser.add_argument('--save', action='store_true', help='Update furnished_layout.json')
args = parser.parse_args()
raw = args.snapshot.read_text() if args.snapshot else subprocess.check_output(
    ['gz', 'topic', '-e', '-n', '1', '-t', f"/world/{world.get('name')}/pose/info"],
    text=True, timeout=15)
# Gazebo can deliver several complete messages before the CLI unsubscribes.
message = Parse(raw.split('\nheader {')[0], Pose_V())
models = {m.get('name') or m.findtext('name'): m for m in world
          if m.tag in ('model', 'include')}
layout = root / 'furnished_layout.json'
poses = json.loads(layout.read_text()) if layout.exists() else {}
changed = {}
for name, model in models.items():
    if name != 'office_desk_1' and (model.findtext('static') != 'true'
                                    or name in ('ground_plane', 'rc2025_0', 'person_standing')):
        continue
    matches = [p for p in message.pose if p.name == name]
    if len(matches) != 1:
        raise SystemExit(f'Expected one {name} pose, got {len(matches)}. No changes saved.')
    p = matches[0].position
    q = matches[0].orientation
    rot = Rotation.from_quat([q.x, q.y, q.z, q.w])
    old = np.fromstring(model.findtext('pose'), sep=' ')
    xyz = np.array([p.x, p.y, p.z])
    if not np.isfinite(xyz).all():
        raise SystemExit(f'Invalid coordinates for {name}')
    angle = (rot * Rotation.from_euler('xyz', old[3:]).inv()).magnitude()
    if np.linalg.norm(xyz - old[:3]) > .0001 or angle > .0001:
        changed[name] = np.round(np.r_[xyz, rot.as_euler('xyz')], 7).tolist()
        print(name, changed[name])
if args.save and changed:
    poses.update(changed)
    layout.write_text(json.dumps(poses, indent=2, sort_keys=True) + '\n')
print(f'{len(changed)} furniture changes relative to the generated SDF')
