"""Check dynamic object stability without launching the robot."""
import os
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

os.environ['GZ_PARTITION'] = f'rc2025_check_{os.getpid()}'
os.environ['GZ_IP'] = '127.0.0.1'
os.environ['GZ_SIM_RESOURCE_PATH'] = str(Path.home() / 'gz_models')
import gz.math7  # Registers pose types for the Gazebo bindings.
from gz import sim8

path = Path(sys.argv[1]).resolve()
world = ET.parse(path).find('world')
expected = {m.get('name') for m in world.findall('model')}
expected.update(m.findtext('name') for m in world.findall('include'))
fixture = sim8.TestFixture(str(path))
samples = {}
loaded = set()


def sample(info, ecm):
    if info.iterations not in (1, 400, 1000):
        return
    models = sim8.World(sim8.world_entity(ecm)).models(ecm)
    positions = {}
    for entity in models:
        model = sim8.Model(entity)
        name = model.name(ecm)
        loaded.add(name)
        if not model.static(ecm):
            link = sim8.Link(model.canonical_link(ecm))
            positions[name] = link.world_pose(ecm).pos()
    samples[info.iterations] = positions


fixture.on_post_update(sample)
fixture.finalize()
fixture.server().run(True, 1000, False)
assert loaded == expected, (expected - loaded, loaded - expected)
assert len(samples[1]) == (39 if "bed" in expected else 12)
failed = []
for name, start in samples[1].items():
    end = samples[1000][name]
    drift = end.distance(samples[400][name])
    if not (end.z() > 0 and end.distance(start) < .05 and drift < .01):
        failed.append((name, str(start), str(end), drift))
print(path.name, len(loaded), 'models,', len(samples[1]), 'dynamic')
assert not failed, failed
