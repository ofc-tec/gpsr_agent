"""Generate an independent Gazebo world from the installed RC2025 layout."""
import json
from pathlib import Path
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parent
HOME = Path.home()
BASE = HOME / 'robotino_ros2_ws/src/ros2-robotino/rto_description/worlds/robotino_gz_rc2025_xarm.sdf'
AWS = HOME / 'tmp_ycb_download/catkin_extras/src/tmc_wrs_gazebo_world/models'
tree = ET.parse(BASE)
world = tree.find('world')
# Old editor snapshots contain stale poses and duplicate model records.
for state in world.findall('state'):
    world.remove(state)


# Resolve the existing Fuel includes from the local cache for offline checks.
for uri in world.findall("include/uri"):
    if uri.text.startswith("https://fuel.gazebosim.org/1.0/"):
        key = uri.text.split("/1.0/")[1].lower()
        cached = max((HOME / ".gz/fuel/fuel.gazebosim.org" / key).glob("[0-9]*"), key=lambda p: int(p.name))
        if (cached / "model.config").exists():
            uri.text = "file://" + str(cached)


def child(parent, tag, value):
    ET.SubElement(parent, tag).text = value


def furniture(name, pose, asset=None, yaw=0):
    if asset:
        model = ET.parse(asset / 'model.sdf').find('model')
        for uri in model.iter('uri'):
            if not uri.text.startswith("model://"):
                continue
            path = asset / uri.text.split('/', 3)[-1]
            assert path.is_file(), path
            uri.text = 'file://' + str(path)
        if asset.name == 'wrc_bookshelf':
            model.find("link/collision[@name='back']/pose").text = '0 .14 1.01 0 0 0'
        world.append(model)
    else:
        model = ET.SubElement(world, 'model')
        ET.SubElement(model, 'link', name='body')
    model.set('name', name)
    if model.find('static') is None:
        child(model, 'static', 'true')
    model.find('static').text = 'true'
    child(model, 'pose', pose + f" 0 0 {yaw}")
    return model.find('link')


def box(link, name, size, xyz, color=None, solid=True):
    for tag in ('collision', 'visual'):
        if (tag == 'collision' and not solid) or (tag == 'visual' and not color):
            continue
        part = ET.SubElement(link, tag, name=f'{name}_{tag}')
        child(part, 'pose', xyz + ' 0 0 0')
        child(ET.SubElement(ET.SubElement(part, 'geometry'), 'box'), 'size', size)
        if tag == 'visual':
            mat = ET.SubElement(part, 'material')
            for field in ('ambient', 'diffuse'):
                child(mat, field, color + ' 1')


# North wall. Keep the central aisle and the opening at the south clear.
furniture('refrigerator', '1.71 6.79 0', AWS / 'aws_robomaker_residential_Refrigerator_01')
furniture('sink', '2.67 6.82 0', ROOT / 'models/KitchenSink')
for name, x, finish in [('dishwasher', 3.52, '.57 .62 .66'), ('cabinet', 4.36, '.44 .24 .12')]:
    unit = furniture(name, f'{x} 6.82 0')
    box(unit, 'base', '.75 .68 .83', '0 0 .415', '.19 .19 .18')
    box(unit, 'counter', '.80 .75 .045', '0 0 .8525', '.82 .80 .73')
    if name == 'cabinet':
        for i, side in enumerate((-1, 1)):
            box(unit, f'door{i}', '.362 .025 .76', f'{side*.185} -.35 .44', finish)
            box(unit, f'pull{i}', '.019 .035 .15', f'{side*.043} -.38 .65', '.7 .7 .7')
    else:
        box(unit, 'front', '.732 .025 .66', '0 -.35 .39', finish)
        box(unit, 'controls', '.732 .025 .09', '0 -.35 .78', '.08 .09 .11')
        box(unit, 'handle', '.56 .04 .028', '0 -.38 .68', '.8 .8 .8')
        box(unit, 'indicator', '.055 .006 .018', '.26 -.365 .78', '.1 .75 .6', False)

table = furniture('kitchen_table', '1.60 5.06 0', AWS / 'aws_robomaker_residential_KitchenTable_01')
# The supplied collision mesh is 17 mm higher than the visible tabletop.
table.remove(table.find('collision'))
box(table, 'top', '.70 1.80 .05', '0 0 .776357')
for i, x in enumerate((-.29, .29)):
    for j, y in enumerate((-.84, .84)):
        box(table, f'leg{i}{j}', '.07 .07 .751357', f'{x} {y} .3756785')

# Reuse existing dynamic YCB instances including two lost below the floor.
positions = {
    'bench_ycb_bowl_01': '1.72 5.62 .805',
    'bench_ycb_mug_01': '1.71 5.30 .805',
    'bench_ycb_apple_01': '1.73 4.99 .805',
    'bench_ycb_banana_01': '1.69 4.64 .805',
    'bench_ycb_mustard_01': '4.38 6.64 .882',
}
for name, xyz in positions.items():
    world.find(f"include[name='{name}']/pose").text = xyz + ' 0 0 0'
# Supplied Simple_desk STL vertices are in millimetres without an SDF scale.
for name in ('simple_desk', 'simple_desk_2'):
    world.remove(world.find(f"include[name='{name}']"))

# The Fuel table reuses each leg's name for both visual and collision.
training = world.find("include[name='training_table']")
table_file = Path(training.findtext('uri').removeprefix('file://')) / 'model-1_2.sdf'
original = ET.parse(table_file).find('model')
original.set('name', 'training_table')
original.find("static").text = "true"
for visual in original.findall('link/visual'):
    visual.set('name', visual.get('name') + '_visual')
child(original, 'pose', training.findtext('pose'))
world.remove(training)
world.append(original)
ET.indent(tree)
tree.write(ROOT / 'rc2025_kitchen.sdf', encoding='utf-8', xml_declaration=True)

# Furnished variant. Coordinates are in Gazebo's world frame.
def residential(name, asset, xyz, yaw=0):
    return furniture(name, xyz, AWS / f'aws_robomaker_residential_{asset}_01', yaw)


def item(name, asset, xyz):
    folder = HOME / 'gz_models' / asset
    assert (folder / 'model.config').exists()
    inc = ET.SubElement(world, 'include')
    child(inc, 'name', name)
    child(inc, "static", "false")
    child(inc, 'uri', 'file://' + str(folder))
    child(inc, 'pose', xyz + ' 0 0 0')


residential('bed', 'Bed', '7.66 6.04 0')
residential('bedside_table', 'NightStand', '6.04 6.91 .006')
residential('armchair', 'SofaB', '5.62 5.55 0', .8)
residential('side_table', 'NightStand', '6.03 4.62 .006')
furniture('storage_rack', '8.55 3.42 0', AWS / 'wrc_bookshelf', -1.5708)
item('bedroom_crackers', 'ycb_003_cracker_box', '6.04 4.60 .701')
item('bedroom_cube', 'ycb_077_rubiks_cube', '6.03 6.88 .698')

residential('trashbin', 'Trash', '1.4 3.91 .002')
residential('kitchen_chair', 'ChairA', '1.63 3.42 0', 3.14159)
residential('kitchen_chair_2', 'ChairA', '2.52 5.69 0', -1.5708)
furniture('pantry', '4.64 4.93 0', AWS / 'wrc_bookshelf', -1.5708)
item('pantry_soup', 'ycb_005_tomato_soup_can', '4.58 4.91 .81')
item('dishwasher_sponge', 'ycb_026_sponge', '3.49 6.66 .879')

residential('office_chair', 'ChairA', '7.38 .52 0', -1.5708)
residential('waste_basket', 'Trash', '6.59 -1.58 .002')
furniture('bookshelf', '7.9 2.06 0', AWS / 'wrc_bookshelf')
item('office_lemon', 'ycb_014_lemon', '6.72 -.36 .772')
item('bookshelf_cube', 'ycb_077_rubiks_cube', '7.91 2.00 .809')

residential('tv_stand', 'TVCabinet', '4.53 -2.08 -.017', 1.5708)
residential('television', 'TV', '4.53 -2.12 .495', 1.5708)
sofa = furniture('sofa', '4.62 .43 0')
blue = '.12 .26 .35'
box(sofa, 'plinth', '1.66 .72 .28', '0 0 .16', '.11 .15 .17')
box(sofa, 'back', '1.72 .16 .62', '0 .31 .58', blue)
for i, side in enumerate((-1, 1)):
    box(sofa, f'arm{i}', '.14 .72 .43', f'{side*.81} 0 .435', blue)
    box(sofa, f'seat{i}', '.73 .59 .16', f'{side*.37} -.065 .38', '.21 .39 .47')
    box(sofa, f'cushion{i}', '.73 .13 .37', f'{side*.37} .185 .65', '.17 .33 .41')


def lamp(name, location, height):
    body = furniture(name, location)
    box(body, 'foot', '.21 .21 .025', '0 0 .0125', '.17 .16 .14')
    box(body, 'stem', '.027 .027 ' + str(height), f'0 0 {height/2}', '.59 .44 .24')
    box(body, 'shade', '.25 .25 .21', f'0 0 {height}', '.94 .78 .53')


lamp('desk_lamp', '6.45 .84 .767', .39)
lamp('lamp', '5.42 6.89 0', 1.4)
rack = furniture('coatrack', '2.12 -2.03 0')
wood = '.38 .21 .11'
box(rack, 'foot', '.40 .40 .04', '0 0 .02', wood)
box(rack, 'post', '.06 .06 1.75', '0 0 .875', wood)
box(rack, 'hooks', '.50 .04 .05', '0 0 1.55', wood)
box(rack, 'hooks_cross', '.04 .48 .05', '0 0 1.68', wood)

plant = furniture('potted_plant', '8.35 -1.92 0')
box(plant, 'pot', '.34 .34 .34', '0 0 .17', '.62 .26 .15')
box(plant, 'soil', '.32 .32 .02', '0 0 .35', '.13 .08 .05')
for i, (x, y, height) in enumerate([(0,0,.74),(.09,.07,.5),(-.08,-.06,.38),(-.09,.09,.6),(.09,-.1,.44)]):
    box(plant, f'stem{i}', f'.018 .018 {height}', f'{x} {y} {.36+height/2}', '.18 .32 .11')
    leaf = ET.SubElement(plant, 'visual', name=f'leaves{i}')
    child(leaf, 'pose', f'{x} {y} {.36+height} {y*7} {x*7} 0')
    child(ET.SubElement(ET.SubElement(leaf, 'geometry'), 'ellipsoid'), 'radii', '.10 .08 .23')
    child(ET.SubElement(leaf, 'material'), 'diffuse', '.16 .42 .14 1')


def apply_layout():
    """Keep objects on their supports when furniture moves."""
    from scipy.spatial.transform import Rotation
    import numpy as np

    poses = json.loads((ROOT / 'furnished_layout.json').read_text())
    models = {m.get('name') or m.findtext('name'): m.find('pose') for m in world
              if m.tag in ('model', 'include')}
    supports = {
        'training_table': ['test_grasp_cube', 'bench_ycb_cracker_01',
                           *[n for n in models if n.startswith('bench_ycb_') and n.endswith('_02')]],
        'kitchen_table': [n for n in positions if n != 'bench_ycb_mustard_01'],
        'cabinet': ['bench_ycb_mustard_01'],
        'dishwasher': ['dishwasher_sponge'],
        'pantry': ['pantry_soup'],
        'side_table': ['bedroom_crackers'],
        'bedside_table': ['bedroom_cube'],
        'office_desk_1': ['office_lemon', 'desk_lamp'],
        'tv_stand': ['television'],
        'bookshelf': ['bookshelf_cube'],
    }
    for name, target in poses.items():
        previous = np.fromstring(models[name].text, sep=' ')
        rotation = (Rotation.from_euler('xyz', target[3:]) *
                    Rotation.from_euler('xyz', previous[3:]).inv())
        for obj in supports.get(name, []):
            if obj in poses:
                continue
            pose = np.fromstring(models[obj].text, sep=' ')
            xyz = target[:3] + rotation.apply(pose[:3] - previous[:3])
            rpy = (rotation * Rotation.from_euler('xyz', pose[3:])).as_euler('xyz')
            models[obj].text = ' '.join(f'{value:.9f}' for value in (*xyz, *rpy))
        models[name].text = ' '.join(map(str, target))


def fit_sink_wall():
    """Keep the edited sink fixed and leave the door return at x=3.865 clear."""
    # Narrow the two original 80 cm modules to 57 cm, including their hardware.
    for name in ('dishwasher', 'cabinet'):
        link = world.find(f"model[@name='{name}']/link")
        for part in link.findall('visual') + link.findall('collision'):
            for field in ('pose', 'geometry/box/size'):
                element = part.find(field)
                values = element.text.split()
                values[0] = str(float(values[0]) * .57 / .80)
                element.text = ' '.join(values)

    # The original 104 cm refrigerator would obstruct the entrance.
    fridge = world.find("model[@name='refrigerator']")
    folder = HOME / '.gz/fuel/fuel.gazebosim.org/openrobotics/models/refrigerator/1'
    link = ET.parse(folder / 'model.sdf').find('model/link')
    for field in link.iter():
        if field.tag == 'uri' or field.tag.endswith('_map'):
            path = folder / field.text
            assert path.is_file(), path
            field.text = 'file://' + str(path)
    fridge.remove(fridge.find('link'))
    fridge.append(link)


def populate_surfaces():
    """Place additional dynamic items using local support coordinates in metres."""
    from scipy.spatial.transform import Rotation
    import numpy as np

    models = {m.get('name') or m.findtext('name'): m.findtext('pose') for m in world
              if m.tag in ('model', 'include')}
    # Local x, y and z include each YCB mesh's origin offset and settling gap.
    extras = {
        'bed': [('077_rubiks_cube', -.47, -.42, .654), ('009_gelatin_box', .34, -.46, .654)],
        'bedside_table': [('012_strawberry', .20, .03, .694)],
        'rc2025_shelf': [('026_sponge', -.19, .00, 1.214), ('021_bleach_cleanser', .18, .01, 1.215)],
        'dishwasher': [('025_mug', .14, .06, .881)],
        'pantry': [('004_sugar_box', .20, -.04, .805)],
        'refrigerator': [('004_sugar_box', -.12, .14, 1.741), ('002_master_chef_can', .14, -.12, 1.741)],
        'sink': [('026_sponge', .345, -.15, .744), ('012_strawberry', .35, .17, .744)],
        'cabinet': [('025_mug', -.14, .07, .881)],
        'office_desk_1': [('017_orange', -.22, -.15, .773)],
        'tv_stand': [('077_rubiks_cube', .07, -.72, .516), ('009_gelatin_box', -.08, -1.08, .516)],
        'storage_rack': [('007_tuna_fish_can', -.19, -.04, .808), ('010_potted_meat_can', .17, -.05, .808)],
        'side_table': [('008_pudding_box', -.19, -.06, .695)],
        'sofa': [('077_rubiks_cube', -.36, -.10, .466), ('009_gelatin_box', .37, -.09, .466)],
        'bookshelf': [('062_dice', .20, -.07, .806)],
    }
    for support, objects in extras.items():
        pose = np.fromstring(models[support], sep=' ')
        rotation = Rotation.from_euler('xyz', pose[3:])
        for asset, x, y, z in objects:
            xyz = rotation.apply([x, y, z]) + pose[:3]
            item(f'{support}_{asset[4:]}', 'ycb_' + asset, ' '.join(f'{v:.7f}' for v in xyz))


# Flat contact patches keep dense YCB meshes from colliding with mesh seams.
box(world.find("model[@name='sink']/link"), "sink_rim_contact",
    ".078 .75 .01", ".353 0 .736")
box(world.find("model[@name='tv_stand']/link"), "tv_top_contact",
    ".54 2.74 .01", "0 0 .507")
box(world.find("model[@name='bed']/link"), "mattress_contact",
    "1.69 1.05 .01", "0 -.225 .645")
box(world.find("model[@name='rc2025_shelf']/link"), "shelf_contact",
    ".85 .46 .01", "0 0 1.200")
fit_sink_wall()
apply_layout()
populate_surfaces()
ET.indent(tree)
tree.write(ROOT / 'rc2025_furnished.sdf', encoding='utf-8', xml_declaration=True)
