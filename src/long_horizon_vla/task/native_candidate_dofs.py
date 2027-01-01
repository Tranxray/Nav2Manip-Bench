"""Compile inactive candidate geometry without unused free-joint DOFs.

Only explicitly named candidate roots are changed. Active targets, distractors,
robot joints and scene bodies retain the original XML definitions.
"""
import xml.etree.ElementTree as ET


def compact_inactive_candidate_dofs(xml: str, inactive_root_names, *, preserve_jacobian=False):
    names = set(inactive_root_names)
    if not names:
        return xml, {'inactive_roots': [], 'removed_free_joints': []}
    root = ET.fromstring(xml)
    world = root.find('worldbody')
    if world is None:
        raise ValueError('Candidate compaction requires a worldbody')
    bodies = {body.get('name'): body for body in world.iter('body')}
    missing = names - bodies.keys()
    if missing:
        raise ValueError(f'Inactive candidate roots absent from XML: {sorted(missing)}')
    removed = []
    for name in sorted(names):
        body = bodies[name]
        for element in list(body):
            if element.tag == 'freejoint' or (
                element.tag == 'joint' and element.get('type') == 'free'
            ):
                removed.append(element.get('name', name + ':unnamed_freejoint'))
                body.remove(element)
        # Never let parked candidates become static collision obstacles. The
        # original XML remains untouched and restores these masks on activation.
        for geom in body.iter('geom'):
            geom.set('contype', '0')
            geom.set('conaffinity', '0')
    # Runtime objects address these bodies even while inactive.
    compiler = root.find('compiler')
    if compiler is None:
        compiler = ET.SubElement(root, 'compiler')
    compiler.set('fusestatic', 'false')
    # Native worlds add millions of static flex edges after this transform.
    # Removing parked joints can make MuJoCo's auto Jacobian choose dense,
    # scanning edge_count * nv zero entries on every velocity update. Preserve
    # sparse evaluation across compaction, but respect explicit solver options.
    option = root.find('option')
    if option is None:
        option = ET.SubElement(root, 'option')
    if not preserve_jacobian and option.get('jacobian', 'auto') == 'auto':
        option.set('jacobian', 'sparse')
    return ET.tostring(root, encoding='unicode'), {
        'inactive_roots': sorted(names), 'removed_free_joints': removed,
        'jacobian': option.get('jacobian'),
    }
