"""Edits on identifiable CAD operations; input source is never executed in this process."""
import ast
import hashlib
import re


def method(node):
    return node.func.attr if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) else ''


def replace_at(code, node, replacement):
    lines = code.encode().splitlines(keepends=True)
    a = sum(map(len, lines[:node.lineno - 1])) + node.col_offset
    b = sum(map(len, lines[:node.end_lineno - 1])) + node.end_col_offset
    data = code.encode()
    return (data[:a] + replacement.encode() + data[b:]).decode()


def omit_failing_finish(code, frames):
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    options = [n for n in ast.walk(tree) if method(n) in ('chamfer', 'fillet')
               and any(n.lineno <= i <= n.end_lineno for i in frames)]
    # Two finishes on a chained statement have ambiguous attribution.
    if len(options) != 1:
        return None
    op = options[0]
    receiver = op.func.value
    if method(receiver) == 'edges':
        receiver = receiver.func.value
    return replace_at(code, op, ast.get_source_segment(code, receiver)), method(op)


BODY = {'Workplane','box','rect','polygon','polyline','lineTo','threePointArc','slot2D','circle',
        'cylinder','sphere','revolve','extrude','loft','sweep','makeCylinder','makeBox','makeCone',
        'makeSphere','cut','cutBlind','cutThruAll','union','intersect','hole','shell'}


def structure(code):
    try:
        tree = ast.parse(code)
        calls = sorted((n for n in ast.walk(tree) if method(n) in BODY),
                       key=lambda n:(n.lineno, n.end_col_offset, -n.col_offset))
        text = ' '.join(method(n) for n in calls)
    except SyntaxError:
        text = ''
    return hashlib.sha256(text.encode()).hexdigest()


ARGS = {'box':('length','width','height'), 'rect':('xLen','yLen'), 'circle':('radius',),
        'cylinder':('height','radius'), 'hole':('diameter','depth'), 'extrude':('until',),
        'cutBlind':('until',), 'workplane':('offset',), 'translate':('vec',)}
ANGLES = {30,45,60,90,120,180,270,360}
NON_SIZE = re.compile(r'angle|theta|rot|count|steps|segments|teeth|index|density|copies|degree|repeat', re.I)
SIZE = re.compile(r'length|width|height|radius|diam|thick|depth|wall|span|offset|outer|inner|size|[lwhdr]$', re.I)


def literal(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant) and type(node.operand.value) in (int, float):
        return -float(node.operand.value)
    return None


def dimensions(code, helper_lines=0):
    """Choose only scalar size bindings or signed literal dimensions in recognized CQ call slots."""
    tree = ast.parse(code)
    defs, usage, items = {}, {}, []
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets)==1 and isinstance(stmt.targets[0], ast.Name):
            defs.setdefault(stmt.targets[0].id, []).append(stmt.value)
    for n in ast.walk(tree):
        name = method(n)
        if n is tree or name not in ARGS or n.lineno <= helper_lines:
            continue
        args = ARGS[name]
        values = list(zip(args, n.args)) + [(x.arg,x.value) for x in n.keywords if x.arg in args]
        for tag, node in values:
            nodes = node.elts if name == 'translate' and isinstance(node,(ast.List,ast.Tuple)) else [node]
            for i, var in enumerate(nodes):
                rank = 0 if name in ('box','rect','cylinder','extrude') else 2
                if isinstance(var, ast.Name):
                    usage[var.id] = min(rank, usage.get(var.id, 3))
                else:
                    items.append((rank + 1, var, f'{name}.{tag}.{i}'))
    for ident, assignments in defs.items():
        if len(assignments)==1 and not NON_SIZE.search(ident) and (ident in usage or SIZE.search(ident)):
            items.append((usage.get(ident,2), assignments[0], ident))
    found = []
    for rank, node, tag in sorted(items,key=lambda x:(x[0],x[1].lineno,x[1].col_offset)):
        val = literal(node)
        if (val is None or not 0.00001 < abs(val) < 1e7 or node.lineno <= helper_lines
                or (abs(val) <= 2 and val.is_integer()) or abs(val) in ANGLES):
            continue
        found.append((node, val, tag))
    return found[:8]


def prescribe(code, values, helper_lines=0):
    """Edit from an immutable original so linked variable uses and literal positions stay consistent."""
    params = dimensions(code, helper_lines)
    edits = [(params[i][0], repr(round(v,8))) for i,v in values.items()]
    for node, value in sorted(edits,key=lambda e:(e[0].lineno,e[0].col_offset),reverse=True):
        code = replace_at(code,node,value)
    return code
