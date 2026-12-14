"""Development-only dimension search based on CadQuery argument roles."""
import ast
from collections import Counter
import re

from evo_geometry import ARGS, NON_SIZE, literal, method, replace_at


SLOTS = {k:v for k,v in ARGS.items() if k not in ('translate','workplane')}
SLOTS.update(slot2D=('length','diameter'), shell=('thickness',), sphere=('radius',),
             polygon=(None,'diameter'), cboreHole=('diameter','cboreDiameter','cboreDepth','depth'),
             cskHole=('diameter','cskDiameter',None,'depth'))
OTHER = re.compile(r'^(n|num|scale|factor|ratio|pitch_count|pi)$|angle|taper|nSides', re.I)
SIZE = re.compile(r'width|length|height|diam|radius|depth|arm|bore|inner|outer|span|thick|wall|(?:^|_)[dlrwht]$', re.I)
THIN = re.compile(r'thick|wall|arm|(?:^|_)t$', re.I)


def dimensions(code, helper_lines=0):
    tree = ast.parse(code)
    nodes = [n for n in ast.walk(tree) if getattr(n,'lineno',0)>helper_lines]
    stores = Counter(n.id for n in nodes if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Store))
    stores.update(n.arg for n in nodes if isinstance(n,ast.arg))
    defs = {}
    for stmt in tree.body:
        if stmt.lineno<=helper_lines: continue
        if isinstance(stmt,ast.Assign) and len(stmt.targets)==1:
            target,value = stmt.targets[0],stmt.value
        elif isinstance(stmt,ast.AnnAssign) and stmt.value is not None:
            target,value = stmt.target,stmt.value
        else:
            continue
        seq = (ast.List,ast.Tuple)
        if isinstance(target,seq) and isinstance(value,seq) and len(target.elts)==len(value.elts):
            bindings = zip(target.elts,value.elts)
        else:
            bindings = [(target,value)]
        for key,val in bindings:
            if isinstance(key,ast.Name) and stores[key.id]==1:
                defs[key.id]=val

    def names(expr):
        """Trace unique top-level definitions, including aliases; never execute generated code."""
        found=set()
        pending=[expr]
        while pending:
            for n in ast.walk(pending.pop()):
                if isinstance(n,ast.Name) and n.id in defs and n.id not in found:
                    found.add(n.id)
                    pending.append(defs[n.id])
        return found

    blocked=set()
    items={}
    for call in nodes:
        if not isinstance(call,ast.Call): continue
        name=method(call)
        slots=SLOTS.get(name,())
        args=list(zip(slots,call.args))
        args.extend((None,v) for v in call.args[len(slots):])
        args.extend((kw.arg,kw.value) for kw in call.keywords)
        for tag,node in args:
            if name in ('extrude','cutBlind') and tag=='distance': tag='until'
            if tag is None or tag not in slots:
                if (slots or name in ('rotate','rotateAboutCenter','revolve','polarArray','rarray')
                        or (isinstance(call.func,ast.Name) and call.func.id=='range')
                        or NON_SIZE.search(tag or '') or OTHER.search(tag or '')):
                    blocked.update(names(node))
                continue
            rank=0 if name in ('box','rect','cylinder','extrude') else 2
            if literal(node) is not None:
                items[node]=(rank,f'{name}.{tag}.0')
                continue
            # Only tune named dimensions inside arithmetic, never the literal multipliers.
            if not isinstance(node,(ast.Name,ast.UnaryOp,ast.BinOp)): continue
            for ident in names(node):
                val=defs[ident]
                if literal(val) is None or NON_SIZE.search(ident) or OTHER.search(ident): continue
                if isinstance(node,ast.BinOp) and not SIZE.search(ident): continue
                priority=min(rank,1) if THIN.search(ident) else rank
                items[val]=min(items.get(val,(3,ident)),(priority,ident))

    order=sorted(items,key=lambda n:(items[n][0],n.lineno,n.col_offset))
    return [(n,literal(n),items[n][1]) for n in order
            if items[n][1] not in blocked and .00001<abs(literal(n))<1e7][:8]


def prescribe(code, values, helper_lines=0):
    params=dimensions(code,helper_lines)
    edits=[(params[i][0],repr(round(v,8))) for i,v in values.items()]
    for node,value in sorted(edits,key=lambda e:(e[0].lineno,e[0].col_offset),reverse=True):
        code=replace_at(code,node,value)
    return code
